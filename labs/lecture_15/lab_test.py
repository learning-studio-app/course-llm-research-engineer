"""Contracts for Lecture 15 or, with LAB_STARTER=1, learner code.

The four core classes (`PipelineTest`, `RingAttentionTest`,
`ExpertParallelTest`, `PlannerTest`) cover the in-class functions. The
`*StretchTest` classes cover the after-class functions.
"""

import importlib
import math
import os
import unittest

# Configure 8 virtual CPU devices before JAX initializes its backend.
os.environ.setdefault('XLA_FLAGS', '--xla_force_host_platform_device_count=8')

import jax  # pylint: disable=g-import-not-at-top
import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
import numpy as np  # pylint: disable=g-import-not-at-top

_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
lab = importlib.import_module(
    f'{__package__}.{_MODULE}' if __package__ else _MODULE
)

P = jax.sharding.PartitionSpec
NamedSharding = jax.sharding.NamedSharding


def _auto_mesh(shape, names):
  return jax.make_mesh(
      shape, names, axis_types=(jax.sharding.AxisType.Auto,) * len(shape)
  )


def _collect_primitives(jaxpr) -> set[str]:
  prims: set[str] = set()
  for eqn in jaxpr.eqns:
    prims.add(eqn.primitive.name)
    sub = eqn.params.get('jaxpr')
    if sub is not None:
      prims.update(_collect_primitives(sub))
  return prims


def _dense_attn(q, k, v, q_pos, kv_pos, causal):
  scores = jnp.einsum('bqhd,bkhd->bqhk', q, k) / math.sqrt(q.shape[-1])
  if not causal:
    return jnp.einsum('bqhk,bkhd->bqhd', jax.nn.softmax(scores, axis=-1), v)
  valid = kv_pos[:, None, None, :] <= q_pos[:, :, None, None]
  live = jnp.any(valid, axis=-1)
  safe = jnp.where(live[..., None], jnp.where(valid, scores, -jnp.inf), 0.0)
  out = jnp.einsum('bqhk,bkhd->bqhd', jax.nn.softmax(safe, axis=-1), v)
  return jnp.where(live[..., None], out, 0.0)


class PipelineTest(unittest.TestCase):

  def test_bubble_and_peak_microbatches(self):
    self.assertAlmostEqual(7 / 32, lab.pipeline_bubble_ratio(8, 32))
    self.assertAlmostEqual(7 / 39, lab.pipeline_bubble_fraction(8, 32))
    self.assertAlmostEqual(
        7 / 135, lab.pipeline_bubble_fraction(8, 32, virtual_stages=4)
    )
    self.assertEqual(32, lab.pipeline_peak_microbatches(8, 32, 'gpipe'))
    self.assertEqual(8, lab.pipeline_peak_microbatches(8, 32, '1f1b'))
    self.assertEqual(4, lab.pipeline_peak_microbatches(8, 4, '1f1b'))
    with self.assertRaises(ValueError):
      lab.pipeline_peak_microbatches(8, 32, 'dualpipe')

  def test_single_stage_vanishes_and_p2p_scales_with_virtual_stages(self):
    self.assertEqual(0.0, lab.pipeline_bubble_ratio(1, 16))
    self.assertEqual(0.0, lab.pipeline_bubble_fraction(1, 16))
    self.assertEqual(0.0, lab.pp_p2p_time(4096, 1024, 1, 50e9, latency_s=1e-5))
    t1 = lab.pp_p2p_time(4096, 1024, 4, 50e9)
    t4 = lab.pp_p2p_time(4096, 1024, 4, 50e9, virtual_stages=4)
    self.assertAlmostEqual(4.0 * t1, t4)


class RingAttentionTest(unittest.TestCase):

  def test_online_lse_merge_live_and_empty_rows_have_finite_grads(self):
    acc = jnp.array([[1.0, -2.0, 0.5]])
    lse = jnp.array([1.25])
    zero = jnp.zeros_like(acc)
    neg_inf = jnp.array([-jnp.inf])

    out_a, lse_a = lab.online_lse_merge(acc, lse, zero, neg_inf)
    np.testing.assert_allclose(out_a, acc, atol=1e-6)
    np.testing.assert_allclose(lse_a, lse, atol=1e-6)

    out_b, lse_b = lab.online_lse_merge(zero, neg_inf, acc, lse)
    np.testing.assert_allclose(out_b, acc, atol=1e-6)
    np.testing.assert_allclose(lse_b, lse, atol=1e-6)

    out_e, lse_e = lab.online_lse_merge(zero, neg_inf, zero, neg_inf)
    np.testing.assert_array_equal(out_e, zero)
    self.assertTrue(bool(jnp.isneginf(lse_e[0])))

    grads = jax.grad(
        lambda a, b: jnp.sum(lab.online_lse_merge(a, neg_inf, b, neg_inf)[0]),
        argnums=(0, 1),
    )(zero, zero)
    for g in grads:
      self.assertTrue(bool(jnp.all(jnp.isfinite(g))))
      np.testing.assert_array_equal(g, zero)

  def test_zigzag_reorder_and_restore_roundtrip(self):
    pos = jnp.arange(16)[None, :]
    reordered = lab.zigzag_reorder(pos, cp=4)
    # 8 chunks of length 2 paired as (0, 7), (1, 6), (2, 5), (3, 4).
    expected = [0, 1, 14, 15, 2, 3, 12, 13, 4, 5, 10, 11, 6, 7, 8, 9]
    np.testing.assert_array_equal(np.asarray(reordered[0]), expected)
    np.testing.assert_array_equal(
        np.asarray(lab.zigzag_restore(reordered, cp=4)), np.asarray(pos)
    )
    with self.assertRaises(ValueError):
      lab.zigzag_reorder(jnp.ones((1, 10)), cp=4)

  def test_ring_attention_contiguous_zigzag_and_empty_query_row(self):
    cp = 4
    mesh = _auto_mesh((cp,), ('cp',))
    kq, kk, kv, kc = jax.random.split(jax.random.key(5), 4)
    q = jax.random.normal(kq, (2, 16, 2, 3), dtype=jnp.float32) * 0.5
    k = jax.random.normal(kk, (2, 16, 2, 3), dtype=jnp.float32) * 0.5
    v = jax.random.normal(kv, (2, 16, 2, 3), dtype=jnp.float32) * 0.5
    cot = jax.random.normal(kc, (2, 16, 2, 3), dtype=jnp.float32) * 0.5
    pos = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32), (2, 16))
    s4 = NamedSharding(mesh, P(None, 'cp', None, None))
    s2 = NamedSharding(mesh, P(None, 'cp'))

    for causal in (True, False):
      ring_fn = lab.make_ring_attention(mesh, causal=causal)
      ref_out = _dense_attn(q, k, v, pos, pos, causal)
      ref_g = jax.grad(
          lambda a, b, c: jnp.sum(_dense_attn(a, b, c, pos, pos, causal) * cot),
          argnums=(0, 1, 2),
      )(q, k, v)

      # Contiguous placement.
      q_s, k_s, v_s = (jax.device_put(t, s4) for t in (q, k, v))
      pos_s = jax.device_put(pos, s2)
      cot_s = jax.device_put(cot, s4)
      ring_prims = _collect_primitives(
          jax.make_jaxpr(ring_fn)(q_s, k_s, v_s, pos_s, pos_s)
      )
      self.assertIn('shard_map', ring_prims)
      self.assertIn('scan', ring_prims)
      self.assertIn('ppermute', ring_prims)
      ring_hlo = (
          jax.jit(ring_fn)
          .lower(q_s, k_s, v_s, pos_s, pos_s)
          .compile()
          .as_text()
          or ''
      )
      self.assertIn('collective-permute', ring_hlo)
      got = jax.jit(ring_fn)(q_s, k_s, v_s, pos_s, pos_s)
      got_sharding = got.sharding
      self.assertIsInstance(got_sharding, NamedSharding)
      self.assertEqual(s4, got_sharding)
      self.assertEqual(P(None, 'cp', None, None), got_sharding.spec)
      np.testing.assert_allclose(np.asarray(got), np.asarray(ref_out), atol=1e-5)
      got_g = jax.jit(
          jax.grad(
              lambda a, b, c: jnp.sum(
                  ring_fn(a, b, c, pos_s, pos_s) * cot_s  # pylint: disable=cell-var-from-loop
              ),
              argnums=(0, 1, 2),
          )
      )(q_s, k_s, v_s)
      for rg, gg in zip(ref_g, got_g):
        np.testing.assert_allclose(np.asarray(gg), np.asarray(rg), atol=1e-5)

      # Zig-zag placement.
      qz, kz, vz, pz, cz = (
          jax.device_put(lab.zigzag_reorder(t, cp), s4 if t.ndim == 4 else s2)
          for t in (q, k, v, pos, cot)
      )
      got_z = jax.jit(ring_fn)(qz, kz, vz, pz, pz)
      np.testing.assert_allclose(
          np.asarray(lab.zigzag_restore(got_z, cp)),
          np.asarray(ref_out),
          atol=1e-5,
      )
      got_zg = jax.jit(
          jax.grad(
              lambda a, b, c: jnp.sum(
                  ring_fn(a, b, c, pz, pz) * cz  # pylint: disable=cell-var-from-loop
              ),
              argnums=(0, 1, 2),
          )
      )(qz, kz, vz)
      for rg, gg in zip(ref_g, got_zg):
        np.testing.assert_allclose(
            np.asarray(lab.zigzag_restore(gg, cp)), np.asarray(rg), atol=1e-5
        )

    # Wholly masked query row (q_pos = -1 < all kv_pos >= 0).
    ring_causal = lab.make_ring_attention(mesh, causal=True)
    q_pos_empty = pos.at[:, 0].set(-1)
    got_e = jax.jit(ring_causal)(
        jax.device_put(q, s4),
        jax.device_put(k, s4),
        jax.device_put(v, s4),
        jax.device_put(q_pos_empty, s2),
        jax.device_put(pos, s2),
    )
    np.testing.assert_array_equal(np.asarray(got_e[:, 0]), 0.0)


class RingAttentionStretchTest(unittest.TestCase):
  """After-class stretch: `ring_attention_min_seq_per_chip`."""

  def test_gqa_causal_and_noncausal_bounds(self):
    self.assertAlmostEqual(
        1147.5,
        lab.ring_attention_min_seq_per_chip(64, 8, 459e12, 100e9, causal=True),
    )
    self.assertAlmostEqual(
        573.75,
        lab.ring_attention_min_seq_per_chip(64, 8, 459e12, 100e9, causal=False),
    )


class ExpertParallelTest(unittest.TestCase):

  def test_capacity_aux_loss_skew_and_comm(self):
    self.assertEqual(160, lab.expert_capacity(4096, 2, 64, 1.25))
    self.assertEqual(1, lab.expert_capacity(0, 2, 64, 1.25))

    uniform = jnp.zeros((64, 8), dtype=jnp.float32)
    self.assertAlmostEqual(1.0, float(lab.aux_load_balance_loss(uniform, 2)))

    collapsed = jnp.zeros((32, 64), dtype=jnp.float32).at[:, 0].set(100.0)
    self.assertAlmostEqual(
        64.0, float(lab.aux_load_balance_loss(collapsed, 1)), places=4
    )

    indices = np.zeros((16, 1), dtype=np.int32)
    drop_frac, skew = lab.routing_skew_stats(
        indices, n_experts=8, ep=4, capacity=4
    )
    self.assertAlmostEqual(12 / 16, drop_frac)
    # Skew is computed BEFORE dropping: all 16 tokens land on device 0.
    self.assertAlmostEqual(4.0, skew)

    self.assertEqual(0.0, lab.ep_layer_comm_time(128, 512, 2, 1, 100e9))
    self.assertGreater(
        lab.ep_layer_comm_time(128, 512, 2, 4, 100e9, topology='ring'),
        lab.ep_layer_comm_time(128, 512, 2, 4, 100e9, topology='switch'),
    )


class PlannerTest(unittest.TestCase):

  def test_golden_memory_and_step_time_closed_form(self):
    m_8b = lab.ModelSpec(8_000_000_000, 32, 4096, 14336, 32, 8, 4096)
    m_70b = lab.ModelSpec(70_000_000_000, 80, 8192, 28672, 64, 8, 4096)
    c_8xh100 = lab.ClusterSpec(8, 989e12, 80.0, 450e9, 50e9, 8)
    c_256xh100 = lab.ClusterSpec(256, 989e12, 80.0, 450e9, 50e9, 8)
    c_slow_tp = lab.ClusterSpec(8, 989e12, 80.0, 450e9, 50e9, 4)

    # 8B FSDP=8 on 8xH100 (gbs=64, mbs=2, m=4):
    # state = 16 GB; remat boundary = 32 * 2 * 4096 * 4096 * 2 = 2.147483648 GB;
    # non-remat factor = 10 + 2 * (14336 / 4096) = 17 -> 36.507222016 GB acts.
    self.assertAlmostEqual(
        18.147483648,
        lab.estimate_plan_memory_gb(m_8b, (1, 8, 1, 1, 1), 64, 2, remat=True),
        places=6,
    )
    self.assertAlmostEqual(
        52.507222016,
        lab.estimate_plan_memory_gb(m_8b, (1, 8, 1, 1, 1), 64, 2, remat=False),
        places=6,
    )
    # Compute-bound: 6 * (64 * 4096) * 8e9 / (8 * 989e12) ~= 1.590357937 s.
    self.assertAlmostEqual(
        1.590357937,
        lab.estimate_plan_step_time_s(m_8b, c_8xh100, (1, 8, 1, 1, 1), 64, 2),
        places=6,
    )

    # 70B 5D (dp=2, fsdp=4, tp=8, pp=4, cp=1) on 256xH100 (gbs=1024, mbs=1):
    # state = 8.75 GB; 4 in-flight microbatches * 20 layers * 8,388,608 B
    # = 0.67108864 GB (remat) or 11.40850688 GB (no remat).
    self.assertAlmostEqual(
        9.42108864,
        lab.estimate_plan_memory_gb(
            m_70b, (2, 4, 8, 4, 1), 1024, 1, remat=True
        ),
        places=6,
    )
    self.assertAlmostEqual(
        20.15850688,
        lab.estimate_plan_memory_gb(
            m_70b, (2, 4, 8, 4, 1), 1024, 1, remat=False
        ),
        places=6,
    )
    # FSDP crosses fast_domain=8 -> slow link 50 GB/s:
    # 128 * 3 * (3/4) * (70e9 / 32 * 2) / 50e9 = 25.2 s exactly.
    self.assertAlmostEqual(
        25.2,
        lab.estimate_plan_step_time_s(
            m_70b, c_256xh100, (2, 4, 8, 4, 1), 1024, 1
        ),
        places=6,
    )

    # PP-bubble compute-bound plan (1, 1, 2, 16, 8) on 256xH100:
    # bubble = 15 / 1039 -> t_compute = t_ideal * 1039 / 1024 ~= 7.059737108 s.
    self.assertAlmostEqual(
        7.059737108,
        lab.estimate_plan_step_time_s(
            m_70b, c_256xh100, (1, 1, 2, 16, 8), 1024, 1
        ),
        places=6,
    )

    # TP=8 crosses fast_domain=4 -> slow link 50 GB/s -> TP-bound 9.620726743 s.
    self.assertAlmostEqual(
        9.620726743,
        lab.estimate_plan_step_time_s(m_8b, c_slow_tp, (1, 1, 8, 1, 1), 64, 2),
        places=6,
    )

  def test_three_cluster_scenarios_and_optimality(self):
    m_8b = lab.ModelSpec(8_000_000_000, 32, 4096, 14336, 32, 8, 4096)
    m_70b = lab.ModelSpec(70_000_000_000, 80, 8192, 28672, 64, 8, 4096)
    c_8xh100 = lab.ClusterSpec(8, 989e12, 80.0, 450e9, 50e9, 8)
    c_256xh100 = lab.ClusterSpec(256, 989e12, 80.0, 450e9, 50e9, 8)
    c_256xv5p = lab.ClusterSpec(256, 459e12, 95.0, 100e9, 25e9, 256)

    for model, cluster, gbs, mbs, expected_step_s in (
        (m_8b, c_8xh100, 64, 2, 1.590357937),
        (m_70b, c_256xh100, 1024, 1, 7.059737108),
        (m_70b, c_256xv5p, 1024, 2, 14.991895425),
    ):
      best_plan, report = lab.choose_best_plan(model, cluster, gbs, mbs)
      self.assertEqual(cluster.n_devices, math.prod(best_plan))
      self.assertLessEqual(report['memory_gb'], 0.85 * cluster.hbm_gb)
      self.assertAlmostEqual(
          expected_step_s, float(report['step_time_s']), places=6
      )
      self.assertEqual('COMPUTE', report['bottleneck'])
      for cand in lab.enumerate_5d_plans(
          cluster.n_devices,
          model.n_layers,
          model.n_kv_heads,
          model.seq_len,
          gbs,
      ):
        if gbs % (cand[0] * cand[1] * mbs) != 0:
          continue
        mem = lab.estimate_plan_memory_gb(model, cand, gbs, mbs)
        if mem <= 0.85 * cluster.hbm_gb:
          self.assertLessEqual(
              report['step_time_s'],
              lab.estimate_plan_step_time_s(model, cluster, cand, gbs, mbs)
              + 1e-12,
          )

    # Single TPU slice (fast_domain=256) avoids unnecessary deep pipelining.
    plan_v5p, _ = lab.choose_best_plan(m_70b, c_256xv5p, 1024, 2)
    self.assertEqual(1, plan_v5p[3])

  def test_infeasible_budget_and_nonintegral_microbatch_rejected(self):
    m_70b = lab.ModelSpec(70_000_000_000, 80, 8192, 28672, 64, 8, 4096)
    tiny_cluster = lab.ClusterSpec(8, 989e12, 16.0, 450e9, 50e9, 8)
    with self.assertRaises(ValueError):
      lab.choose_best_plan(m_70b, tiny_cluster, 64, 2)
    with self.assertRaises(ValueError):
      lab.estimate_plan_memory_gb(m_70b, (1, 8, 1, 1, 1), 12, 2)


class PlannerStretchTest(unittest.TestCase):
  """After-class stretch: `choose_best_moe_plan`."""

  def test_chooses_valid_moe_plan(self):
    moe = lab.MoeModelSpec(
        n_params_total=64_000_000_000,
        n_params_active=8_000_000_000,
        n_layers=32,
        n_moe_layers=32,
        d_model=4096,
        d_ff=2048,
        n_q_heads=32,
        n_kv_heads=8,
        n_experts=32,
        top_k=2,
        seq_len=4096,
    )
    cluster = lab.ClusterSpec(64, 989e12, 80.0, 450e9, 50e9, 8)
    plan, report = lab.choose_best_moe_plan(moe, cluster, 512, 2)
    dp, fsdp, tp, pp, cp, ep = plan
    self.assertEqual(64, dp * fsdp * tp * pp * cp)
    self.assertEqual(0, (dp * fsdp) % ep)
    self.assertEqual(0, moe.n_experts % ep)
    self.assertLessEqual(report['memory_gb'], 0.85 * cluster.hbm_gb)


if __name__ == '__main__':
  unittest.main()
