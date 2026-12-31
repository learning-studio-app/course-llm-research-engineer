"""Contracts for Lecture 14 or, with LAB_STARTER=1, learner code.

The four core classes (`ShardedMatmulTest`, `TpCostTest`, `AutoTpTest`,
`ShardMapTpTest`) cover the in-class functions. The `*StretchTest` classes cover
the after-class functions.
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


def _ref_swiglu(x, w_gate, w_up, w_down):
  return (jax.nn.silu(x @ w_gate) * (x @ w_up)) @ w_down


def _ref_gqa(x, wq, wk, wv, wo):
  q = jnp.einsum('btd,dqh->btqh', x, wq)
  k = jnp.einsum('btd,dkh->btkh', x, wk)
  v = jnp.einsum('btd,dkh->btkh', x, wv)
  b, t, n_q, d_head = q.shape
  n_kv = k.shape[2]
  q_g = q.reshape(b, t, n_kv, n_q // n_kv, d_head)
  scores = jnp.einsum('btkgh,bskh->bkgts', q_g, k) / math.sqrt(d_head)
  mask = jnp.tril(jnp.ones((t, t), dtype=jnp.bool_))
  weights = jax.nn.softmax(
      jnp.where(mask[None, None, None, :, :], scores, -jnp.inf), axis=-1
  )
  attn = jnp.einsum('bkgts,bskh->btkgh', weights, v).reshape(b, t, n_q, d_head)
  return jnp.einsum('btqh,qhd->btd', attn, wo)


class ShardedMatmulTest(unittest.TestCase):

  def test_all_nine_valid_pairs(self):
    cases = [
        (P(None, None), P(None, None), 0, 0, ('none', P(None, None))),
        (P('x', None), P(None, None), 0, 0, ('none', P('x', None))),
        (P(None, None), P(None, 'x'), 0, 0, ('none', P(None, 'x'))),
        (P(None, 'x'), P('x', None), 0, 0, ('all-reduce', P(None, None))),
        (P('x', None), P('x', None), 0, 0, ('all-gather-w', P('x', None))),
        (P(None, 'x'), P(None, None), 0, 0, ('all-gather-x', P(None, None))),
        (P(None, None), P('x', None), 0, 0, ('all-gather-w', P(None, None))),
        (P(None, 'x'), P(None, 'x'), 0, 0, ('all-gather-x', P(None, 'x'))),
        (P('x', None), P(None, 'x'), 100, 40, ('all-gather-w', P('x', None))),
        (P('x', None), P(None, 'x'), 40, 100, ('all-gather-x', P(None, 'x'))),
    ]
    for xs, ws, xb, wb, expected in cases:
      self.assertEqual(expected, lab.classify_sharded_matmul(xs, ws, xb, wb))

  def test_invalid_specs_rejected(self):
    with self.assertRaises(ValueError):
      lab.classify_sharded_matmul(P('x', 'x'), P())
    with self.assertRaises(ValueError):
      lab.classify_sharded_matmul(P('y', None), P())
    with self.assertRaises(ValueError):
      lab.classify_sharded_matmul(P(None, None, None), P())

  def test_verify_matmul_cases_numerically(self):
    mesh = _auto_mesh((8,), ('x',))
    kx, kw = jax.random.split(jax.random.key(0))
    x = jax.random.normal(kx, (16, 16), dtype=jnp.float32) * 0.25
    w = jax.random.normal(kw, (16, 16), dtype=jnp.float32) * 0.25
    for xs, ws in (
        (P('x', None), P()),
        (P(), P(None, 'x')),
        (P(None, 'x'), P('x', None)),
        (P('x', None), P('x', None)),
    ):
      out_spec, err = lab.verify_matmul_case(x, w, xs, ws, mesh)
      self.assertIsInstance(out_spec, P)
      self.assertLess(err, 1e-4)


class TpCostTest(unittest.TestCase):

  def test_max_tp_degree_canonical_anchors(self):
    self.assertEqual(
        8, lab.max_tp_degree(28672, 459e12, 100e9, n_kv_heads=8, swiglu=True)
    )
    self.assertEqual(
        2, lab.max_tp_degree(28672, 989e12, 50e9, n_kv_heads=8, swiglu=True)
    )
    self.assertEqual(
        4, lab.max_tp_degree(28672, 459e12, 100e9, n_kv_heads=4, swiglu=True)
    )
    self.assertEqual(
        1, lab.max_tp_degree(28672, 989e12, 50e9, n_kv_heads=8, swiglu=False)
    )

  def test_roofline_layer_comm_and_sequence_parallel_bytes(self):
    t_math, t_comm = lab.tp_mlp_roofline(1024, 512, 2048, 1, 1e14, 1e11)
    self.assertGreater(t_math, 0.0)
    self.assertEqual(0.0, t_comm)
    self.assertEqual(0.0, lab.tp_layer_comm_time(1024, 512, 1, 1e11))

    t_math_4, t_comm_4 = lab.tp_mlp_roofline(1024, 512, 2048, 4, 1e14, 1e11)
    self.assertAlmostEqual(t_math / 4.0, t_math_4)
    self.assertAlmostEqual(
        2.0 * (3 / 4) * (2 * 1024 * 512) / 1e11, t_comm_4
    )
    self.assertAlmostEqual(
        4.0 * t_comm_4, lab.tp_layer_comm_time(1024, 512, 4, 1e11)
    )
    self.assertEqual(
        1024 * 512 * 2, lab.residual_activation_bytes(1024, 512, 4)
    )
    self.assertEqual(
        256 * 512 * 2,
        lab.residual_activation_bytes(1024, 512, 4, sequence_parallel=True),
    )


class TpCostStretchTest(unittest.TestCase):
  """After-class stretch: `tp_fsdp_joint_roofline`."""

  def test_identifies_compute_tp_and_fsdp_bottlenecks(self):
    common = dict(
        tokens_per_dp=8192,
        d_model=4096,
        d_ff=11008,
        n_params_layer=200_000_000,
        tp=8,
        fsdp=8,
        peak_flops=459e12,
    )
    compute = lab.tp_fsdp_joint_roofline(
        **common, tp_bw_bps=10e12, fsdp_bw_bps=10e12
    )
    tp_lim = lab.tp_fsdp_joint_roofline(
        **common, tp_bw_bps=1e9, fsdp_bw_bps=10e12
    )
    fsdp_lim = lab.tp_fsdp_joint_roofline(
        **common, tp_bw_bps=10e12, fsdp_bw_bps=1e9
    )
    self.assertEqual('COMPUTE', compute['bottleneck'])
    self.assertEqual('TP_LINK', tp_lim['bottleneck'])
    self.assertEqual('FSDP_LINK', fsdp_lim['bottleneck'])


class AutoTpTest(unittest.TestCase):

  def test_block_shardings_and_auto_tp_swiglu_and_gqa_parity(self):
    mesh = _auto_mesh((2, 4), ('fsdp', 'tp'))
    shardings = lab.auto_tp_block_shardings(mesh)
    self.assertEqual(P('fsdp', 'tp'), shardings['w_gate'].spec)
    self.assertEqual(P('tp', 'fsdp'), shardings['w_down'].spec)
    self.assertEqual(P('fsdp', 'tp', None), shardings['wq'].spec)
    self.assertEqual(P('tp', None, 'fsdp'), shardings['wo'].spec)
    self.assertEqual(P(), shardings['attn_norm'].spec)
    self.assertEqual(P(), shardings['mlp_norm'].spec)

    keys = jax.random.split(jax.random.key(3), 9)
    x = jax.random.normal(keys[0], (2, 8, 8), dtype=jnp.float32) * 0.2
    cot = jax.random.normal(keys[1], (2, 8, 8), dtype=jnp.float32) * 0.2
    mlp_params = {
        'w_gate': jax.random.normal(keys[2], (8, 16), dtype=jnp.float32) * 0.2,
        'w_up': jax.random.normal(keys[3], (8, 16), dtype=jnp.float32) * 0.2,
        'w_down': jax.random.normal(keys[4], (16, 8), dtype=jnp.float32) * 0.2,
    }
    attn_params = {
        'wq': jax.random.normal(keys[5], (8, 8, 2), dtype=jnp.float32) * 0.2,
        'wk': jax.random.normal(keys[6], (8, 4, 2), dtype=jnp.float32) * 0.2,
        'wv': jax.random.normal(keys[7], (8, 4, 2), dtype=jnp.float32) * 0.2,
        'wo': jax.random.normal(keys[8], (8, 2, 8), dtype=jnp.float32) * 0.2,
    }
    mlp_s = {k: jax.device_put(v, shardings[k]) for k, v in mlp_params.items()}
    attn_s = {
        k: jax.device_put(v, shardings[k]) for k, v in attn_params.items()
    }

    for sp in (False, True):
      act_s = NamedSharding(mesh, P('fsdp', 'tp' if sp else None, None))
      x_s = jax.device_put(x, act_s)
      cot_s = jax.device_put(cot, act_s)

      mlp_fwd = jax.jit(
          lambda a, p, use_sp=sp: lab.auto_tp_swiglu(
              a, p, mesh, sequence_parallel=use_sp
          )
      )
      mlp_prims = _collect_primitives(
          jax.make_jaxpr(
              lambda a, p, use_sp=sp: lab.auto_tp_swiglu(
                  a, p, mesh, sequence_parallel=use_sp
              )
          )(x_s, mlp_s)
      )
      self.assertIn('sharding_constraint', mlp_prims)
      mlp_hlo = mlp_fwd.lower(x_s, mlp_s).compile().as_text() or ''
      self.assertIn('all-gather', mlp_hlo)
      if sp:
        self.assertTrue(
            'reduce-scatter' in mlp_hlo or 'all-reduce' in mlp_hlo
        )
      else:
        self.assertIn('all-reduce', mlp_hlo)
      mlp_out = mlp_fwd(x_s, mlp_s)
      mlp_out_sharding = mlp_out.sharding
      self.assertIsInstance(mlp_out_sharding, NamedSharding)
      self.assertEqual(act_s, mlp_out_sharding)
      self.assertEqual(act_s.spec, mlp_out_sharding.spec)

      def ref_mlp_loss(a, p):
        return jnp.sum(_ref_swiglu(a, p['w_gate'], p['w_up'], p['w_down']) * cot)

      def auto_mlp_loss(a, p, use_sp=sp):
        return jnp.sum(
            lab.auto_tp_swiglu(a, p, mesh, sequence_parallel=use_sp) * cot_s
        )

      ref_val, ref_g = jax.value_and_grad(ref_mlp_loss, argnums=(0, 1))(
          x, mlp_params
      )
      auto_val, auto_g = jax.jit(
          jax.value_and_grad(auto_mlp_loss, argnums=(0, 1))
      )(x_s, mlp_s)
      self.assertAlmostEqual(float(ref_val), float(auto_val), places=5)
      for rl, al in zip(
          jax.tree_util.tree_leaves(ref_g), jax.tree_util.tree_leaves(auto_g)
      ):
        np.testing.assert_allclose(np.asarray(al), np.asarray(rl), atol=1e-5)

      attn_fwd = jax.jit(
          lambda a, p, use_sp=sp: lab.auto_tp_gqa(
              a, p, mesh, sequence_parallel=use_sp
          )
      )
      attn_prims = _collect_primitives(
          jax.make_jaxpr(
              lambda a, p, use_sp=sp: lab.auto_tp_gqa(
                  a, p, mesh, sequence_parallel=use_sp
              )
          )(x_s, attn_s)
      )
      self.assertIn('sharding_constraint', attn_prims)
      attn_hlo = attn_fwd.lower(x_s, attn_s).compile().as_text() or ''
      self.assertIn('all-gather', attn_hlo)
      if sp:
        self.assertTrue(
            'reduce-scatter' in attn_hlo or 'all-reduce' in attn_hlo
        )
      else:
        self.assertIn('all-reduce', attn_hlo)
      attn_out = attn_fwd(x_s, attn_s)
      attn_out_sharding = attn_out.sharding
      self.assertIsInstance(attn_out_sharding, NamedSharding)
      self.assertEqual(act_s, attn_out_sharding)
      self.assertEqual(act_s.spec, attn_out_sharding.spec)

      def ref_attn_loss(a, p):
        return jnp.sum(_ref_gqa(a, p['wq'], p['wk'], p['wv'], p['wo']) * cot)

      def auto_attn_loss(a, p, use_sp=sp):
        return jnp.sum(
            lab.auto_tp_gqa(a, p, mesh, sequence_parallel=use_sp) * cot_s
        )

      ref_av, ref_ag = jax.value_and_grad(ref_attn_loss, argnums=(0, 1))(
          x, attn_params
      )
      auto_av, auto_ag = jax.jit(
          jax.value_and_grad(auto_attn_loss, argnums=(0, 1))
      )(x_s, attn_s)
      self.assertAlmostEqual(float(ref_av), float(auto_av), places=5)
      for rl, al in zip(
          jax.tree_util.tree_leaves(ref_ag), jax.tree_util.tree_leaves(auto_ag)
      ):
        np.testing.assert_allclose(np.asarray(al), np.asarray(rl), atol=1e-5)


class ShardMapTpTest(unittest.TestCase):

  def test_shard_map_swiglu_sp_and_gqa_match_reference(self):
    mesh = _auto_mesh((4,), ('tp',))
    keys = jax.random.split(jax.random.key(11), 9)
    x = jax.random.normal(keys[0], (2, 8, 8), dtype=jnp.float32) * 0.2
    cot = jax.random.normal(keys[1], (2, 8, 8), dtype=jnp.float32) * 0.2
    wg = jax.random.normal(keys[2], (8, 16), dtype=jnp.float32) * 0.2
    wu = jax.random.normal(keys[3], (8, 16), dtype=jnp.float32) * 0.2
    wd = jax.random.normal(keys[4], (16, 8), dtype=jnp.float32) * 0.2

    rep = NamedSharding(mesh, P(None, None, None))
    sp_s = NamedSharding(mesh, P(None, 'tp', None))
    col = NamedSharding(mesh, P(None, 'tp'))
    row = NamedSharding(mesh, P('tp', None))

    wg_s = jax.device_put(wg, col)
    wu_s = jax.device_put(wu, col)
    wd_s = jax.device_put(wd, row)

    ref_out = _ref_swiglu(x, wg, wu, wd)
    ref_grads = jax.grad(
        lambda a, b, c, d: jnp.sum(_ref_swiglu(a, b, c, d) * cot),
        argnums=(0, 1, 2, 3),
    )(x, wg, wu, wd)

    tp_fn = lab.make_shard_map_swiglu(mesh)
    x_rep = jax.device_put(x, rep)
    cot_rep = jax.device_put(cot, rep)
    tp_prims = _collect_primitives(
        jax.make_jaxpr(tp_fn)(x_rep, wg_s, wu_s, wd_s)
    )
    self.assertIn('shard_map', tp_prims)
    self.assertTrue(
        bool(tp_prims & {'psum', 'psum_invariant'}),
        f'Expected psum collective in {tp_prims}',
    )
    tp_hlo = (
        jax.jit(tp_fn).lower(x_rep, wg_s, wu_s, wd_s).compile().as_text() or ''
    )
    self.assertIn('all-reduce', tp_hlo)
    tp_out = jax.jit(tp_fn)(x_rep, wg_s, wu_s, wd_s)
    tp_out_sharding = tp_out.sharding
    self.assertIsInstance(tp_out_sharding, NamedSharding)
    self.assertEqual(rep, tp_out_sharding)
    tp_grads = jax.jit(
        jax.grad(
            lambda a, b, c, d: jnp.sum(tp_fn(a, b, c, d) * cot_rep),
            argnums=(0, 1, 2, 3),
        )
    )(x_rep, wg_s, wu_s, wd_s)
    np.testing.assert_allclose(np.asarray(tp_out), np.asarray(ref_out), atol=1e-5)
    for rg, tg in zip(ref_grads, tp_grads):
      np.testing.assert_allclose(np.asarray(tg), np.asarray(rg), atol=1e-5)

    sp_fn = lab.make_shard_map_sp_swiglu(mesh)
    x_sp = jax.device_put(x, sp_s)
    cot_sp = jax.device_put(cot, sp_s)
    sp_prims = _collect_primitives(
        jax.make_jaxpr(sp_fn)(x_sp, wg_s, wu_s, wd_s)
    )
    self.assertIn('shard_map', sp_prims)
    self.assertIn('all_gather', sp_prims)
    self.assertIn('reduce_scatter', sp_prims)
    sp_hlo = (
        jax.jit(sp_fn).lower(x_sp, wg_s, wu_s, wd_s).compile().as_text() or ''
    )
    self.assertIn('all-gather', sp_hlo)
    self.assertTrue('reduce-scatter' in sp_hlo or 'all-reduce' in sp_hlo)
    sp_out = jax.jit(sp_fn)(x_sp, wg_s, wu_s, wd_s)
    sp_out_sharding = sp_out.sharding
    self.assertIsInstance(sp_out_sharding, NamedSharding)
    self.assertEqual(sp_s, sp_out_sharding)
    self.assertEqual(P(None, 'tp', None), sp_out_sharding.spec)
    self.assertEqual((2, 2, 8), sp_out.addressable_shards[0].data.shape)
    sp_grads = jax.jit(
        jax.grad(
            lambda a, b, c, d: jnp.sum(sp_fn(a, b, c, d) * cot_sp),
            argnums=(0, 1, 2, 3),
        )
    )(x_sp, wg_s, wu_s, wd_s)
    np.testing.assert_allclose(np.asarray(sp_out), np.asarray(ref_out), atol=1e-5)
    for rg, sg in zip(ref_grads, sp_grads):
      np.testing.assert_allclose(np.asarray(sg), np.asarray(rg), atol=1e-5)

    wq = jax.random.normal(keys[5], (8, 8, 2), dtype=jnp.float32) * 0.2
    wk = jax.random.normal(keys[6], (8, 4, 2), dtype=jnp.float32) * 0.2
    wv = jax.random.normal(keys[7], (8, 4, 2), dtype=jnp.float32) * 0.2
    wo = jax.random.normal(keys[8], (8, 2, 8), dtype=jnp.float32) * 0.2
    gqa_fn = lab.make_shard_map_gqa(mesh)
    h_col = NamedSharding(mesh, P(None, 'tp', None))
    h_row = NamedSharding(mesh, P('tp', None, None))
    wq_s = jax.device_put(wq, h_col)
    wk_s = jax.device_put(wk, h_col)
    wv_s = jax.device_put(wv, h_col)
    wo_s = jax.device_put(wo, h_row)
    gqa_prims = _collect_primitives(
        jax.make_jaxpr(gqa_fn)(x_rep, wq_s, wk_s, wv_s, wo_s)
    )
    self.assertIn('shard_map', gqa_prims)
    self.assertTrue(
        bool(gqa_prims & {'psum', 'psum_invariant'}),
        f'Expected psum collective in {gqa_prims}',
    )
    gqa_hlo = (
        jax.jit(gqa_fn)
        .lower(x_rep, wq_s, wk_s, wv_s, wo_s)
        .compile()
        .as_text()
        or ''
    )
    self.assertIn('all-reduce', gqa_hlo)
    gqa_out = jax.jit(gqa_fn)(x_rep, wq_s, wk_s, wv_s, wo_s)
    gqa_out_sharding = gqa_out.sharding
    self.assertIsInstance(gqa_out_sharding, NamedSharding)
    self.assertEqual(rep, gqa_out_sharding)
    np.testing.assert_allclose(
        np.asarray(gqa_out), np.asarray(_ref_gqa(x, wq, wk, wv, wo)), atol=1e-5
    )
    ref_gqa_g = jax.grad(
        lambda a, b, c, d, e: jnp.sum(_ref_gqa(a, b, c, d, e) * cot),
        argnums=(0, 1, 2, 3, 4),
    )(x, wq, wk, wv, wo)
    got_gqa_g = jax.jit(
        jax.grad(
            lambda a, b, c, d, e: jnp.sum(gqa_fn(a, b, c, d, e) * cot_rep),
            argnums=(0, 1, 2, 3, 4),
        )
    )(x_rep, wq_s, wk_s, wv_s, wo_s)
    for rg, gg in zip(ref_gqa_g, got_gqa_g):
      np.testing.assert_allclose(np.asarray(gg), np.asarray(rg), atol=1e-5)


class ShardMapTpStretchTest(unittest.TestCase):
  """After-class stretch: `make_shard_map_2d_swiglu`."""

  def test_2d_fsdp_tp_swiglu_forward_and_grad_match_reference(self):
    mesh = _auto_mesh((2, 4), ('fsdp', 'tp'))
    keys = jax.random.split(jax.random.key(19), 5)
    x = jax.random.normal(keys[0], (4, 6, 8), dtype=jnp.float32) * 0.2
    cot = jax.random.normal(keys[1], (4, 6, 8), dtype=jnp.float32) * 0.2
    wg = jax.random.normal(keys[2], (8, 16), dtype=jnp.float32) * 0.2
    wu = jax.random.normal(keys[3], (8, 16), dtype=jnp.float32) * 0.2
    wd = jax.random.normal(keys[4], (16, 8), dtype=jnp.float32) * 0.2

    fn_2d = lab.make_shard_map_2d_swiglu(mesh)
    act_2d_s = NamedSharding(mesh, P('fsdp', None, None))
    x_s = jax.device_put(x, act_2d_s)
    cot_s = jax.device_put(cot, act_2d_s)
    wg_s = jax.device_put(wg, NamedSharding(mesh, P('fsdp', 'tp')))
    wu_s = jax.device_put(wu, NamedSharding(mesh, P('fsdp', 'tp')))
    wd_s = jax.device_put(wd, NamedSharding(mesh, P('tp', 'fsdp')))

    prims_2d = _collect_primitives(jax.make_jaxpr(fn_2d)(x_s, wg_s, wu_s, wd_s))
    self.assertIn('shard_map', prims_2d)
    self.assertIn('all_gather', prims_2d)
    self.assertTrue(
        bool(prims_2d & {'psum', 'psum_invariant'}),
        f'Expected psum collective in {prims_2d}',
    )
    hlo_2d = (
        jax.jit(fn_2d).lower(x_s, wg_s, wu_s, wd_s).compile().as_text() or ''
    )
    self.assertIn('all-gather', hlo_2d)
    self.assertIn('all-reduce', hlo_2d)

    out = jax.jit(fn_2d)(x_s, wg_s, wu_s, wd_s)
    out_sharding = out.sharding
    self.assertIsInstance(out_sharding, NamedSharding)
    self.assertEqual(act_2d_s, out_sharding)
    np.testing.assert_allclose(
        np.asarray(out), np.asarray(_ref_swiglu(x, wg, wu, wd)), atol=1e-5
    )
    ref_g = jax.grad(
        lambda a, b, c, d: jnp.sum(_ref_swiglu(a, b, c, d) * cot),
        argnums=(0, 1, 2, 3),
    )(x, wg, wu, wd)
    got_g = jax.jit(
        jax.grad(
            lambda a, b, c, d: jnp.sum(fn_2d(a, b, c, d) * cot_s),
            argnums=(0, 1, 2, 3),
        )
    )(x_s, wg_s, wu_s, wd_s)
    for rg, gg in zip(ref_g, got_g):
      np.testing.assert_allclose(np.asarray(gg), np.asarray(rg), atol=1e-5)


if __name__ == '__main__':
  unittest.main()
