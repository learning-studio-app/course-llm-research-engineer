"""Contracts for Lecture 21 or, with LAB_STARTER=1, learner code.

The four core classes (`KvCacheTest`, `PagedAttentionTest`,
`ContinuousBatcherTest`, `PartitioningTest`) cover the in-class functions. The
`*StretchTest` classes cover the after-class functions.
"""

import importlib
import math
import os
import unittest

os.environ.setdefault('XLA_FLAGS', '--xla_force_host_platform_device_count=8')

import jax  # pylint: disable=g-import-not-at-top
import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
import numpy as np  # pylint: disable=g-import-not-at-top

_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
lab = importlib.import_module(
    f'{__package__}.{_MODULE}' if __package__ else _MODULE
)


class KvCacheTest(unittest.TestCase):

  def test_kv_cache_bytes_llama70b_per_token(self):
    self.assertEqual(327_680, lab.kv_cache_bytes(1, 1, 80, 8, 128, 2))
    self.assertEqual(0, lab.kv_cache_bytes(4, 0, 80, 8, 128, 2))
    with self.assertRaises(ValueError):
      lab.kv_cache_bytes(1, 1, 1, 1, 1, 0)

  def test_init_and_update_do_not_advance_cursor_or_change_shape(self):
    cfg = lab.ModelConfig(n_layers=2, n_q_heads=4, n_kv_heads=2, d_model=16)
    cache = lab.init_kv_cache(cfg, batch_size=2, max_len=12, dtype=jnp.float32)
    self.assertEqual((2, 2, 12, 2, 4), cache.k.shape)
    self.assertEqual((2, 2, 12, 2, 4), cache.v.shape)
    self.assertEqual(0, int(cache.pos))
    k_new = jnp.ones((2, 3, 2, 4), dtype=jnp.float32) * 5.0
    v_new = jnp.ones((2, 3, 2, 4), dtype=jnp.float32) * -2.0
    updated = lab.update_kv_cache(cache, 1, k_new, v_new)
    self.assertEqual(0, int(updated.pos))
    self.assertEqual(cache.k.shape, updated.k.shape)
    np.testing.assert_allclose(updated.k[1, :, :3], 5.0)
    np.testing.assert_allclose(updated.v[1, :, :3], -2.0)
    np.testing.assert_allclose(updated.k[0], 0.0)

  def test_prefill_and_decode_match_uncached_forward(self):
    cfg = lab.ModelConfig(
        vocab_size=32,
        d_model=16,
        n_layers=2,
        n_q_heads=4,
        n_kv_heads=2,
        d_ff=32,
        max_seq_len=64,
    )
    params = lab.init_model_params(jax.random.key(0), cfg, dtype=jnp.float32)
    tokens = jax.random.randint(jax.random.key(1), (2, 40), 0, cfg.vocab_size)
    expected = lab.uncached_forward(params, tokens, cfg)

    cache = lab.init_kv_cache(cfg, batch_size=2, max_len=48, dtype=jnp.float32)
    prefill_len = 8
    logits_p, cache = lab.cached_forward_step(
        params, tokens[:, :prefill_len], cache, cfg
    )
    self.assertEqual(prefill_len, int(cache.pos))
    np.testing.assert_allclose(
        logits_p, expected[:, :prefill_len], atol=1e-4, rtol=1e-4
    )

    for t in range(prefill_len, 40):
      logits_t, cache = lab.cached_forward_step(
          params, tokens[:, t : t + 1], cache, cfg
      )
      self.assertEqual(t + 1, int(cache.pos))
      self.assertEqual((2, 2, 48, 2, 4), cache.k.shape)
      np.testing.assert_allclose(
          logits_t, expected[:, t : t + 1], atol=1e-4, rtol=1e-4
      )

  def test_decode_step_roofline_h100_critical_batch(self):
    t_math, t_hbm, itl, tps, b_crit = lab.decode_step_roofline(
        n_params=70_000_000_000,
        n_layers=80,
        n_q=64,
        n_kv=8,
        d_head=128,
        batch=1,
        seq_len=1,
        peak_flops=989e12,
        hbm_bw=3.35e12,
    )
    self.assertAlmostEqual(989.0 / 3.35, b_crit, places=4)
    expected_t_hbm_s1 = (140e9 + 327_680.0) / 3.35e12
    expected_t_math_s1 = (
        2.0 * 70e9 + 4.0 * 80 * 1 * 1 * 64 * 128
    ) / 989e12
    self.assertAlmostEqual(expected_t_hbm_s1, t_hbm, places=9)
    self.assertAlmostEqual(expected_t_math_s1, t_math, places=9)
    self.assertGreater(t_hbm, t_math)
    self.assertAlmostEqual(t_hbm, itl)
    self.assertAlmostEqual(1.0 / itl, tps)

    # Zero-context weight-only HBM floor: exact 140e9 / 3.35e12.
    _, t_hbm_s0, _, _, _ = lab.decode_step_roofline(
        n_params=70_000_000_000,
        n_layers=80,
        n_q=64,
        n_kv=8,
        d_head=128,
        batch=1,
        seq_len=0,
        peak_flops=989e12,
        hbm_bw=3.35e12,
    )
    self.assertAlmostEqual(140e9 / 3.35e12, t_hbm_s0, places=9)

    # Long-S context noticeably grows KV HBM traffic and ITL.
    long_s = 131_072
    t_math_long, t_hbm_long, itl_long, _, _ = lab.decode_step_roofline(
        n_params=70_000_000_000,
        n_layers=80,
        n_q=64,
        n_kv=8,
        d_head=128,
        batch=1,
        seq_len=long_s,
        peak_flops=989e12,
        hbm_bw=3.35e12,
    )
    expected_t_hbm_long = (140e9 + 327_680.0 * long_s) / 3.35e12
    self.assertAlmostEqual(expected_t_hbm_long, t_hbm_long, places=9)
    self.assertGreater(t_hbm_long, t_hbm * 1.25)
    self.assertGreater(t_hbm_long, t_math_long)
    self.assertAlmostEqual(t_hbm_long, itl_long)

    # Large-B above b_crit flips decode from HBM-bound to compute-bound.
    big_b = 512
    t_math_big, t_hbm_big, itl_big, tps_big, _ = lab.decode_step_roofline(
        n_params=70_000_000_000,
        n_layers=80,
        n_q=64,
        n_kv=8,
        d_head=128,
        batch=big_b,
        seq_len=1,
        peak_flops=989e12,
        hbm_bw=3.35e12,
    )
    expected_t_math_big = (
        2.0 * 70e9 * big_b + 4.0 * 80 * big_b * 1 * 64 * 128
    ) / 989e12
    expected_t_hbm_big = (140e9 + big_b * 327_680.0) / 3.35e12
    self.assertAlmostEqual(expected_t_math_big, t_math_big, places=9)
    self.assertAlmostEqual(expected_t_hbm_big, t_hbm_big, places=9)
    self.assertGreater(t_math_big, t_hbm_big)
    self.assertAlmostEqual(t_math_big, itl_big)
    self.assertAlmostEqual(big_b / itl_big, tps_big, places=6)


class KvCacheStretchTest(unittest.TestCase):

  def test_static_shape_cache_traces_decode_only_once(self):
    cfg = lab.ModelConfig(
        vocab_size=24, d_model=16, n_layers=2, n_q_heads=4, n_kv_heads=2
    )
    params = lab.init_model_params(jax.random.key(2), cfg, dtype=jnp.float32)
    prompt = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)
    prefill_t, decode_t = lab.prefill_then_decode_trace_count(
        params, prompt, n_decode_steps=6, max_len=16, cfg=cfg
    )
    self.assertEqual((1, 1), (prefill_t, decode_t))


class PagedAttentionTest(unittest.TestCase):

  def test_fork_20_tokens_and_cow_append(self):
    alloc = lab.BlockAllocator(num_blocks=6, block_size=16)
    for _ in range(20):
      _, _, copy_src = lab.append_slot(alloc, 0)
      self.assertIsNone(copy_src)
    parent_before = alloc.block_table(0)
    self.assertEqual(2, len(parent_before))
    self.assertEqual(4, alloc.num_free)

    lab.fork_sequence_cow(alloc, 0, 1)
    self.assertEqual(parent_before, alloc.block_table(1))
    self.assertEqual(2, alloc.ref_counts[parent_before[0]])
    self.assertEqual(2, alloc.ref_counts[parent_before[1]])
    self.assertEqual(4, alloc.num_free)

    new_pb, offset, copy_src = lab.append_slot(alloc, 1)
    self.assertEqual(4, offset)
    self.assertEqual(parent_before[1], copy_src)
    self.assertNotEqual(parent_before[1], new_pb)
    self.assertEqual(parent_before, alloc.block_table(0))
    self.assertEqual([parent_before[0], new_pb], alloc.block_table(1))
    self.assertEqual(2, alloc.ref_counts[parent_before[0]])
    self.assertEqual(1, alloc.ref_counts[parent_before[1]])
    self.assertEqual(1, alloc.ref_counts[new_pb])

    alloc.free(0)
    self.assertEqual(1, alloc.ref_counts[parent_before[0]])
    self.assertEqual(0, alloc.ref_counts[parent_before[1]])
    alloc.free(1)
    self.assertEqual(6, alloc.num_free)

  def test_paged_attention_matches_contiguous(self):
    num_blocks, block_size, n_q, n_kv, d_h = 8, 4, 4, 2, 8
    seq_len = 10
    keys = jax.random.split(jax.random.key(7), 3)
    k_seq = jax.random.normal(keys[0], (seq_len, n_kv, d_h))
    v_seq = jax.random.normal(keys[1], (seq_len, n_kv, d_h))
    q = jax.random.normal(keys[2], (n_q, d_h))

    k_pool = jnp.zeros((num_blocks, block_size, n_kv, d_h))
    v_pool = jnp.zeros((num_blocks, block_size, n_kv, d_h))
    table_list = [5, 1, 6, 0]
    for t in range(seq_len):
      pb = table_list[t // block_size]
      off = t % block_size
      k_pool = k_pool.at[pb, off].set(k_seq[t])
      v_pool = v_pool.at[pb, off].set(v_seq[t])

    out_paged = lab.paged_attention_step(
        q, k_pool, v_pool, jnp.array(table_list, dtype=jnp.int32), seq_len
    )
    group = n_q // n_kv
    scores = jnp.einsum(
        'ngd,tnd->ngt', q.reshape(n_kv, group, d_h), k_seq
    ) / math.sqrt(d_h)
    weights = jax.nn.softmax(scores, axis=-1)
    out_dense = jnp.einsum('ngt,tnd->ngd', weights, v_seq).reshape(n_q, d_h)
    np.testing.assert_allclose(out_paged, out_dense, atol=1e-5, rtol=1e-5)

  def test_internal_fragmentation_ratio(self):
    self.assertAlmostEqual(12 / 32, lab.internal_fragmentation_ratio([20], 16))
    self.assertEqual(0.0, lab.internal_fragmentation_ratio([16, 32], 16))
    self.assertEqual(0.0, lab.internal_fragmentation_ratio([], 16))


class PagedAttentionStretchTest(unittest.TestCase):

  def test_prefix_hash_reuse_shares_matching_full_blocks(self):
    alloc = lab.BlockAllocator(num_blocks=8, block_size=4)
    cache: dict[str, int] = {}
    t0, r0 = lab.prefix_hash_reuse(alloc, 0, [1, 2, 3, 4, 5, 6, 7, 8, 9], cache)
    t1, r1 = lab.prefix_hash_reuse(alloc, 1, [1, 2, 3, 4, 5, 6, 7, 8, 99], cache)
    self.assertEqual(0, r0)
    self.assertEqual(2, r1)
    self.assertEqual(t0[:2], t1[:2])
    self.assertNotEqual(t0[2], t1[2])
    alloc.free(0)
    alloc.free(1)
    self.assertEqual(8, alloc.num_free)

  def test_prefix_hash_reuse_free_and_reallocate_does_not_alias(self):
    # 1 block: cache prefix A, free A, reallocate same block to B, then request A.
    alloc1 = lab.BlockAllocator(num_blocks=1, block_size=4)
    cache1: dict[str, int] = {}
    t_a, r_a = lab.prefix_hash_reuse(alloc1, 0, [1, 2, 3, 4], cache1)
    self.assertEqual([0], t_a)
    self.assertEqual(0, r_a)
    alloc1.free(0)

    t_b, r_b = lab.prefix_hash_reuse(alloc1, 1, [9, 8, 7, 6], cache1)
    self.assertEqual([0], t_b)
    self.assertEqual(0, r_b)
    with self.assertRaises(RuntimeError):
      lab.prefix_hash_reuse(alloc1, 2, [1, 2, 3, 4], cache1)
    self.assertEqual(1, alloc1.ref_counts[0])

    # 2 blocks: requesting A after B reuses A's old block allocates a fresh block.
    alloc2 = lab.BlockAllocator(num_blocks=2, block_size=4)
    cache2: dict[str, int] = {}
    t2_a, _ = lab.prefix_hash_reuse(alloc2, 0, [1, 2, 3, 4], cache2)
    alloc2.free(0)
    t2_b, _ = lab.prefix_hash_reuse(alloc2, 1, [9, 8, 7, 6], cache2)
    self.assertEqual(t2_a, t2_b)
    t2_a_new, r2_a_new = lab.prefix_hash_reuse(alloc2, 2, [1, 2, 3, 4], cache2)
    self.assertEqual(0, r2_a_new)
    self.assertNotEqual(t2_b, t2_a_new)
    self.assertEqual(1, alloc2.ref_counts[t2_b[0]])
    self.assertEqual(1, alloc2.ref_counts[t2_a_new[0]])


class ContinuousBatcherTest(unittest.TestCase):

  def test_budget_six_two_decodes_leave_four_prefill_tokens(self):
    alloc = lab.BlockAllocator(num_blocks=16, block_size=8)
    for rid in (0, 1):
      for _ in range(4):
        alloc.append_slot(rid)
    for _ in range(2):
      alloc.append_slot(2)
    running = [
        lab.RequestState(0, 0, prompt_len=4, output_len=5, prefilled=4),
        lab.RequestState(1, 0, prompt_len=4, output_len=5, prefilled=4),
        lab.RequestState(2, 0, prompt_len=10, output_len=3, prefilled=2),
    ]
    waiting: list[lab.RequestState] = []
    batcher = lab.ContinuousBatcher(alloc, token_budget=6, max_batch=4)
    scheduled, preempted = lab.schedule_step(batcher, waiting, running)
    self.assertEqual([], preempted)
    self.assertEqual(
        [
            lab.ScheduledItem(0, 'decode', 1),
            lab.ScheduledItem(1, 'decode', 1),
            lab.ScheduledItem(2, 'prefill', 4),
        ],
        scheduled,
    )
    self.assertEqual(6, running[2].prefilled)

  def test_lifo_preemption_and_no_double_counting(self):
    reqs = [
        lab.RequestState(0, 0, prompt_len=4, output_len=6),
        lab.RequestState(1, 0, prompt_len=4, output_len=6),
        lab.RequestState(2, 0, prompt_len=4, output_len=6),
    ]
    # Tight pool (4 blocks * 4 tokens = 16 slots) forces preemption.
    metrics = lab.simulate_workload(
        reqs, 'continuous', num_blocks=4, block_size=4, token_budget=8, max_batch=3
    )
    self.assertEqual(18.0, metrics['total_output_tokens'])

    # Direct LIFO check: r0 needs a new block, preempts most-recent r1.
    alloc = lab.BlockAllocator(num_blocks=2, block_size=4)
    for _ in range(4):
      alloc.append_slot(0)
      alloc.append_slot(1)
    r0 = lab.RequestState(0, 0, prompt_len=2, output_len=5, prefilled=2, decoded=2)
    r1 = lab.RequestState(1, 0, prompt_len=2, output_len=5, prefilled=2, decoded=2)
    waiting: list[lab.RequestState] = []
    running = [r0, r1]
    batcher = lab.ContinuousBatcher(alloc, token_budget=4, max_batch=2)
    scheduled, preempted = lab.schedule_step(batcher, waiting, running)
    self.assertEqual([1], preempted)
    self.assertEqual([lab.ScheduledItem(0, 'decode', 1)], scheduled)
    self.assertEqual(1, waiting[0].req_id)
    self.assertEqual(0, waiting[0].prefilled)
    self.assertEqual(4, waiting[0].prompt_len)
    self.assertEqual(3, waiting[0].output_len)

  def test_single_request_too_large_raises(self):
    alloc = lab.BlockAllocator(num_blocks=1, block_size=4)
    for _ in range(4):
      alloc.append_slot(0)
    running = [lab.RequestState(0, 0, prompt_len=4, output_len=2, prefilled=4)]
    batcher = lab.ContinuousBatcher(alloc, token_budget=4, max_batch=2)
    with self.assertRaises(ValueError):
      lab.schedule_step(batcher, [], running)

  def test_invalid_pool_budget_and_batch_limits_rejected(self):
    with self.assertRaises(ValueError):
      lab.BlockAllocator(num_blocks=0, block_size=4)
    req = [lab.RequestState(0, arrival_step=0, prompt_len=4, output_len=2)]
    with self.assertRaises(ValueError):
      lab.simulate_workload(req, 'continuous', num_blocks=0, block_size=4)
    with self.assertRaises(ValueError):
      lab.simulate_workload(req, 'static', num_blocks=0, block_size=4)

    alloc = lab.BlockAllocator(num_blocks=4, block_size=4)
    for bad_budget in (0, -2):
      with self.assertRaises(ValueError):
        lab.ContinuousBatcher(alloc, token_budget=bad_budget, max_batch=2)
      with self.assertRaises(ValueError):
        lab.simulate_workload(
            req, 'continuous', num_blocks=4, block_size=4, token_budget=bad_budget
        )
    for bad_batch in (0, -1):
      with self.assertRaises(ValueError):
        lab.ContinuousBatcher(alloc, token_budget=4, max_batch=bad_batch)
      with self.assertRaises(ValueError):
        lab.simulate_workload(
            req, 'continuous', num_blocks=4, block_size=4, max_batch=bad_batch
        )

  def test_continuous_beats_static_on_heavy_tail(self):
    lengths = [128, 8, 8, 8, 8, 8, 8, 8]
    reqs = [
        lab.RequestState(i, arrival_step=0, prompt_len=8, output_len=out)
        for i, out in enumerate(lengths)
    ]
    static_m = lab.simulate_workload(
        reqs, 'static', num_blocks=256, block_size=8, token_budget=32, max_batch=4
    )
    cont_m = lab.simulate_workload(
        reqs,
        'continuous',
        num_blocks=256,
        block_size=8,
        token_budget=32,
        max_batch=4,
    )
    self.assertEqual(sum(lengths), int(static_m['total_output_tokens']))
    self.assertEqual(sum(lengths), int(cont_m['total_output_tokens']))
    self.assertGreater(cont_m['tokens_per_step'], static_m['tokens_per_step'])
    self.assertLess(cont_m['mean_ttft'], static_m['mean_ttft'])


class ContinuousBatcherStretchTest(unittest.TestCase):

  def test_compare_swap_vs_recompute(self):
    fast_swap = lab.compare_swap_vs_recompute(
        kv_bytes=1_000_000,
        pcie_bw=32e9,
        prefill_flops=1e12,
        effective_flops=1e14,
    )
    self.assertEqual('swap', fast_swap['recommended'])
    fast_recompute = lab.compare_swap_vs_recompute(
        kv_bytes=1_000_000_000,
        pcie_bw=1e9,
        prefill_flops=1e12,
        effective_flops=1e14,
    )
    self.assertEqual('recompute', fast_recompute['recommended'])


class PartitioningTest(unittest.TestCase):

  def _model_and_hw(self):
    model = lab.ServingModelSpec(
        n_params=70_000_000_000,
        n_layers=80,
        d_model=8192,
        d_ff=28672,
        n_q=64,
        n_kv=8,
        d_head=128,
        bytes_per_elem=2,
    )
    hw = lab.HardwareSpec(
        peak_flops=989e12,
        hbm_bw=3.35e12,
        hbm_bytes=80_000_000_000,
        ici_bw=450e9,
        hop_latency_s=1e-6,
    )
    return model, hw

  def test_allreduce_zero_at_one_chip(self):
    self.assertEqual(0.0, lab.allreduce_time_s(1_000_000, 1, 450e9, 1e-6))
    t4 = lab.allreduce_time_s(400.0, 4, 100.0, 0.5)
    self.assertAlmostEqual(2.0 * 3 / 4 * 4.0 + 2.0 * 3 * 0.5, t4)

  def test_kv_replication_and_oom_rejection(self):
    model, hw = self._model_and_hw()
    self.assertIsNone(lab.layout_1d_ws_decode(model, hw, tp=1, dp=1, batch=1, seq_len=128))
    m8 = lab.layout_1d_ws_decode(model, hw, tp=8, dp=1, batch=1, seq_len=1024)
    m16 = lab.layout_1d_ws_decode(model, hw, tp=16, dp=1, batch=1, seq_len=1024)
    self.assertIsNotNone(m8)
    self.assertIsNotNone(m16)
    self.assertEqual(1, m8.kv_replication)
    self.assertEqual(2, m16.kv_replication)
    self.assertEqual(2 * (8 * m8.kv_per_chip), 16 * m16.kv_per_chip)

  def test_2d_ws_matches_1d_at_y1_and_beats_1d_on_64_chips(self):
    model, hw = self._model_and_hw()
    m1d_8 = lab.layout_1d_ws_decode(model, hw, tp=8, dp=1, batch=1, seq_len=128)
    m2d_8_1 = lab.layout_2d_ws_decode(model, hw, x=8, y=1, dp=1, batch=1, seq_len=128)
    self.assertIsNotNone(m1d_8)
    self.assertIsNotNone(m2d_8_1)
    self.assertAlmostEqual(m1d_8.itl_s, m2d_8_1.itl_s)

    m1d_64 = lab.layout_1d_ws_decode(model, hw, tp=64, dp=1, batch=1, seq_len=128)
    m2d_8_8 = lab.layout_2d_ws_decode(model, hw, x=8, y=8, dp=1, batch=1, seq_len=128)
    self.assertIsNotNone(m1d_64)
    self.assertIsNotNone(m2d_8_8)
    self.assertLess(m2d_8_8.t_comms_s, m1d_64.t_comms_s)

  def test_pareto_frontier_drops_dominated_points(self):
    pts = [
        (2.0, 5.0, 'a'),
        (1.0, 6.0, 'b'),
        (2.0, 7.0, 'dominated_same_itl'),
        (3.0, 6.0, 'dominated_same_cost'),
        (3.0, 2.0, 'c'),
        (4.0, 3.0, 'dominated_both'),
    ]
    self.assertEqual(
        [(1.0, 6.0, 'b'), (2.0, 5.0, 'a'), (3.0, 2.0, 'c')],
        lab.pareto_frontier(pts),
    )

  def test_5d_kv_cache_sharding_on_virtual_cpu_mesh(self):
    self.assertGreaterEqual(jax.device_count(), 8)
    mesh, shardings = lab.serving_shardings(dp=2, tp=4, n_kv=8)
    self.assertEqual((2, 4), mesh.devices.shape)
    cfg = lab.ModelConfig(
        n_layers=2, d_model=64, n_q_heads=8, n_kv_heads=8, d_ff=128
    )
    cache = lab.init_kv_cache(cfg, batch_size=4, max_len=16, dtype=jnp.float32)
    sharded = jax.device_put(cache, shardings['kv_cache'])
    self.assertEqual(
        (2, 2, 16, 2, 8), sharded.k.addressable_shards[0].data.shape
    )
    self.assertEqual(
        (2, 2, 16, 2, 8), sharded.v.addressable_shards[0].data.shape
    )
    self.assertEqual((), sharded.pos.addressable_shards[0].data.shape)
    with self.assertRaises(ValueError):
      lab.serving_shardings(dp=1, tp=4, n_kv=6)


class PartitioningStretchTest(unittest.TestCase):

  def test_recommend_dp_tp_grid(self):
    model = lab.ServingModelSpec(
        n_params=70_000_000_000,
        n_layers=80,
        d_model=8192,
        d_ff=28672,
        n_q=64,
        n_kv=8,
        d_head=128,
        bytes_per_elem=2,
    )
    hw = lab.HardwareSpec(
        peak_flops=989e12,
        hbm_bw=3.35e12,
        hbm_bytes=80_000_000_000,
        ici_bw=450e9,
        hop_latency_s=1e-6,
    )
    rec = lab.recommend_dp_tp_grid(
        model, hw, total_chips=8, batch=16, seq_len=512, max_itl_s=0.1
    )
    self.assertIsNotNone(rec)
    self.assertLessEqual(rec.itl_s, 0.1)
    self.assertIsNone(
        lab.recommend_dp_tp_grid(
            model, hw, total_chips=8, batch=16, seq_len=512, max_itl_s=1e-6
        )
    )


if __name__ == '__main__':
  unittest.main()
