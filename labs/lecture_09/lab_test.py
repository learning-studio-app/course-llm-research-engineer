"""Contracts for Lecture 9 or, with LAB_STARTER=1, learner code.

Core classes (`HardwareSpecTest`, `BlockRooflineTest`, `XlaProfileTest`,
`MfuTest`) cover the required functions. `*StretchTest` classes cover the
after-class stretch functions.
"""

import importlib
import os
import unittest
from unittest import mock

import jax
import jax.numpy as jnp

# Support both an installed package and a standalone copy of this directory.
_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
lab = importlib.import_module(
    f'{__package__}.{_MODULE}' if __package__ else _MODULE
)


class HardwareSpecTest(unittest.TestCase):

  def test_ridge_points_for_h100_and_tpu_v5p(self):
    self.assertAlmostEqual(
        295.2, lab.ridge_point_flops_per_byte(lab.H100_SXM), places=1
    )
    self.assertAlmostEqual(
        166.0, lab.ridge_point_flops_per_byte(lab.TPU_V5P), places=1
    )

  def test_invalid_hardware_spec_rejected(self):
    with self.assertRaises(ValueError):
      lab.ridge_point_flops_per_byte(lab.HardwareSpec(0.0, 1.0))
    with self.assertRaises(ValueError):
      lab.ridge_point_flops_per_byte(lab.HardwareSpec(1.0, float('nan')))

  def test_padded_gemm_efficiency_aligned_and_misaligned(self):
    self.assertEqual(1.0, lab.padded_gemm_efficiency(128, 256, 384))
    self.assertAlmostEqual(
        0.128, lab.padded_gemm_efficiency(129, 129, 129), places=3
    )

  def test_tpu_padded_shape_1d_2d_and_batched(self):
    self.assertEqual((50304,), lab.tpu_padded_shape((50257,)))
    self.assertEqual((8, 50304), lab.tpu_padded_shape((3, 50257)))
    self.assertEqual((5, 7, 16, 256), lab.tpu_padded_shape((5, 7, 9, 129)))

  def test_tpu_padded_shape_rejects_empty(self):
    with self.assertRaises(ValueError):
      lab.tpu_padded_shape(())

  def test_gpu_wave_efficiency(self):
    self.assertEqual(1.0, lab.gpu_wave_efficiency(132, 132))
    self.assertAlmostEqual(0.515, lab.gpu_wave_efficiency(136, 132), places=3)
    self.assertEqual(0.5, lab.gpu_wave_efficiency(132, 132, blocks_per_sm=2))


class BlockRooflineTest(unittest.TestCase):

  def test_critical_batch_tokens_bf16_and_fp8(self):
    self.assertAlmostEqual(
        295.2, lab.critical_batch_tokens(lab.H100_SXM), places=1
    )
    self.assertAlmostEqual(
        147.6,
        lab.critical_batch_tokens(lab.H100_SXM, bytes_per_elem=1),
        places=1,
    )

  def test_attention_score_intensity(self):
    self.assertAlmostEqual(
        120.47, lab.attention_score_intensity(4096, 128), places=2
    )
    self.assertAlmostEqual(
        128.0, lab.attention_score_intensity(10**6, 128), places=0
    )

  def test_elementwise_intensity(self):
    self.assertAlmostEqual(1.0, lab.elementwise_intensity(1, 1, 4.0))
    self.assertAlmostEqual(1.25, lab.elementwise_intensity(1, 1, 5.0))
    with self.assertRaises(ValueError):
      lab.elementwise_intensity(0, 0, 1.0)

  def test_block_roofline_report_nine_rows_and_regimes(self):
    cfg = lab.ModelConfig(d_model=4096, n_q_heads=32, n_kv_heads=8, d_ff=14336)
    rows = lab.block_roofline_report(cfg, 1, 4096, lab.H100_SXM)
    expected_names = [
        'qkv_proj',
        'attn_scores',
        'attn_softmax',
        'attn_value',
        'out_proj',
        'mlp_gate_up',
        'mlp_act',
        'mlp_down',
        'rmsnorm_pair',
    ]
    self.assertEqual(expected_names, [r['name'] for r in rows])
    for row in rows:
      self.assertEqual(row['t_bound_s'], max(row['t_math_s'], row['t_mem_s']))
      self.assertAlmostEqual(
          row['intensity'], row['flops'] / row['bytes'], places=6
      )
    by_name = {r['name']: r for r in rows}
    self.assertEqual('MEMORY_BOUND', by_name['attn_scores']['regime'])
    self.assertEqual('MEMORY_BOUND', by_name['attn_softmax']['regime'])
    self.assertEqual('COMPUTE_BOUND', by_name['mlp_gate_up']['regime'])


class BlockRooflineStretchTest(unittest.TestCase):
  """After-class stretch: `gqa_kv_proj_intensity`."""

  def test_gqa_kv_projection_lower_intensity_than_full_q(self):
    cfg = lab.ModelConfig(d_model=4096, n_q_heads=32, n_kv_heads=8, d_ff=14336)
    kv_i = lab.gqa_kv_proj_intensity(cfg, batch_size=1, seq_len=4096)
    # 2 * 4096 * 4096 * 1024 / (2 * (4096^2 + 4096*1024 + 4096*1024)) = 682.67
    self.assertAlmostEqual(4096 * 1024 / 6144, kv_i, places=4)


class XlaProfileTest(unittest.TestCase):

  def test_count_hlo_fusions_ignores_comments(self):
    hlo = """
    // This comment mentions fusion( and = fusion(
    %a = f32[8] fusion(%p0), kind=kLoop, calls=%fused
      // indented comment = fusion(
    %b = f32[8] add(%a, %p0)
    %c = f32[8] fusion(%b), kind=kInput, calls=%fused.1
    """
    self.assertEqual(2, lab.count_hlo_fusions(hlo))

  def test_compile_stats_returns_all_six_keys(self):
    x = jnp.ones((8, 16), dtype=jnp.float32)
    stats = lab.compile_stats(lambda a, b: jax.nn.silu(a) * b, x, x)
    expected_keys = {
        'flops',
        'bytes_accessed',
        'temp_bytes',
        'arg_bytes',
        'output_bytes',
        'hlo_fusion_count',
    }
    self.assertEqual(expected_keys, set(stats.keys()))
    for value in stats.values():
      self.assertGreaterEqual(value, 0)
    x_bytes = x.size * x.dtype.itemsize
    self.assertGreaterEqual(stats['arg_bytes'], 2 * x_bytes)
    self.assertGreaterEqual(stats['output_bytes'], x_bytes)

    big = jnp.ones((64, 64), dtype=jnp.float32)
    big_stats = lab.compile_stats(
        lambda a, b: jax.nn.silu(a @ b) + (b @ a), big, big
    )
    big_bytes = big.size * big.dtype.itemsize
    self.assertGreaterEqual(big_stats['arg_bytes'], 2 * big_bytes)
    self.assertGreaterEqual(big_stats['output_bytes'], big_bytes)
    self.assertGreater(big_stats['temp_bytes'], 0)
    self.assertGreater(big_stats['arg_bytes'], stats['arg_bytes'])
    self.assertGreater(big_stats['output_bytes'], stats['output_bytes'])

  def test_benchmark_median_counts_calls_and_picks_median(self):
    calls = 0
    x = jnp.array([1.0, 2.0])

    def fn(v):
      nonlocal calls
      calls += 1
      return v + 1.0

    # Durations for 5 timed iterations: [5, 1, 9, 3, 7] -> median is 5.
    durations = [5.0, 1.0, 9.0, 3.0, 7.0]
    ticks = []
    t = 100.0
    for d in durations:
      ticks.append(t)
      t += d
      ticks.append(t)

    warmup, iters = 2, 5
    with (
        mock.patch('time.perf_counter', side_effect=ticks),
        mock.patch.object(
            jax, 'block_until_ready', wraps=jax.block_until_ready
        ) as mock_block,
    ):
      median = lab.benchmark_median_s(fn, x, warmup=warmup, iters=iters)

    self.assertEqual(warmup + iters, calls)
    self.assertGreaterEqual(mock_block.call_count, warmup + iters)
    self.assertAlmostEqual(5.0, median)

  def test_benchmark_rejects_invalid_counts(self):
    with self.assertRaises(ValueError):
      lab.benchmark_median_s(lambda x: x, jnp.ones(2), warmup=-1, iters=1)
    with self.assertRaises(ValueError):
      lab.benchmark_median_s(lambda x: x, jnp.ones(2), warmup=0, iters=0)

  def test_compare_eager_vs_fused_contract(self):
    x = jnp.ones((16, 32), dtype=jnp.float32)
    warmup, iters = 1, 3
    with mock.patch.object(
        jax, 'block_until_ready', wraps=jax.block_until_ready
    ) as mock_block:
      res = lab.compare_eager_vs_fused(
          lambda a, b: jax.nn.silu(a) * b, x, x, warmup=warmup, iters=iters
      )
    self.assertGreaterEqual(mock_block.call_count, 2 * (warmup + iters))
    self.assertGreater(res['eager_s'], 0.0)
    self.assertGreater(res['jit_s'], 0.0)
    self.assertAlmostEqual(res['eager_s'] / res['jit_s'], res['speedup'])


class XlaProfileStretchTest(unittest.TestCase):
  """After-class stretch: `check_no_recompile`."""

  def test_check_no_recompile_traces_once(self):
    x = jnp.ones((4, 4), dtype=jnp.float32)
    self.assertEqual(1, lab.check_no_recompile(lambda a: a * 2.0, x, calls=3))


class MfuTest(unittest.TestCase):

  def test_model_step_flops_and_mfu_without_attn(self):
    flops = lab.model_step_flops(1e9, 100, 500, include_attn=False)
    self.assertAlmostEqual(3e14, flops, places=0)
    self.assertAlmostEqual(
        0.4357, lab.compute_mfu(flops, 1.5, lab.TPU_V5P), places=4
    )

  def test_model_step_flops_with_causal_and_full_attn(self):
    causal = lab.model_step_flops(
        1e9, 1, 1000, n_layers=10, d_model=1000, causal=True
    )
    full = lab.model_step_flops(
        1e9, 1, 1000, n_layers=10, d_model=1000, causal=False
    )
    self.assertAlmostEqual(6e12 + 6e10, causal, places=0)
    self.assertAlmostEqual(6e12 + 12e10, full, places=0)

  def test_compute_hfu_with_full_remat_extra(self):
    m = 3e14
    mfu = lab.compute_mfu(m, 1.5, lab.TPU_V5P)
    hfu = lab.compute_hfu(m, 1.5, lab.TPU_V5P, remat_extra_flops=m / 3.0)
    self.assertAlmostEqual((4.0 / 3.0) * mfu, hfu, places=9)
    self.assertGreaterEqual(hfu, mfu)

  def test_decompose_step_gap_sums_to_one(self):
    gap = lab.decompose_step_gap(1.0, 0.4, 0.3, 0.1, 0.1)
    self.assertAlmostEqual(0.1, gap['t_residual_s'], places=9)
    frac_sum = sum(v for k, v in gap.items() if k.startswith('frac_'))
    self.assertAlmostEqual(1.0, frac_sum, places=9)

  def test_decompose_step_gap_clamps_negative_residual(self):
    gap = lab.decompose_step_gap(0.5, 0.4, 0.3)
    self.assertEqual(0.0, gap['t_residual_s'])
    frac_sum = sum(v for k, v in gap.items() if k.startswith('frac_'))
    self.assertAlmostEqual(1.0, frac_sum, places=9)


class MfuStretchTest(unittest.TestCase):
  """After-class stretch: `format_roofline_markdown`."""

  def test_format_roofline_markdown_contains_ops_and_buckets(self):
    cfg = lab.ModelConfig(d_model=256, n_q_heads=4, n_kv_heads=2, d_ff=512)
    rows = lab.block_roofline_report(cfg, 1, 128, lab.TPU_V5P)
    gap = lab.decompose_step_gap(1.0, 0.4, 0.3, 0.1, 0.1)
    md = lab.format_roofline_markdown(rows, gap)
    self.assertIn('qkv_proj', md)
    self.assertIn('rmsnorm_pair', md)
    self.assertIn('ideal_compute', md)
    self.assertIn('residual', md)
    self.assertIn('|---|', md)


if __name__ == '__main__':
  unittest.main()
