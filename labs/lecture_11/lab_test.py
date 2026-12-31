"""Contracts for Lecture 11 or, with LAB_STARTER=1, learner code.

Core classes (`PallasBasicsTest`, `PallasMatmulTest`, `PallasFlashForwardTest`,
`PallasAutodiffTest`) cover the required functions with `interpret=True` on CPU.
`*StretchTest` classes cover the after-class stretch functions.
"""

import importlib
import os
import unittest

import jax
import jax.numpy as jnp
import numpy as np

# Support both an installed package and a standalone copy of this directory.
_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
lab = importlib.import_module(
    f'{__package__}.{_MODULE}' if __package__ else _MODULE
)


def _ref_attention(q, k, v, causal=True, scale=None):
  scale_val = q.shape[-1] ** -0.5 if scale is None else scale
  scores = (
      jnp.einsum('bhqd,bhkd->bhqk', q, k, preferred_element_type=jnp.float32)
      * scale_val
  )
  if causal:
    mask = jnp.tril(jnp.ones((q.shape[-2], q.shape[-2]), dtype=jnp.bool_))
    scores = jnp.where(mask[None, None], scores, -jnp.inf)
  lse = jax.scipy.special.logsumexp(scores, axis=-1)
  out = jnp.einsum(
      'bhqk,bhkd->bhqd',
      jax.nn.softmax(scores, axis=-1),
      v,
      preferred_element_type=jnp.float32,
  )
  return out.astype(q.dtype), lse


def _random_qkv(seed: int, shape: tuple[int, ...], dtype=jnp.float32):
  k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
  return (
      jax.random.normal(k1, shape, dtype=dtype),
      jax.random.normal(k2, shape, dtype=dtype),
      jax.random.normal(k3, shape, dtype=dtype),
  )


class PallasBasicsTest(unittest.TestCase):

  def test_add_vectors_pallas_exact_and_pure(self):
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    x = jax.random.normal(k1, (512,), dtype=jnp.float32)
    y = jax.random.normal(k2, (512,), dtype=jnp.float32)
    x_copy = x.copy()
    out = lab.add_vectors_pallas(x, y, block_size=128, interpret=True)
    np.testing.assert_array_equal(out, x + y)
    np.testing.assert_array_equal(x, x_copy)

  def test_fused_swiglu_pallas_fp32_and_bf16(self):
    k1, k2 = jax.random.split(jax.random.PRNGKey(1))
    gate = jax.random.normal(k1, (16, 256), dtype=jnp.float32)
    up = jax.random.normal(k2, (16, 256), dtype=jnp.float32)
    out = lab.fused_swiglu_pallas(gate, up, interpret=True)
    np.testing.assert_allclose(out, jax.nn.silu(gate) * up, atol=1e-5, rtol=1e-5)

    g_bf = (gate * 0.25).astype(jnp.bfloat16)
    u_bf = (up * 0.25).astype(jnp.bfloat16)
    out_bf = lab.fused_swiglu_pallas(g_bf, u_bf, interpret=True)
    self.assertEqual(jnp.bfloat16, out_bf.dtype)
    ref_bf = (
        jax.nn.silu(g_bf.astype(jnp.float32)) * u_bf.astype(jnp.float32)
    ).astype(jnp.bfloat16)
    np.testing.assert_allclose(
        out_bf.astype(jnp.float32), ref_bf.astype(jnp.float32), atol=1e-2
    )

  def test_rmsnorm_pallas_matches_reference(self):
    k1, k2 = jax.random.split(jax.random.PRNGKey(2))
    x = jax.random.normal(k1, (16, 256), dtype=jnp.float32)
    w = jax.random.normal(k2, (256,), dtype=jnp.float32)
    out = lab.rmsnorm_pallas(x, w, block_m=8, eps=1e-6, interpret=True)
    ref = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6) * w
    np.testing.assert_allclose(out, ref, atol=1e-5, rtol=1e-5)

  def test_non_divisible_length_rejected(self):
    with self.assertRaises(ValueError):
      lab.add_vectors_pallas(jnp.ones(100), jnp.ones(100), block_size=64)


class PallasMatmulTest(unittest.TestCase):

  def test_matmul_pallas_non_square_fp32_and_bf16(self):
    k1, k2 = jax.random.split(jax.random.PRNGKey(10))
    x = jax.random.normal(k1, (48, 64), dtype=jnp.float32)
    y = jax.random.normal(k2, (64, 32), dtype=jnp.float32)
    out = lab.matmul_pallas(x, y, bm=16, bn=16, bk=16, interpret=True)
    np.testing.assert_allclose(out, x @ y, atol=1e-4, rtol=1e-4)

    x_bf = (x * 0.1).astype(jnp.bfloat16)
    y_bf = (y * 0.1).astype(jnp.bfloat16)
    out_bf = lab.matmul_pallas(x_bf, y_bf, bm=16, bn=16, bk=16, interpret=True)
    self.assertEqual(jnp.bfloat16, out_bf.dtype)
    ref_bf = jnp.dot(x_bf, y_bf, preferred_element_type=jnp.float32).astype(
        jnp.bfloat16
    )
    np.testing.assert_allclose(
        out_bf.astype(jnp.float32), ref_bf.astype(jnp.float32), atol=1e-2
    )

  def test_matmul_scratchpad_bytes_canonical_tiles(self):
    self.assertEqual(524_288, lab.matmul_scratchpad_bytes(256, 256, 128))
    self.assertEqual(131_072, lab.matmul_scratchpad_bytes(128, 128, 64))
    self.assertEqual(
        393_216,
        lab.matmul_scratchpad_bytes(256, 256, 128, double_buffer_inputs=False),
    )

  def test_tile_pipeline_compute_bound(self):
    # Intensity = bm * bn / (bm + bn) for bf16 (input_bytes=2).
    # 512 x 512 -> 256: above TPU v5p (166), below H100 (295).
    self.assertTrue(
        lab.tile_pipeline_compute_bound(512, 512, 128, lab.TPU_V5P)
    )
    self.assertFalse(
        lab.tile_pipeline_compute_bound(512, 512, 128, lab.H100_SXM)
    )
    # 1024 x 1024 -> 512: above H100 (295).
    self.assertTrue(
        lab.tile_pipeline_compute_bound(1024, 1024, 128, lab.H100_SXM)
    )


class PallasMatmulStretchTest(unittest.TestCase):
  """After-class stretch: `choose_best_matmul_tile`."""

  def test_picks_largest_fitting_tile_or_none(self):
    candidates = [(64, 64, 64), (128, 128, 64), (256, 256, 128)]
    self.assertEqual(
        (128, 128, 64), lab.choose_best_matmul_tile(228_000, candidates)
    )
    self.assertEqual(
        (256, 256, 128), lab.choose_best_matmul_tile(1_000_000, candidates)
    )
    self.assertIsNone(lab.choose_best_matmul_tile(1_024, candidates))


class PallasFlashForwardTest(unittest.TestCase):

  def test_single_head_causal_and_non_causal(self):
    q, k, v = _random_qkv(20, (1, 1, 64, 16))
    for causal in (True, False):
      ref_out, ref_lse = _ref_attention(q, k, v, causal=causal)
      out, lse = lab.flash_pallas_fwd_head(
          q[0, 0], k[0, 0], v[0, 0], 16, 16, causal=causal, interpret=True
      )
      self.assertEqual((64, 16), out.shape)
      self.assertEqual((64,), lse.shape)
      np.testing.assert_allclose(out, ref_out[0, 0], atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(lse, ref_lse[0, 0], atol=1e-5, rtol=1e-5)

  def test_batched_non_square_tiles_and_custom_scale(self):
    q, k, v = _random_qkv(21, (2, 2, 64, 16))
    scale = 1.0 / 16.0
    ref_out, ref_lse = _ref_attention(q, k, v, causal=True, scale=scale)
    out, lse = lab.flash_pallas_fwd(
        q, k, v, block_q=16, block_k=32, causal=True, scale=scale, interpret=True
    )
    self.assertEqual((2, 2, 64), lse.shape)
    np.testing.assert_allclose(out, ref_out, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(lse, ref_lse, atol=1e-5, rtol=1e-5)


class PallasFlashForwardStretchTest(unittest.TestCase):
  """After-class stretch: `flash_pallas_fwd_gqa`."""

  def test_gqa_matches_repeated_kv_reference(self):
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(22), 3)
    q = jax.random.normal(k1, (1, 4, 32, 8))
    k = jax.random.normal(k2, (1, 2, 32, 8))
    v = jax.random.normal(k3, (1, 2, 32, 8))
    out, lse = lab.flash_pallas_fwd_gqa(
        q, k, v, block_q=16, block_k=16, causal=True, interpret=True
    )
    ref_out, ref_lse = _ref_attention(
        q, jnp.repeat(k, 2, axis=1), jnp.repeat(v, 2, axis=1), causal=True
    )
    np.testing.assert_allclose(out, ref_out, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(lse, ref_lse, atol=1e-5, rtol=1e-5)


class PallasAutodiffTest(unittest.TestCase):

  def test_jit_grad_matches_reference(self):
    q, k, v = _random_qkv(30, (2, 2, 64, 16))
    for causal in (True, False):
      ref_val, ref_grads = jax.value_and_grad(
          lambda a, b, c: jnp.sum(_ref_attention(a, b, c, causal=causal)[0] ** 2),
          argnums=(0, 1, 2),
      )(q, k, v)
      pl_val, pl_grads = jax.jit(
          jax.value_and_grad(
              lambda a, b, c: jnp.sum(
                  lab.flash_pallas_attention(
                      a, b, c, 32, 32, causal, None, True
                  )
                  ** 2
              ),
              argnums=(0, 1, 2),
          )
      )(q, k, v)
      np.testing.assert_allclose(pl_val, ref_val, atol=1e-4, rtol=1e-4)
      for g_p, g_r in zip(pl_grads, ref_grads):
        np.testing.assert_allclose(g_p, g_r, atol=1e-4, rtol=1e-4)

  def test_vmap_over_extra_batch_axis(self):
    q, k, v = _random_qkv(31, (2, 1, 2, 32, 8))
    out = jax.vmap(
        lambda a, b, c: lab.flash_pallas_attention(
            a, b, c, block_q=16, block_k=16, causal=True, interpret=True
        )
    )(q, k, v)
    ref = jax.vmap(lambda a, b, c: _ref_attention(a, b, c, causal=True)[0])(
        q, k, v
    )
    np.testing.assert_allclose(out, ref, atol=1e-5, rtol=1e-5)

  def test_flash_kernel_tflops(self):
    full = lab.flash_kernel_tflops(1, 32, 4096, 128, elapsed_s=1.0, causal=False)
    causal = lab.flash_kernel_tflops(1, 32, 4096, 128, elapsed_s=1.0, causal=True)
    self.assertAlmostEqual(0.2749, full, places=4)
    self.assertAlmostEqual(0.5 * full, causal, places=6)

  def test_check_tpu_tile_alignment(self):
    self.assertTrue(lab.check_tpu_tile_alignment((8, 128)))
    self.assertTrue(lab.check_tpu_tile_alignment((None, 16, None, 256)))
    self.assertFalse(lab.check_tpu_tile_alignment((16, 100)))
    self.assertFalse(lab.check_tpu_tile_alignment((128,)))
    self.assertFalse(lab.check_tpu_tile_alignment((None, 128)))


class PallasAutodiffStretchTest(unittest.TestCase):
  """After-class stretch: `benchmark_flash_vs_pallas`."""

  def test_benchmark_returns_positive_timings(self):
    q, k, v = _random_qkv(32, (1, 1, 32, 8))
    res = lab.benchmark_flash_vs_pallas(
        q, k, v, block_q=16, block_k=16, interpret=True, warmup=1, iters=2
    )
    self.assertGreater(res['reference_s'], 0.0)
    self.assertGreater(res['pallas_s'], 0.0)
    self.assertAlmostEqual(res['reference_s'] / res['pallas_s'], res['speedup'])


if __name__ == '__main__':
  unittest.main()
