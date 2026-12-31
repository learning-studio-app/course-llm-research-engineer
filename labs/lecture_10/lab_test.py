"""Contracts for Lecture 10 or, with LAB_STARTER=1, learner code.

Core classes (`OnlineSoftmaxTest`, `FlashForwardTest`, `FlashBackwardTest`,
`FlashIoTest`) cover the required functions. `*StretchTest` classes cover the
after-class stretch functions.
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


def _random_qkv(seed: int, shape: tuple[int, ...], dtype=jnp.float32):
  k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
  return (
      jax.random.normal(k1, shape, dtype=dtype),
      jax.random.normal(k2, shape, dtype=dtype),
      jax.random.normal(k3, shape, dtype=dtype),
  )


class OnlineSoftmaxTest(unittest.TestCase):

  def test_matches_full_softmax_and_logsumexp(self):
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    x = jax.random.normal(k1, (4, 64), dtype=jnp.float32)
    v = jax.random.normal(k2, (64, 8), dtype=jnp.float32)
    out, lse = lab.online_weighted_sum(x, v, 16)
    np.testing.assert_allclose(
        out, jax.nn.softmax(x, axis=-1) @ v, atol=1e-5, rtol=1e-5
    )
    ref_lse = jax.scipy.special.logsumexp(x, axis=-1)
    np.testing.assert_allclose(lse, ref_lse, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        lab.online_logsumexp(x, 16), ref_lse, atol=1e-5, rtol=1e-5
    )

  def test_shift_invariance_under_large_logits(self):
    k1, k2 = jax.random.split(jax.random.PRNGKey(1))
    x = jax.random.normal(k1, (4, 64), dtype=jnp.float32)
    v = jax.random.normal(k2, (64, 8), dtype=jnp.float32)
    out0, lse0 = lab.online_weighted_sum(x, v, 16)
    out1, lse1 = lab.online_weighted_sum(x + 1000.0, v, 16)
    np.testing.assert_allclose(out1, out0, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(lse1, lse0 + 1000.0, atol=1e-3, rtol=1e-5)

  def test_leading_all_masked_blocks_produce_no_nan(self):
    k1, k2 = jax.random.split(jax.random.PRNGKey(2))
    x = jax.random.normal(k1, (4, 64), dtype=jnp.float32).at[:, :32].set(
        -jnp.inf
    )
    v = jax.random.normal(k2, (64, 8), dtype=jnp.float32)
    out, lse = lab.online_weighted_sum(x, v, 16)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(lse))))
    np.testing.assert_allclose(
        out, jax.nn.softmax(x, axis=-1) @ v, atol=1e-5, rtol=1e-5
    )

  def test_worked_four_element_example(self):
    x = jnp.array([[2.0, 1.0, 4.0, 0.0]], dtype=jnp.float32)
    v = jnp.array([[10.0], [20.0], [30.0], [40.0]], dtype=jnp.float32)
    out, lse = lab.online_weighted_sum(x, v, 2)
    self.assertAlmostEqual(27.489, float(out[0, 0]), places=3)
    self.assertAlmostEqual(4.1852, float(lse[0]), places=4)

  def test_non_divisible_block_size_rejected(self):
    with self.assertRaises(ValueError):
      lab.online_weighted_sum(jnp.ones((2, 10)), jnp.ones((10, 4)), 4)


class OnlineSoftmaxStretchTest(unittest.TestCase):
  """After-class stretch: `merge_online_states`."""

  def test_merge_two_halves_and_empty_masked_state(self):
    k1, k2 = jax.random.split(jax.random.PRNGKey(3))
    x = jax.random.normal(k1, (3, 16), dtype=jnp.float32)
    v = jax.random.normal(k2, (16, 4), dtype=jnp.float32)
    init = (jnp.full((3,), -jnp.inf), jnp.zeros((3,)), jnp.zeros((3, 4)))
    sa = lab.online_softmax_update(*init, x[:, :8], v[:8])
    sb = lab.online_softmax_update(*init, x[:, 8:], v[8:])
    m, l, acc = lab.merge_online_states(sa, sb)
    np.testing.assert_allclose(
        acc / l[:, None], jax.nn.softmax(x, axis=-1) @ v, atol=1e-5
    )
    np.testing.assert_allclose(
        m + jnp.log(l), jax.scipy.special.logsumexp(x, axis=-1), atol=1e-5
    )
    # Merging with an all-masked state leaves values unchanged without NaN.
    m2, l2, acc2 = lab.merge_online_states(init, sa)
    np.testing.assert_allclose(m2, sa[0])
    np.testing.assert_allclose(l2, sa[1])
    np.testing.assert_allclose(acc2, sa[2])


class FlashForwardTest(unittest.TestCase):

  def test_matches_reference_causal_and_non_causal(self):
    q, k, v = _random_qkv(10, (2, 4, 64, 16))
    for causal in (True, False):
      ref = lab.reference_attention(q, k, v, causal=causal)
      out, lse = lab.flash_fwd(q, k, v, block_q=32, block_k=32, causal=causal)
      self.assertEqual((2, 4, 64), lse.shape)
      self.assertEqual(q.dtype, out.dtype)
      np.testing.assert_allclose(out, ref, atol=1e-5, rtol=1e-5)

      scores = jnp.einsum('bhqd,bhkd->bhqk', q, k) * (16 ** -0.5)
      if causal:
        mask = jnp.tril(jnp.ones((64, 64), dtype=jnp.bool_))
        scores = jnp.where(mask[None, None], scores, -jnp.inf)
      np.testing.assert_allclose(
          lse, jax.scipy.special.logsumexp(scores, axis=-1), atol=1e-5
      )

  def test_non_square_tiles_and_custom_scale(self):
    q, k, v = _random_qkv(11, (2, 4, 64, 16))
    scale = 1.0 / 16.0
    ref = lab.reference_attention(q, k, v, causal=True, scale=scale)
    out, _ = lab.flash_fwd(
        q, k, v, block_q=16, block_k=32, causal=True, scale=scale
    )
    np.testing.assert_allclose(out, ref, atol=1e-5, rtol=1e-5)

  def test_jit_compiles_and_matches_jax_sdpa(self):
    q, k, v = _random_qkv(12, (2, 2, 64, 16))
    out, _ = jax.jit(lab.flash_fwd)(q, k, v)
    swap = lambda t: jnp.transpose(t, (0, 2, 1, 3))
    sdpa = swap(
        jax.nn.dot_product_attention(
            swap(q), swap(k), swap(v), is_causal=True, implementation='xla'
        )
    )
    np.testing.assert_allclose(out, sdpa, atol=1e-5, rtol=1e-5)


class FlashForwardStretchTest(unittest.TestCase):
  """After-class stretch: `flash_fwd_gqa`."""

  def test_gqa_matches_repeated_kv_reference(self):
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(13), 3)
    q = jax.random.normal(k1, (2, 8, 32, 8))
    k = jax.random.normal(k2, (2, 2, 32, 8))
    v = jax.random.normal(k3, (2, 2, 32, 8))
    out, lse = lab.flash_fwd_gqa(q, k, v, block_q=16, block_k=16, causal=True)
    ref = lab.reference_attention(
        q, jnp.repeat(k, 4, axis=1), jnp.repeat(v, 4, axis=1), causal=True
    )
    self.assertEqual((2, 8, 32), lse.shape)
    np.testing.assert_allclose(out, ref, atol=1e-5, rtol=1e-5)


class FlashBackwardTest(unittest.TestCase):

  def test_gradients_match_reference_causal_and_non_causal(self):
    q, k, v = _random_qkv(20, (2, 2, 64, 16))
    for causal in (True, False):
      ref_grad = jax.grad(
          lambda a, b, c: jnp.sum(
              lab.reference_attention(a, b, c, causal=causal) ** 2
          ),
          argnums=(0, 1, 2),
      )(q, k, v)
      flash_grad = jax.jit(
          jax.grad(
              lambda a, b, c: jnp.sum(
                  lab.flash_attention(a, b, c, 32, 32, causal, None) ** 2
              ),
              argnums=(0, 1, 2),
          )
      )(q, k, v)
      for g_f, g_r in zip(flash_grad, ref_grad):
        np.testing.assert_allclose(g_f, g_r, atol=1e-4, rtol=1e-4)

  def test_gradients_with_non_square_tiles_and_custom_scale(self):
    q, k, v = _random_qkv(21, (1, 2, 64, 16))
    scale = 0.25
    ref_grad = jax.grad(
        lambda a, b, c: jnp.sum(
            lab.reference_attention(a, b, c, causal=True, scale=scale) ** 2
        ),
        argnums=(0, 1, 2),
    )(q, k, v)
    flash_grad = jax.grad(
        lambda a, b, c: jnp.sum(
            lab.flash_attention(
                a, b, c, block_q=16, block_k=32, causal=True, scale=scale
            )
            ** 2
        ),
        argnums=(0, 1, 2),
    )(q, k, v)
    for g_f, g_r in zip(flash_grad, ref_grad):
      np.testing.assert_allclose(g_f, g_r, atol=1e-4, rtol=1e-4)

  def test_saved_residuals_exclude_quadratic_score_matrix(self):
    q, k, v = _random_qkv(22, (1, 2, 64, 16))
    self.assertTrue(hasattr(lab.flash_attention, 'fwd'))
    _, res = lab.flash_attention.fwd(q, k, v, 16, 16, True, None)
    self.assertEqual(5, len(res))
    for leaf in jax.tree_util.tree_leaves(res):
      self.assertLessEqual(leaf.shape.count(64), 1)


class FlashBackwardStretchTest(unittest.TestCase):
  """After-class stretch: `flash_attention_with_bias`."""

  def test_bias_forward_and_gradients_match_reference(self):
    q, k, v = _random_qkv(23, (1, 2, 32, 8))
    bias = jax.random.normal(jax.random.PRNGKey(24), (1, 2, 32, 32)) * 0.5

    def ref_loss(a, b, c, bi):
      s = jnp.einsum('bhqd,bhkd->bhqk', a, b) * (8 ** -0.5) + bi
      mask = jnp.tril(jnp.ones((32, 32), dtype=jnp.bool_))
      s = jnp.where(mask[None, None], s, -jnp.inf)
      return jnp.sum(jnp.einsum('bhqk,bhkd->bhqd', jax.nn.softmax(s, -1), c) ** 2)

    def flash_loss(a, b, c, bi):
      return jnp.sum(lab.flash_attention_with_bias(a, b, c, bi, 16, 16, True) ** 2)

    val_r, grads_r = jax.value_and_grad(ref_loss, argnums=(0, 1, 2, 3))(q, k, v, bias)
    val_f, grads_f = jax.value_and_grad(flash_loss, argnums=(0, 1, 2, 3))(q, k, v, bias)
    np.testing.assert_allclose(val_f, val_r, atol=1e-4, rtol=1e-4)
    for g_f, g_r in zip(grads_f, grads_r):
      np.testing.assert_allclose(g_f, g_r, atol=1e-4, rtol=1e-4)


class FlashIoTest(unittest.TestCase):

  def test_flash_block_sizes(self):
    self.assertEqual((98, 98), lab.flash_block_sizes(100_000, 128))
    with self.assertRaises(ValueError):
      lab.flash_block_sizes(0, 128)

  def test_hbm_bytes_standard_vs_flash(self):
    std = lab.standard_attn_hbm_bytes(16384, 128)
    f128 = lab.flash_attn_hbm_bytes(16384, 128, 128, 128)
    f98 = lab.flash_attn_hbm_bytes(16384, 128, 98, 98)
    self.assertEqual(2_164_260_864, std)
    self.assertEqual(1_082_195_968, f128)
    self.assertEqual(1_417_740_288, f98)
    intensity_98 = (4 * 16384 * 16384 * 128) / f98
    self.assertAlmostEqual(97.0, intensity_98, delta=0.5)

  def test_causal_tile_counts_square_and_rectangular(self):
    self.assertEqual((6, 4, 6), lab.causal_tile_counts(256, 64, 64))
    fv, dm, sk = lab.causal_tile_counts(128, 32, 64)
    self.assertEqual(8, fv + dm + sk)
    self.assertEqual((2, 4, 2), (fv, dm, sk))


class FlashIoStretchTest(unittest.TestCase):
  """After-class stretch: `flash_training_flop_ratio`."""

  def test_recompute_ratio_is_fourteen_twelfths(self):
    self.assertAlmostEqual(14.0 / 12.0, lab.flash_training_flop_ratio())
    self.assertEqual(1.0, lab.flash_training_flop_ratio(include_recompute=False))


if __name__ == '__main__':
  unittest.main()
