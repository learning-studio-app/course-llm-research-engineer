"""Contracts for the reference lab or, with LAB_STARTER=1, learner code.

The four core classes (`RmsNormTest`, `RopeTest`, `SwiGluTest`, `GqaBlockTest`)
cover the main functions. The `*StretchTest` classes cover the after-class
functions.
"""

import importlib
import math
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


def _init_block_slice(key: jax.Array, cfg) -> dict[str, jax.Array]:
  ks = jax.random.split(key, 7)
  d = cfg.d_model
  h = cfg.head_dim
  q_dim = cfg.n_q_heads * h
  kv_dim = cfg.n_kv_heads * h
  params = {
      'norm1_g': jnp.ones((d,), jnp.float32),
      'norm2_g': jnp.ones((d,), jnp.float32),
      'wq': jax.random.normal(ks[0], (d, q_dim)) * 0.05,
      'wk': jax.random.normal(ks[1], (d, kv_dim)) * 0.05,
      'wv': jax.random.normal(ks[2], (d, kv_dim)) * 0.05,
      'wo': jax.random.normal(ks[3], (q_dim, d)) * 0.05,
      'w_gate': jax.random.normal(ks[4], (d, cfg.d_ff)) * 0.05,
      'w_up': jax.random.normal(ks[5], (d, cfg.d_ff)) * 0.05,
      'w_down': jax.random.normal(ks[6], (cfg.d_ff, d)) * 0.05,
  }
  if cfg.qk_norm:
    params['q_norm_g'] = jnp.ones((h,), jnp.float32)
    params['k_norm_g'] = jnp.ones((h,), jnp.float32)
  return params


class RmsNormTest(unittest.TestCase):

  def test_rms_norm_exact_values_and_scale_invariance(self):
    x = jnp.array([3.0, 4.0], dtype=jnp.float32)
    out = lab.rms_norm(x, jnp.ones(2, jnp.float32), eps=0.0)
    np.testing.assert_allclose(out, x / math.sqrt(12.5), atol=1e-5)

    xr = jax.random.normal(jax.random.key(0), (3, 16), jnp.float32)
    g = jax.random.normal(jax.random.key(1), (16,), jnp.float32) + 1.0
    np.testing.assert_allclose(
        lab.rms_norm(7.5 * xr, g, eps=1e-12),
        lab.rms_norm(xr, g, eps=1e-12),
        atol=1e-5,
    )

  def test_rms_norm_zero_input_grad_and_bf16_dtype(self):
    z = jnp.zeros((2, 4), dtype=jnp.float32)
    g = jnp.ones((4,), dtype=jnp.float32)
    np.testing.assert_allclose(lab.rms_norm(z, g, eps=1e-6), z, atol=1e-7)
    grads = jax.grad(lambda t: jnp.sum(lab.rms_norm(t, g, eps=1e-6)))(z)
    self.assertTrue(bool(jnp.all(jnp.isfinite(grads))))
    np.testing.assert_allclose(grads, jnp.full((2, 4), 1000.0), rtol=1e-4)

    x_bf = jnp.ones((2, 4), dtype=jnp.bfloat16) * 2.0
    g_bf = jnp.ones((4,), dtype=jnp.bfloat16)
    self.assertEqual(jnp.bfloat16, lab.rms_norm(x_bf, g_bf).dtype)

  def test_apply_qk_norm_and_pre_norm_residual(self):
    q = jax.random.normal(jax.random.key(2), (2, 8, 5, 16)) * 5.0
    k = jax.random.normal(jax.random.key(3), (2, 2, 5, 16)) * 0.2
    qn, kn = lab.apply_qk_norm(q, k, jnp.ones(16), jnp.ones(16))
    self.assertEqual(q.shape, qn.shape)
    self.assertEqual(k.shape, kn.shape)
    np.testing.assert_allclose(
        jnp.sqrt(jnp.mean(qn * qn, axis=-1)), jnp.ones((2, 8, 5)), atol=1e-3
    )
    np.testing.assert_allclose(
        jnp.sqrt(jnp.mean(kn * kn, axis=-1)), jnp.ones((2, 2, 5)), atol=1e-3
    )

    x = jnp.array([[3.0, 4.0]], dtype=jnp.float32)
    res = lab.pre_norm_residual(
        x, jnp.ones(2), lambda h: 2.0 * h, eps=0.0
    )
    np.testing.assert_allclose(
        res, x + 2.0 * (x / math.sqrt(12.5)), atol=1e-5
    )


class RmsNormStretchTest(unittest.TestCase):
  """After-class stretch: `sandwich_norm_residual`."""

  def test_sandwich_norm_bounds_sublayer_not_skip(self):
    x = jnp.array([[10.0, 20.0]], dtype=jnp.float32)
    ones = jnp.ones(2, jnp.float32)
    zero_sub = lab.sandwich_norm_residual(x, ones, ones, jnp.zeros_like)
    np.testing.assert_allclose(zero_sub, x, atol=1e-6)

    huge_sub = lab.sandwich_norm_residual(x, ones, ones, lambda h: 1e4 * h)
    delta = huge_sub - x
    np.testing.assert_allclose(
        jnp.sqrt(jnp.mean(delta * delta, axis=-1)), jnp.ones(1), atol=1e-3
    )


class RopeTest(unittest.TestCase):

  def test_rope_cos_sin_values_and_validation(self):
    cos, sin = lab.rope_cos_sin(jnp.arange(4), 8, base=10000.0)
    self.assertEqual(jnp.float32, cos.dtype)
    self.assertEqual(jnp.float32, sin.dtype)
    self.assertEqual((4, 4), cos.shape)
    self.assertEqual((4, 4), sin.shape)
    np.testing.assert_allclose(cos[0], jnp.ones(4), atol=1e-6)
    np.testing.assert_allclose(sin[0], jnp.zeros(4), atol=1e-6)
    angles = jnp.array([1.0, 0.1, 0.01, 0.001], dtype=jnp.float32)
    np.testing.assert_allclose(cos[1], jnp.cos(angles), atol=1e-6)
    np.testing.assert_allclose(sin[1], jnp.sin(angles), atol=1e-6)

    cos_b, sin_b = lab.rope_cos_sin(jnp.arange(6).reshape(2, 3), 8)
    self.assertEqual((2, 3, 4), cos_b.shape)
    self.assertEqual((2, 3, 4), sin_b.shape)

    with self.assertRaises(ValueError):
      lab.rope_cos_sin(jnp.arange(2), 7)

  def test_rope_norm_preservation_and_relative_offset(self):
    q = jax.random.normal(jax.random.key(10), (1, 1, 1, 16), jnp.float32)
    k = jax.random.normal(jax.random.key(11), (1, 1, 1, 16), jnp.float32)
    m, n, shift = 3, 7, 100
    cm, sm = lab.rope_cos_sin(jnp.array([m]), 16)
    cn, sn = lab.rope_cos_sin(jnp.array([n]), 16)
    cms, sms = lab.rope_cos_sin(jnp.array([m + shift]), 16)
    cns, sns = lab.rope_cos_sin(jnp.array([n + shift]), 16)

    qm = lab.apply_rope_half_split(q, cm, sm)
    kn = lab.apply_rope_half_split(k, cn, sn)
    qms = lab.apply_rope_half_split(q, cms, sms)
    kns = lab.apply_rope_half_split(k, cns, sns)

    np.testing.assert_allclose(jnp.linalg.norm(qm), jnp.linalg.norm(q), atol=1e-5)
    self.assertAlmostEqual(
        float(jnp.sum(qm * kn)), float(jnp.sum(qms * kns)), places=4
    )

  def test_rope_interleaved_matches_half_split_under_permutation(self):
    d_h = 16
    x = jax.random.normal(jax.random.key(12), (2, 4, 6, d_h), jnp.float32)
    cos, sin = lab.rope_cos_sin(jnp.arange(6), d_h)
    perm = list(range(0, d_h, 2)) + list(range(1, d_h, 2))
    inter = lab.apply_rope_interleaved(x, cos, sin)[..., perm]
    half = lab.apply_rope_half_split(x[..., perm], cos, sin)
    np.testing.assert_allclose(inter, half, atol=1e-6)


class RopeStretchTest(unittest.TestCase):
  """After-class stretch: `rope_long_range_decay_probe`."""

  def test_larger_base_preserves_long_range_correlation(self):
    offsets = jnp.array([0, 100, 1000, 5000], dtype=jnp.int32)
    probe = lab.rope_long_range_decay_probe(
        offsets, head_dim=64, bases=(10000.0, 500000.0)
    )
    self.assertAlmostEqual(64.0, float(probe[10000.0][0]), places=4)
    self.assertAlmostEqual(64.0, float(probe[500000.0][0]), places=4)
    self.assertGreater(float(probe[500000.0][-1]), float(probe[10000.0][-1]))


class SwiGluTest(unittest.TestCase):

  def test_swiglu_hidden_dim(self):
    self.assertEqual(2048, lab.swiglu_hidden_dim(768))
    self.assertEqual(11008, lab.swiglu_hidden_dim(4096))
    self.assertEqual(1024, lab.swiglu_hidden_dim(384, 128))
    with self.assertRaises(ValueError):
      lab.swiglu_hidden_dim(0)

  def test_swiglu_mlp_and_fused_parity(self):
    k = jax.random.key(20)
    kx, kg, ku, kd = jax.random.split(k, 4)
    x = jax.random.normal(kx, (2, 4, 32), jnp.float32)
    w_gate = jax.random.normal(kg, (32, 64), jnp.float32) * 0.2
    w_up = jax.random.normal(ku, (32, 64), jnp.float32) * 0.2
    w_down = jax.random.normal(kd, (64, 32), jnp.float32) * 0.2
    w_fused = jnp.concatenate([w_gate, w_up], axis=-1)

    y_sep = lab.swiglu_mlp(x, w_gate, w_up, w_down)
    y_fus = lab.swiglu_mlp_fused(x, w_fused, w_down)
    self.assertEqual(x.shape, y_sep.shape)
    np.testing.assert_allclose(y_sep, y_fus, atol=1e-5)

    g_sep = jax.grad(lambda t: jnp.sum(lab.swiglu_mlp(t, w_gate, w_up, w_down)))(x)
    g_fus = jax.grad(lambda t: jnp.sum(lab.swiglu_mlp_fused(t, w_fused, w_down)))(x)
    np.testing.assert_allclose(g_sep, g_fus, atol=1e-5)


class SwiGluStretchTest(unittest.TestCase):
  """After-class stretch: `mlp_param_and_flop_report`."""

  def test_exact_parity_at_768(self):
    report = lab.mlp_param_and_flop_report(768, multiple_of=256, n_tokens=16)
    self.assertEqual(2048, report['swiglu_d_ff'])
    self.assertEqual(4718592, report['gelu_params'])
    self.assertEqual(4718592, report['swiglu_params'])
    self.assertEqual(report['gelu_flops'], report['swiglu_flops'])
    self.assertAlmostEqual(1.0, float(report['param_ratio']), places=12)


class GqaBlockTest(unittest.TestCase):

  def test_gqa_attention_matches_repeated_mha_reference(self):
    b, n_q, seq_len, d_h = 2, 8, 6, 16
    for n_kv in (8, 2, 1):
      kq, kk, kv = jax.random.split(jax.random.key(30 + n_kv), 3)
      q = jax.random.normal(kq, (b, n_q, seq_len, d_h), jnp.float32)
      k = jax.random.normal(kk, (b, n_kv, seq_len, d_h), jnp.float32)
      v = jax.random.normal(kv, (b, n_kv, seq_len, d_h), jnp.float32)
      g = n_q // n_kv
      k_rep = jnp.repeat(k, g, axis=1)
      v_rep = jnp.repeat(v, g, axis=1)
      scores = jnp.einsum('bhld,bhsd->bhls', q, k_rep) * (d_h**-0.5)
      mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
      scores = jnp.where(mask, scores, jnp.finfo(jnp.float32).min)
      ref = jnp.einsum('bhls,bhsd->bhld', jax.nn.softmax(scores, axis=-1), v_rep)
      got = lab.gqa_attention(q, k, v, causal=True)
      self.assertEqual(q.shape, got.shape)
      np.testing.assert_allclose(got, ref, atol=1e-5)

    with self.assertRaises(ValueError):
      lab.gqa_attention(
          jnp.zeros((1, 6, 4, 8)),
          jnp.zeros((1, 4, 4, 8)),
          jnp.zeros((1, 4, 4, 8)),
      )

  def test_kv_cache_bytes(self):
    self.assertEqual(131072, lab.kv_cache_bytes(1, 1, 32, 8, 128))
    self.assertEqual(2**34, lab.kv_cache_bytes(1, 131072, 32, 8, 128))
    self.assertIsInstance(lab.kv_cache_bytes(1, 1, 1, 1, 1), int)

  def test_modern_block_params_matches_config_and_iso_param(self):
    self.assertEqual(1549152, lab.modern_block_params(384, 8, 2, 48, 1024))
    self.assertEqual(
        1549056, lab.modern_block_params(384, 8, 2, 48, 1024, qk_norm=False)
    )
    self.assertEqual(1770336, lab.modern_block_params(384, 8, 8, 48, 1024))
    self.assertEqual(1770336, lab.modern_block_params(384, 8, 2, 48, 1216))

  def test_modern_block_forward_shape_and_causality(self):
    cfg = lab.ModelConfig(d_model=64, n_q_heads=4, n_kv_heads=2, d_ff=128)
    block = _init_block_slice(jax.random.key(40), cfg)
    actual_params = sum(
        math.prod(leaf.shape) for leaf in jax.tree_util.tree_leaves(block)
    )
    self.assertEqual(
        actual_params,
        lab.modern_block_params(
            cfg.d_model, cfg.n_q_heads, cfg.n_kv_heads, cfg.head_dim, cfg.d_ff
        ),
    )
    x = jax.random.normal(jax.random.key(41), (2, 6, 64), jnp.float32)
    cos, sin = lab.rope_cos_sin(jnp.arange(6), cfg.head_dim, base=cfg.rope_base)
    y = lab.modern_block_forward(block, x, cos, sin, cfg)
    self.assertEqual(x.shape, y.shape)

    # Perturbing token t=4 must not alter positions 0..3.
    x_pert = x.at[:, 4, :].add(5.0)
    y_pert = lab.modern_block_forward(block, x_pert, cos, sin, cfg)
    np.testing.assert_allclose(y[:, :4, :], y_pert[:, :4, :], atol=1e-6)
    self.assertGreater(
        float(jnp.max(jnp.abs(y[:, 4:, :] - y_pert[:, 4:, :]))), 1e-3
    )

  def test_modern_block_forward_matches_explicit_composition_reference(self):
    cfg = lab.ModelConfig(
        d_model=32, n_q_heads=4, n_kv_heads=2, d_ff=64, qk_norm=True, eps=1e-6
    )
    b, seq_len = 2, 6
    d, h = cfg.d_model, cfg.head_dim
    q_dim, kv_dim = cfg.n_q_heads * h, cfg.n_kv_heads * h
    ks = jax.random.split(jax.random.key(42), 12)
    block = {
        'norm1_g': 1.0 + 0.3 * jax.random.normal(ks[0], (d,), jnp.float32),
        'norm2_g': 1.0 + 0.3 * jax.random.normal(ks[1], (d,), jnp.float32),
        'q_norm_g': 1.0 + 0.3 * jax.random.normal(ks[2], (h,), jnp.float32),
        'k_norm_g': 1.0 + 0.3 * jax.random.normal(ks[3], (h,), jnp.float32),
        'wq': jax.random.normal(ks[4], (d, q_dim), jnp.float32) * 0.4,
        'wk': jax.random.normal(ks[5], (d, kv_dim), jnp.float32) * 0.4,
        'wv': jax.random.normal(ks[6], (d, kv_dim), jnp.float32) * 0.4,
        'wo': jax.random.normal(ks[7], (q_dim, d), jnp.float32) * 0.4,
        'w_gate': jax.random.normal(ks[8], (d, cfg.d_ff), jnp.float32) * 0.4,
        'w_up': jax.random.normal(ks[9], (d, cfg.d_ff), jnp.float32) * 0.4,
        'w_down': jax.random.normal(ks[10], (cfg.d_ff, d), jnp.float32) * 0.4,
    }
    x = jax.random.normal(ks[11], (b, seq_len, d), jnp.float32) * 2.0
    cos, sin = lab.rope_cos_sin(jnp.arange(seq_len), h, base=cfg.rope_base)

    got = lab.modern_block_forward(block, x, cos, sin, cfg)

    # Explicit independent composition reference rejecting missing RoPE,
    # QK-norm, GQA, or SwiGLU MLP.
    def ref_rms(u: jax.Array, g: jax.Array) -> jax.Array:
      inv = jax.lax.rsqrt(jnp.mean(u * u, axis=-1, keepdims=True) + cfg.eps)
      return (u * inv) * g

    def ref_rope(u: jax.Array) -> jax.Array:
      u1, u2 = jnp.split(u, 2, axis=-1)
      c = cos[None, None, :, :]
      s = sin[None, None, :, :]
      return jnp.concatenate([u1 * c - u2 * s, u1 * s + u2 * c], axis=-1)

    h1 = ref_rms(x, block['norm1_g'])
    q = (
        (h1 @ block['wq'])
        .reshape(b, seq_len, cfg.n_q_heads, h)
        .transpose(0, 2, 1, 3)
    )
    k = (
        (h1 @ block['wk'])
        .reshape(b, seq_len, cfg.n_kv_heads, h)
        .transpose(0, 2, 1, 3)
    )
    v = (
        (h1 @ block['wv'])
        .reshape(b, seq_len, cfg.n_kv_heads, h)
        .transpose(0, 2, 1, 3)
    )
    q = ref_rope(ref_rms(q, block['q_norm_g']))
    k = ref_rope(ref_rms(k, block['k_norm_g']))
    g_ratio = cfg.n_q_heads // cfg.n_kv_heads
    k_rep = jnp.repeat(k, g_ratio, axis=1)
    v_rep = jnp.repeat(v, g_ratio, axis=1)
    scores = jnp.einsum('bhld,bhsd->bhls', q, k_rep) * (h**-0.5)
    mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
    probs = jax.nn.softmax(
        jnp.where(mask, scores, jnp.finfo(jnp.float32).min), axis=-1
    )
    ctx = (
        jnp.einsum('bhls,bhsd->bhld', probs, v_rep)
        .transpose(0, 2, 1, 3)
        .reshape(b, seq_len, q_dim)
    )
    x_mid = x + ctx @ block['wo']
    h2 = ref_rms(x_mid, block['norm2_g'])
    ref = (
        x_mid
        + (jax.nn.silu(h2 @ block['w_gate']) * (h2 @ block['w_up']))
        @ block['w_down']
    )
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)


class GqaBlockStretchTest(unittest.TestCase):
  """After-class stretch: `iso_param_d_ff_for_gqa` and `run_ablation_ladder`."""

  def test_iso_param_d_ff_for_gqa(self):
    self.assertEqual(1216, lab.iso_param_d_ff_for_gqa(384, 8, 2, 48, 1024))
    self.assertEqual(
        lab.modern_block_params(384, 8, 8, 48, 1024),
        lab.modern_block_params(384, 8, 2, 48, 1216),
    )

  def test_run_ablation_ladder_structure_and_parity(self):
    rows = lab.run_ablation_ladder(steps=5, seed=0)
    names = [r['name'] for r in rows]
    self.assertEqual(
        ['baseline_gpt2', 'plus_rmsnorm', 'plus_rope', 'plus_swiglu', 'plus_gqa'],
        names,
    )
    by_name = {r['name']: r for r in rows}
    self.assertEqual(
        by_name['plus_rope']['block_params'],
        by_name['plus_swiglu']['block_params'],
    )
    self.assertEqual(
        by_name['plus_swiglu']['block_params'],
        by_name['plus_gqa']['block_params'],
    )
    for row in rows:
      self.assertTrue(math.isfinite(row['final_loss']))

  def test_shifted_ce_precision_large_offset(self):
    ce_fn = getattr(lab, '_cross_entropy', None)
    if ce_fn is None:
      # Fallback so starter exercises fail and learner implementations without
      # the private helper remain valid.
      lab.run_ablation_ladder(steps=1, seed=0)
      return
    vocab = 16
    big_logits = jnp.full((2, 4, vocab), 1e8, dtype=jnp.float32)
    targets = jnp.array([[0, 3, 7, 15], [1, 2, 4, 8]], dtype=jnp.int32)
    got = ce_fn(big_logits, targets)
    self.assertTrue(bool(jnp.isfinite(got)))
    np.testing.assert_allclose(got, math.log(vocab), atol=1e-5, rtol=1e-5)


if __name__ == '__main__':
  unittest.main()
