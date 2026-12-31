"""Contracts for the reference lab or, with LAB_STARTER=1, learner code.

The four core classes (`InitAndEmbedTest`, `AttentionTest`, `ForwardTest`,
`AuditAndCausalityTest`) cover the in-class functions. The `*StretchTest`
classes cover the after-class functions, so a core class can pass before the
stretch work is done.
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


def _tiny_cfg(tie_weights: bool = True, n_layers: int = 2) -> object:
  return lab.TransformerConfig(
      vocab_size=256 + 16 + lab.N_SPECIAL,
      max_seq_len=16,
      n_layers=n_layers,
      d_model=16,
      n_heads=4,
      d_ff=64,
      tie_weights=tie_weights,
      eps=1e-5,
  )


class InitAndEmbedTest(unittest.TestCase):

  def test_init_params_shapes_and_weight_tying(self):
    key = jax.random.key(0)
    tied_cfg = _tiny_cfg(tie_weights=True, n_layers=3)
    tied = lab.init_params(key, tied_cfg)
    self.assertEqual((280, 16), tied['wte'].shape)
    self.assertEqual((16, 16), tied['wpe'].shape)
    self.assertEqual((16,), tied['ln_f_g'].shape)
    self.assertEqual((16,), tied['ln_f_b'].shape)
    self.assertNotIn('lm_head', tied)
    self.assertEqual((3, 16, 16), tied['blocks']['wq'].shape)
    self.assertEqual((3, 16, 64), tied['blocks']['w_up'].shape)
    self.assertEqual((3, 64, 16), tied['blocks']['w_down'].shape)
    self.assertEqual((3, 16), tied['blocks']['ln1_g'].shape)

    untied_cfg = _tiny_cfg(tie_weights=False, n_layers=3)
    untied = lab.init_params(key, untied_cfg)
    self.assertIn('lm_head', untied)
    self.assertEqual((16, 280), untied['lm_head'].shape)

  def test_distinct_keys_and_determinism(self):
    cfg = _tiny_cfg(n_layers=2)
    key = jax.random.key(42)
    p1 = lab.init_params(key, cfg)
    p2 = lab.init_params(key, cfg)
    for a, b in zip(
        jax.tree_util.tree_leaves(p1), jax.tree_util.tree_leaves(p2)
    ):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    self.assertFalse(jnp.allclose(p1['blocks']['wq'][0], p1['blocks']['wq'][1]))
    self.assertFalse(jnp.allclose(p1['blocks']['wq'][0], p1['blocks']['wk'][0]))
    np.testing.assert_array_equal(
        np.asarray(p1['blocks']['ln1_g']), np.ones((2, 16))
    )
    np.testing.assert_array_equal(
        np.asarray(p1['blocks']['ln2_b']), np.zeros((2, 16))
    )

  def test_residual_projection_scaling_uses_depth(self):
    cfg = lab.TransformerConfig(
        vocab_size=32, max_seq_len=8, n_layers=8, d_model=64, n_heads=4, d_ff=256
    )
    block = lab.init_block(jax.random.key(7), cfg)
    expected_res_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
    self.assertAlmostEqual(0.02, float(jnp.std(block['wq'])), delta=0.003)
    self.assertAlmostEqual(
        expected_res_std, float(jnp.std(block['wo'])), delta=0.002
    )
    self.assertAlmostEqual(
        expected_res_std, float(jnp.std(block['w_down'])), delta=0.001
    )

  def test_embed_tokens_lookup_and_length_check(self):
    cfg = _tiny_cfg()
    params = lab.init_params(jax.random.key(1), cfg)
    ids = jnp.array([3, 1, 4, 1, 5], dtype=jnp.int32)
    emb = lab.embed_tokens(params, ids)
    self.assertEqual((5, 16), emb.shape)
    expected = params['wte'][ids] + params['wpe'][jnp.arange(5)]
    np.testing.assert_allclose(emb, expected, atol=1e-6)
    with self.assertRaises(ValueError):
      lab.embed_tokens(params, jnp.zeros((cfg.max_seq_len + 1,), dtype=jnp.int32))

  def test_invalid_head_count_rejected(self):
    bad = lab.TransformerConfig(
        vocab_size=32, max_seq_len=8, n_layers=1, d_model=10, n_heads=3, d_ff=20
    )
    with self.assertRaises(ValueError):
      lab.init_params(jax.random.key(0), bad)


class InitAndEmbedStretchTest(unittest.TestCase):
  """After-class stretch: `unstack_blocks`."""

  def test_unstack_blocks_slices_axis_zero(self):
    cfg = _tiny_cfg(n_layers=3)
    params = lab.init_params(jax.random.key(9), cfg)
    layers = lab.unstack_blocks(params)
    self.assertEqual(3, len(layers))
    for i, bp in enumerate(layers):
      np.testing.assert_array_equal(
          np.asarray(bp['wq']), np.asarray(params['blocks']['wq'][i])
      )
      self.assertEqual((16, 64), bp['w_up'].shape)


class AttentionTest(unittest.TestCase):

  def test_stable_softmax_matches_jax_on_large_shift(self):
    z = jax.random.normal(jax.random.key(2), (3, 7))
    ref = jax.nn.softmax(z, axis=-1)
    np.testing.assert_allclose(lab.stable_softmax(z, axis=-1), ref, atol=1e-6)
    z_shifted = z + 1e4
    shifted = lab.stable_softmax(z_shifted, axis=-1)
    self.assertTrue(bool(jnp.all(jnp.isfinite(shifted))))
    # Compare tightly against jax.nn.softmax on the same float32-rounded input,
    # and within float32 shift-rounding tolerance against the unshifted ref.
    np.testing.assert_allclose(
        shifted, jax.nn.softmax(z_shifted, axis=-1), atol=1e-6
    )
    np.testing.assert_allclose(shifted, ref, atol=2e-3)
    np.testing.assert_allclose(jnp.sum(shifted, axis=-1), np.ones(3), atol=1e-6)

  def test_causal_mask_lower_triangular(self):
    mask = lab.causal_mask(4)
    self.assertEqual((4, 4), mask.shape)
    self.assertEqual(jnp.bool_, mask.dtype)
    expected = np.tril(np.ones((4, 4), dtype=bool))
    np.testing.assert_array_equal(np.asarray(mask), expected)
    with self.assertRaises(ValueError):
      lab.causal_mask(0)

  def test_causal_mha_shape_jit_and_causality(self):
    cfg = _tiny_cfg(n_layers=1)
    k_b, k_x = jax.random.split(jax.random.key(3))
    bp = lab.init_block(k_b, cfg)
    x = jax.random.normal(k_x, (6, cfg.d_model))
    mask = lab.causal_mask(6)
    jitted = jax.jit(lab.causal_mha, static_argnums=(2,))
    out1 = jitted(bp, x, cfg.n_heads, mask)
    self.assertEqual((6, cfg.d_model), out1.shape)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out1))))

    x_mod = x.at[3].set(x[3] + 5.0)
    out2 = jitted(bp, x_mod, cfg.n_heads, mask)
    self.assertLess(float(jnp.max(jnp.abs(out1[:3] - out2[:3]))), 1e-6)
    self.assertGreater(float(jnp.max(jnp.abs(out1[3:] - out2[3:]))), 1e-5)

  def test_causal_mha_handles_non_identity_head_split(self):
    # Ensure heads split features per token instead of scrambling time axis.
    d_model, n_heads, seq_len = 4, 2, 3
    eye = jnp.eye(d_model)
    bp = {'wq': eye, 'wk': eye, 'wv': eye, 'wo': eye}
    x = jnp.arange(seq_len * d_model, dtype=jnp.float32).reshape(
        seq_len, d_model
    )
    out = lab.causal_mha(bp, x, n_heads, lab.causal_mask(seq_len))
    # Position 0 only attends to itself, so output must equal x[0].
    np.testing.assert_allclose(out[0], x[0], atol=1e-6)

  def test_causal_mha_matches_inline_numeric_reference(self):
    d_model, n_heads, seq_len = 16, 4, 6
    d_h = d_model // n_heads
    keys = jax.random.split(jax.random.key(101), 5)
    bp = {
        'wq': jax.random.normal(keys[0], (d_model, d_model)) * 0.5,
        'wk': jax.random.normal(keys[1], (d_model, d_model)) * 0.5,
        'wv': jax.random.normal(keys[2], (d_model, d_model)) * 0.5,
        'wo': jax.random.normal(keys[3], (d_model, d_model)) * 0.5,
    }
    x = jax.random.normal(keys[4], (seq_len, d_model))
    mask = lab.causal_mask(seq_len)
    got = lab.causal_mha(bp, x, n_heads, mask)

    # Independent per-head reference checking 1/sqrt(d_h), causal mask, and W_o.
    q_all = (x @ bp['wq']).reshape(seq_len, n_heads, d_h)
    k_all = (x @ bp['wk']).reshape(seq_len, n_heads, d_h)
    v_all = (x @ bp['wv']).reshape(seq_len, n_heads, d_h)
    tril = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
    head_outs = []
    for h in range(n_heads):
      scores = (q_all[:, h, :] @ k_all[:, h, :].T) / math.sqrt(d_h)
      scores = jnp.where(tril, scores, -jnp.inf)
      probs = jax.nn.softmax(scores, axis=-1)
      head_outs.append(probs @ v_all[:, h, :])
    ref = jnp.concatenate(head_outs, axis=-1) @ bp['wo']
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)


class AttentionStretchTest(unittest.TestCase):
  """After-class stretch: `causal_mha_with_weights`."""

  def test_attention_weights_are_normalized_and_strictly_causal(self):
    cfg = _tiny_cfg(n_layers=1)
    k_b, k_x = jax.random.split(jax.random.key(11))
    bp = lab.init_block(k_b, cfg)
    x = jax.random.normal(k_x, (5, cfg.d_model))
    mask = lab.causal_mask(5)
    out, probs = lab.causal_mha_with_weights(bp, x, cfg.n_heads, mask)
    self.assertEqual((cfg.n_heads, 5, 5), probs.shape)
    np.testing.assert_allclose(
        jnp.sum(probs, axis=-1), np.ones((cfg.n_heads, 5)), atol=1e-6
    )
    upper = ~np.asarray(mask)
    np.testing.assert_array_equal(np.asarray(probs)[:, upper], 0.0)
    np.testing.assert_allclose(
        out, lab.causal_mha(bp, x, cfg.n_heads, mask), atol=1e-6
    )


class ForwardTest(unittest.TestCase):

  def test_layer_norm_standardizes_features(self):
    x = jnp.array([[1.0, 2.0, 3.0, 4.0], [-2.0, 0.0, 2.0, 0.0]])
    y = lab.layer_norm(x, jnp.ones((4,)), jnp.zeros((4,)), eps=1e-5)
    np.testing.assert_allclose(jnp.mean(y, axis=-1), np.zeros(2), atol=1e-6)
    np.testing.assert_allclose(jnp.var(y, axis=-1), np.ones(2), atol=1e-4)

    gamma = jnp.array([2.0, 0.5, -1.0, 3.0])
    beta = jnp.array([0.1, -0.2, 0.3, -0.4])
    np.testing.assert_allclose(
        lab.layer_norm(x, gamma, beta, eps=1e-5), gamma * y + beta, atol=1e-6
    )

  def test_mlp_uses_exact_gelu(self):
    cfg = _tiny_cfg(n_layers=1)
    k_b, k_x = jax.random.split(jax.random.key(12))
    bp = lab.init_block(k_b, cfg)
    x = jax.random.normal(k_x, (4, cfg.d_model))
    expected = jax.nn.gelu(x @ bp['w_up'], approximate=False) @ bp['w_down']
    np.testing.assert_allclose(lab.mlp(bp, x), expected, atol=1e-6)

  def test_transformer_block_matches_inline_numeric_reference(self):
    d_model, n_heads, d_ff, seq_len = 16, 4, 32, 5
    d_h = d_model // n_heads
    eps = 1e-5
    keys = jax.random.split(jax.random.key(102), 11)
    bp = {
        'ln1_g': 1.0 + 0.2 * jax.random.normal(keys[0], (d_model,)),
        'ln1_b': 0.1 * jax.random.normal(keys[1], (d_model,)),
        'wq': jax.random.normal(keys[2], (d_model, d_model)) * 0.3,
        'wk': jax.random.normal(keys[3], (d_model, d_model)) * 0.3,
        'wv': jax.random.normal(keys[4], (d_model, d_model)) * 0.3,
        'wo': jax.random.normal(keys[5], (d_model, d_model)) * 0.3,
        'ln2_g': 1.0 + 0.2 * jax.random.normal(keys[6], (d_model,)),
        'ln2_b': 0.1 * jax.random.normal(keys[7], (d_model,)),
        'w_up': jax.random.normal(keys[8], (d_model, d_ff)) * 0.3,
        'w_down': jax.random.normal(keys[9], (d_ff, d_model)) * 0.3,
    }
    x = jax.random.normal(keys[10], (seq_len, d_model)) * 2.0
    mask = lab.causal_mask(seq_len)
    got = lab.transformer_block(bp, x, n_heads, eps, mask)

    def inline_ln(u, g, b):
      mu = jnp.mean(u, axis=-1, keepdims=True)
      var = jnp.mean(jnp.square(u - mu), axis=-1, keepdims=True)
      return g * (u - mu) * jax.lax.rsqrt(var + eps) + b

    # Independent pre-norm attention residual then pre-norm MLP residual.
    h1 = inline_ln(x, bp['ln1_g'], bp['ln1_b'])
    q = (h1 @ bp['wq']).reshape(seq_len, n_heads, d_h).transpose(1, 0, 2)
    k = (h1 @ bp['wk']).reshape(seq_len, n_heads, d_h).transpose(1, 0, 2)
    v = (h1 @ bp['wv']).reshape(seq_len, n_heads, d_h).transpose(1, 0, 2)
    scores = jnp.einsum('htd,hsd->hts', q, k) / math.sqrt(d_h)
    tril = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
    probs = jax.nn.softmax(
        jnp.where(tril[None, :, :], scores, -jnp.inf), axis=-1
    )
    ctx = (
        jnp.einsum('hts,hsd->htd', probs, v)
        .transpose(1, 0, 2)
        .reshape(seq_len, d_model)
    )
    x_mid = x + ctx @ bp['wo']
    h2 = inline_ln(x_mid, bp['ln2_g'], bp['ln2_b'])
    ref = (
        x_mid
        + jax.nn.gelu(h2 @ bp['w_up'], approximate=False) @ bp['w_down']
    )
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)

  def test_forward_single_matches_manual_loop_and_batched_forward(self):
    for tie in (True, False):
      cfg = _tiny_cfg(tie_weights=tie, n_layers=3)
      k_p, k_i = jax.random.split(jax.random.key(13 if tie else 14))
      params = lab.init_params(k_p, cfg)
      ids = jax.random.randint(k_i, (2, 7), 0, cfg.vocab_size)
      logits = lab.forward(params, ids, cfg)
      self.assertEqual((2, 7, cfg.vocab_size), logits.shape)

      # Independent explicit loop over layer slices.
      h = lab.embed_tokens(params, ids[0])
      mask = lab.causal_mask(7)
      for i in range(cfg.n_layers):
        bp = jax.tree_util.tree_map(lambda leaf, i=i: leaf[i], params['blocks'])
        h = lab.transformer_block(bp, h, cfg.n_heads, cfg.eps, mask)
      h = lab.layer_norm(h, params['ln_f_g'], params['ln_f_b'], cfg.eps)
      ref0 = h @ (params['wte'].T if tie else params['lm_head'])
      np.testing.assert_allclose(
          lab.forward_single(params, ids[0], cfg), ref0, atol=1e-5
      )
      np.testing.assert_allclose(logits[0], ref0, atol=1e-5)

  def test_jit_traces_once_for_fixed_shape(self):
    cfg = _tiny_cfg(n_layers=2)
    params = lab.init_params(jax.random.key(15), cfg)
    ids1 = jnp.zeros((2, 5), dtype=jnp.int32)
    ids2 = jnp.ones((2, 5), dtype=jnp.int32)
    traces = 0

    @jax.jit
    def compiled_step(p, seqs):
      nonlocal traces
      traces += 1
      return lab.forward(p, seqs, cfg)

    out1 = compiled_step(params, ids1)
    out2 = compiled_step(params, ids2)
    self.assertEqual(1, traces)
    self.assertEqual((2, 5, cfg.vocab_size), out1.shape)
    self.assertEqual((2, 5, cfg.vocab_size), out2.shape)

  def test_scan_keeps_jaxpr_size_independent_of_depth(self):
    cfg2 = _tiny_cfg(n_layers=2)
    cfg8 = _tiny_cfg(n_layers=8)
    p2 = lab.init_params(jax.random.key(20), cfg2)
    p8 = lab.init_params(jax.random.key(20), cfg8)
    ids = jnp.zeros((5,), dtype=jnp.int32)
    j2 = jax.make_jaxpr(lab.forward_single, static_argnums=(2,))(p2, ids, cfg2)
    j8 = jax.make_jaxpr(lab.forward_single, static_argnums=(2,))(p8, ids, cfg8)
    self.assertEqual(len(j2.eqns), len(j8.eqns))


class ForwardStretchTest(unittest.TestCase):
  """After-class stretch: `forward_unrolled_reference`."""

  def test_forward_single_matches_unrolled_reference(self):
    cfg = _tiny_cfg(n_layers=3)
    params = lab.init_params(jax.random.key(16), cfg)
    ids = jnp.array([1, 2, 3, 4, 5], dtype=jnp.int32)
    scanned = lab.forward_single(params, ids, cfg)
    unrolled = lab.forward_unrolled_reference(params, ids, cfg)
    np.testing.assert_allclose(scanned, unrolled, atol=1e-5)


class AuditAndCausalityTest(unittest.TestCase):

  def test_expected_params_matches_init_params_tied_and_untied(self):
    for tie in (True, False):
      cfg = _tiny_cfg(tie_weights=tie, n_layers=3)
      params = lab.init_params(jax.random.key(30), cfg)
      actual = sum(
          math.prod(leaf.shape) for leaf in jax.tree_util.tree_leaves(params)
      )
      counts = lab.expected_params(cfg)
      self.assertEqual(actual, counts['total'])
      self.assertEqual(counts['nonemb'] + counts['embeddings'], counts['total'])

  def test_expected_params_gpt2_small(self):
    gpt2_small = lab.TransformerConfig(
        vocab_size=50257,
        max_seq_len=1024,
        n_layers=12,
        d_model=768,
        n_heads=12,
        d_ff=3072,
        tie_weights=True,
    )
    counts = lab.expected_params(gpt2_small)
    self.assertEqual(84_973_056, counts['nonemb'])
    self.assertEqual(39_383_808, counts['embeddings'])
    self.assertEqual(124_356_864, counts['total'])

  def test_forward_flops_exact_and_head_invariant(self):
    cfg4 = lab.TransformerConfig(
        vocab_size=100, max_seq_len=16, n_layers=2, d_model=16, n_heads=4, d_ff=64
    )
    cfg8 = lab.TransformerConfig(
        vocab_size=100, max_seq_len=16, n_layers=2, d_model=16, n_heads=8, d_ff=64
    )
    b, t = 3, 8
    no_unembed = lab.forward_flops(cfg4, b, t, include_unembed=False)
    with_unembed = lab.forward_flops(cfg4, b, t, include_unembed=True)
    # 2 * (24 * B * T * D^2 + 4 * B * T^2 * D)
    expected_no_unembed = 2 * (24 * b * t * 256 + 4 * b * 64 * 16)
    self.assertEqual(expected_no_unembed, no_unembed)
    self.assertEqual(no_unembed + 2 * b * t * 16 * 100, with_unembed)
    self.assertEqual(with_unembed, lab.forward_flops(cfg8, b, t))
    with self.assertRaises(ValueError):
      lab.forward_flops(cfg4, 0, t)

  def test_check_causality_zero_past_nonzero_future(self):
    cfg = _tiny_cfg(n_layers=2)
    params = lab.init_params(jax.random.key(31), cfg)
    ids = jnp.array([[2, 5, 7, 11, 13], [3, 6, 9, 12, 15]], dtype=jnp.int32)
    past_diff = lab.check_causality(params, ids, cfg, perturb_pos=3)
    self.assertLess(past_diff, 1e-6)
    # Verify perturbation actually alters logits at or after perturb_pos.
    perturbed = ids.at[:, 3].set((ids[:, 3] + 1) % cfg.vocab_size)
    future_diff = float(
        jnp.max(
            jnp.abs(
                lab.forward(params, ids, cfg)[:, 3:]
                - lab.forward(params, perturbed, cfg)[:, 3:]
            )
        )
    )
    self.assertGreater(future_diff, 1e-5)
    self.assertEqual(0.0, lab.check_causality(params, ids, cfg, perturb_pos=0))
    with self.assertRaises(ValueError):
      lab.check_causality(params, ids, cfg, perturb_pos=5)


class AuditAndCausalityStretchTest(unittest.TestCase):
  """After-class stretch: `attention_crossover_len`."""

  def test_crossover_length_matches_6d_and_general_dff(self):
    cfg_4x = lab.TransformerConfig(
        vocab_size=32, max_seq_len=64, n_layers=1, d_model=64, n_heads=4, d_ff=256
    )
    self.assertEqual(384, lab.attention_crossover_len(cfg_4x))
    cfg_custom = lab.TransformerConfig(
        vocab_size=32, max_seq_len=64, n_layers=1, d_model=64, n_heads=4, d_ff=128
    )
    self.assertEqual(256, lab.attention_crossover_len(cfg_custom))


if __name__ == '__main__':
  unittest.main()
