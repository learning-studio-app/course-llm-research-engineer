"""Contracts for Lecture 22 or, with LAB_STARTER=1, learner code.

The four core classes (`SpeculativeMathTest`, `SpeculativeLoopTest`,
`QuantizationTest`, `ServingParetoTest`) cover the in-class functions. The
`*StretchTest` classes cover the after-class functions.
"""

import importlib
import math
import os
import unittest

import jax
import jax.numpy as jnp
import numpy as np

_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
lab = importlib.import_module(
    f'{__package__}.{_MODULE}' if __package__ else _MODULE
)


def _make_bigram_model(transition_logits: jax.Array, max_len: int):
  """Returns a stateful bigram model writing token IDs into KVCache.k."""
  vocab = transition_logits.shape[0]
  # Store history in k of shape [1, 1, max_len, 1, 1] to verify exact rollback.
  def init_cache():
    return lab.KVCache(
        k=jnp.full((1, 1, max_len, 1, 1), -99.0, dtype=jnp.float32),
        v=jnp.full((1, 1, max_len, 1, 1), -99.0, dtype=jnp.float32),
        pos=jnp.int32(0),
    )

  def forward(token_ids: jax.Array, cache):
    step_len = token_ids.shape[1]
    vals = token_ids.astype(jnp.float32)[None, :, :, None, None]
    k = jax.lax.dynamic_update_slice(cache.k, vals, (0, 0, cache.pos, 0, 0))
    v = jax.lax.dynamic_update_slice(cache.v, vals * 2.0, (0, 0, cache.pos, 0, 0))
    # Position-dependent shift so cache alignment affects future logits.
    positions = cache.pos + jnp.arange(step_len, dtype=jnp.int32)
    base = transition_logits[token_ids]
    shift = (positions[None, :, None] % vocab) == jnp.arange(vocab)[None, None, :]
    logits = base + 0.15 * shift.astype(jnp.float32)
    return logits, cache._replace(k=k, v=v, pos=cache.pos + jnp.int32(step_len))

  return init_cache, forward


class SpeculativeMathTest(unittest.TestCase):

  def test_residual_two_token_example_and_equal_distributions(self):
    p = jnp.array([0.7, 0.3], dtype=jnp.float32)
    q = jnp.array([0.4, 0.6], dtype=jnp.float32)
    res = lab.residual_distribution(p, q)
    np.testing.assert_allclose(res, [1.0, 0.0], atol=1e-6)
    recovered = jnp.minimum(p, q) + 0.3 * res
    np.testing.assert_allclose(recovered, p, atol=1e-6)

    same = lab.residual_distribution(p, p)
    self.assertTrue(bool(jnp.all(jnp.isfinite(same))))
    np.testing.assert_allclose(same, p, atol=1e-6)

  def test_verify_draft_tokens_strict_zero_rejection_and_bonus(self):
    p = jnp.array([[0.0, 1.0], [0.5, 0.5], [0.2, 0.8]], dtype=jnp.float32)
    q = jnp.array([[0.5, 0.5], [0.5, 0.5]], dtype=jnp.float32)
    # Zero-target draft 0 must be rejected even at u = 0.
    n_acc, dist = lab.verify_draft_tokens(
        jnp.array([0, 1]), p, q, jnp.array([0.0, 0.0])
    )
    self.assertEqual(0, int(n_acc))
    np.testing.assert_allclose(dist, [0.0, 1.0], atol=1e-6)

    # Impossible draft (q == 0) must also be rejected at u = 0.
    q_zero = jnp.array([[0.0, 1.0], [0.5, 0.5]], dtype=jnp.float32)
    p_pos = jnp.array([[0.5, 0.5], [0.5, 0.5], [0.2, 0.8]], dtype=jnp.float32)
    n_acc_z, dist_z = lab.verify_draft_tokens(
        jnp.array([0, 1]), p_pos, q_zero, jnp.array([0.0, 0.0])
    )
    self.assertEqual(0, int(n_acc_z))
    np.testing.assert_allclose(dist_z, [1.0, 0.0], atol=1e-6)

    # All accepted returns bonus distribution p[-1].
    n_all, bonus = lab.verify_draft_tokens(
        jnp.array([1, 1]), p, q, jnp.array([0.99, 0.5])
    )
    self.assertEqual(2, int(n_all))
    np.testing.assert_allclose(bonus, [0.2, 0.8], atol=1e-6)

  def test_expected_tokens_speedup_and_optimal_gamma(self):
    self.assertAlmostEqual(3.3616, lab.expected_tokens_per_step(0.8, 4), places=6)
    self.assertAlmostEqual(5.0, lab.expected_tokens_per_step(1.0, 4), places=6)
    self.assertAlmostEqual(
        3.3616 / 1.2, lab.speculative_speedup(0.8, 4, 0.05), places=6
    )
    self.assertEqual(0, lab.optimal_gamma(0.0, 0.1, max_gamma=8))
    self.assertEqual(8, lab.optimal_gamma(1.0, 0.01, max_gamma=8))


class SpeculativeMathStretchTest(unittest.TestCase):

  def test_marginal_exactness_across_random_and_boundary_laws(self):
    keys = jax.random.split(jax.random.key(0), 2)
    p = jax.nn.softmax(jax.random.normal(keys[0], (10,)))
    q = jax.nn.softmax(jax.random.normal(keys[1], (10,)))
    emitted, err = lab.verify_marginal_exactness(p, q)
    np.testing.assert_allclose(emitted, p, atol=1e-6)
    self.assertLess(float(err), 1e-6)

    p_b = jnp.array([0.6, 0.4, 0.0])
    q_b = jnp.array([0.0, 0.5, 0.5])
    _, err_b = lab.verify_marginal_exactness(p_b, q_b)
    self.assertLess(float(err_b), 1e-6)


class SpeculativeLoopTest(unittest.TestCase):

  def test_cursors_and_cache_prefix_for_0_2_and_3_accepts(self):
    # Deterministic one-hot logits let us control exact accept counts for gamma=3.
    vocab = 5
    def _from_next_seq(next_map: dict[int, int]):
      def forward(token_ids: jax.Array, cache):
        step_len = token_ids.shape[1]
        vals = token_ids.astype(jnp.float32)[None, :, :, None, None]
        k = jax.lax.dynamic_update_slice(cache.k, vals, (0, 0, cache.pos, 0, 0))
        v = jax.lax.dynamic_update_slice(cache.v, vals, (0, 0, cache.pos, 0, 0))
        pos = cache.pos + jnp.arange(step_len, dtype=jnp.int32)
        table = jnp.array([next_map.get(i, 0) for i in range(16)], dtype=jnp.int32)
        logits = jax.nn.one_hot(table[pos], vocab, dtype=jnp.float32) * 100.0
        return logits[None, :, :], cache._replace(
            k=k, v=v, pos=cache.pos + jnp.int32(step_len)
        )
      return forward

    def _empty():
      return lab.KVCache(
          jnp.full((1, 1, 16, 1, 1), -1.0),
          jnp.full((1, 1, 16, 1, 1), -1.0),
          jnp.int32(0),
      )

    target_seq = {0: 1, 1: 2, 2: 3, 3: 4}
    for want_acc, draft_seq in [
        (0, {0: 4, 1: 2, 2: 3}),
        (2, {0: 1, 1: 2, 2: 0}),
        (3, {0: 1, 1: 2, 2: 3}),
    ]:
      t_fn = _from_next_seq(target_seq)
      d_fn = _from_next_seq(draft_seq)
      emitted, n_acc, tc, dc = lab.speculative_round(
          t_fn, d_fn, _empty(), _empty(), last_tok=0, key=jax.random.key(0),
          gamma=3, temperature=0.0,
      )
      self.assertEqual(want_acc, int(n_acc))
      expected_pos = 1 + want_acc
      self.assertEqual(expected_pos, int(tc.pos))
      self.assertEqual(expected_pos, int(dc.pos))
      # Committed prefixes match exact [0, 1, ..., want_acc].
      expected_prefix = np.arange(expected_pos, dtype=np.float32)
      np.testing.assert_array_equal(expected_prefix, tc.k[0, 0, :expected_pos, 0, 0])
      np.testing.assert_array_equal(expected_prefix, dc.k[0, 0, :expected_pos, 0, 0])
      # Padding after n_acc is -1.
      np.testing.assert_array_equal(
          np.full((3 - want_acc,), -1, dtype=np.int32),
          emitted[want_acc + 1 :],
      )

  def test_greedy_parity_and_call_count(self):
    keys = jax.random.split(jax.random.key(3), 2)
    t_logits = jax.random.normal(keys[0], (8, 8)) * 2.0
    d_logits = jax.random.normal(keys[1], (8, 8)) * 2.0
    init_t, t_fn = _make_bigram_model(t_logits, max_len=32)
    init_d, d_fn = _make_bigram_model(d_logits, max_len=32)
    prompt = jnp.array([2, 5, 1], dtype=jnp.int32)

    ref, _, ref_calls = lab.speculative_generate(
        t_fn, t_fn, prompt, max_new_tokens=16, gamma=0, key=jax.random.key(9),
        temperature=0.0, t_cache=init_t(), d_cache=init_t(),
    )
    spec, _, spec_calls = lab.speculative_generate(
        t_fn, d_fn, prompt, max_new_tokens=16, gamma=3, key=jax.random.key(9),
        temperature=0.0, t_cache=init_t(), d_cache=init_d(),
    )
    np.testing.assert_array_equal(ref, spec)
    self.assertEqual(16, ref_calls)
    self.assertLessEqual(spec_calls, 16)

    # Identical draft achieves ceiling(16 / 4) = 4 target calls.
    same, acc, same_calls = lab.speculative_generate(
        t_fn, t_fn, prompt, max_new_tokens=16, gamma=3, key=jax.random.key(9),
        temperature=0.0, t_cache=init_t(), d_cache=init_t(),
    )
    np.testing.assert_array_equal(ref, same)
    self.assertEqual(1.0, acc)
    self.assertEqual(math.ceil(16 / 4), same_calls)

  def test_chi_squared_pooling_and_zero_prob_violation(self):
    # Exact tie on largest bins (0.48 vs 0.48): small bins (E=2+2=4 < 5) merge
    # into lowest index (0), so counts [50, 48, 0, 2] match expected [52, 48].
    probs = np.array([0.48, 0.48, 0.02, 0.02, 0.0])
    counts = np.array([50, 48, 0, 2, 0])
    chi2, df = lab.chi_squared_parity_test(counts, probs)
    self.assertAlmostEqual(0.0, chi2)
    self.assertEqual(1, df)

    # Two small bins summing to 6 >= 5 stay as their own pooled bin -> df = 2.
    probs2 = np.array([0.47, 0.47, 0.03, 0.03])
    counts2 = np.array([47, 47, 6, 0])
    chi2_2, df_2 = lab.chi_squared_parity_test(counts2, probs2)
    self.assertAlmostEqual(0.0, chi2_2)
    self.assertEqual(2, df_2)

    # Positive count on zero-probability bin fails.
    with self.assertRaises(ValueError):
      lab.chi_squared_parity_test([48, 48, 2, 1, 1], probs)

    # Single usable bin fails.
    with self.assertRaises(ValueError):
      lab.chi_squared_parity_test([10, 0], [1.0, 0.0])

  def test_stochastic_first_token_passes_chi_squared(self):
    p_probs = jnp.array([0.5, 0.25, 0.2, 0.05], dtype=jnp.float32)
    q_probs = jnp.array([0.2, 0.4, 0.3, 0.1], dtype=jnp.float32)
    t_logits = jnp.broadcast_to(jnp.log(p_probs), (4, 4))
    d_logits = jnp.broadcast_to(jnp.log(q_probs), (4, 4))
    init_t, t_fn = _make_bigram_model(t_logits, max_len=8)
    init_d, d_fn = _make_bigram_model(d_logits, max_len=8)
    t_cache = init_t()
    d_cache = init_d()
    # Account for _make_bigram_model's +0.15 shift on token 0 at position 0.
    exact_first_logits, _ = t_fn(jnp.array([[0]], dtype=jnp.int32), t_cache)
    exact_p = jax.nn.softmax(exact_first_logits[0, 0], axis=-1)

    @jax.jit
    def sample_many(keys):
      return jax.vmap(
          lambda k: lab.speculative_round(
              t_fn, d_fn, t_cache, d_cache, 0, k, gamma=2, temperature=1.0
          )[0][0]
      )(keys)

    draws = np.asarray(sample_many(jax.random.split(jax.random.key(42), 4000)))
    counts = np.bincount(draws, minlength=4)
    chi2, df = lab.chi_squared_parity_test(counts, np.asarray(exact_p))
    self.assertEqual(3, df)
    self.assertLess(chi2, 20.0)


class SpeculativeLoopStretchTest(unittest.TestCase):

  def test_ngram_prompt_lookup_drafter(self):
    history = [1, 2, 3, 4, 5, 2, 3, 9, 10, 2, 3]
    self.assertEqual([9, 10], lab.ngram_prompt_lookup_drafter(history, n=2, gamma=2))
    self.assertEqual([], lab.ngram_prompt_lookup_drafter(history, n=4, gamma=2))


class QuantizationTest(unittest.TestCase):

  def test_groupwise_shapes_zero_group_and_outlier_isolation(self):
    w = jax.random.normal(jax.random.key(0), (256, 3)) * 0.1
    w = w.at[:128, 0].set(0.0)
    q, scales = lab.quantize_symmetric(w, bits=4, group_size=128)
    self.assertEqual((256, 3), q.shape)
    self.assertEqual(jnp.int8, q.dtype)
    self.assertEqual((2, 3), scales.shape)
    self.assertEqual(jnp.float32, scales.dtype)
    self.assertLessEqual(int(jnp.max(jnp.abs(q))), 7)
    w_hat = lab.dequantize_symmetric(q, scales)
    self.assertTrue(bool(jnp.all(jnp.isfinite(w_hat))))
    np.testing.assert_allclose(w_hat[:128, 0], 0.0)

    # Single outlier in group 0 of column 1 changes only scales[0, 1].
    w_out = w.at[10, 1].set(10.0)
    _, scales_out = lab.quantize_symmetric(w_out, bits=4, group_size=128)
    self.assertGreater(float(scales_out[0, 1]), float(scales[0, 1]))
    np.testing.assert_array_equal(scales_out[1, :], scales[1, :])
    np.testing.assert_array_equal(scales_out[:, 0], scales[:, 0])
    np.testing.assert_array_equal(scales_out[:, 2], scales[:, 2])

  def test_fake_quant_ste_gradient_is_one(self):
    w = jax.random.normal(jax.random.key(1), (8, 4))
    grad = jax.grad(lambda x: jnp.sum(lab.fake_quant_ste(x, bits=4, group_size=4)))(w)
    np.testing.assert_allclose(grad, jnp.ones_like(w), atol=1e-6)

  def test_quantize_linear_pytree_and_effective_bits(self):
    params = {
        'wte': jnp.ones((16, 8)),
        'lm_head': jnp.ones((8, 16)),
        'norm_f_g': jnp.ones((8,)),
        'blocks': {
            'norm1_g': jnp.ones((2, 8)),
            'wq': jax.random.normal(jax.random.key(2), (2, 8, 8)),
            'w_down': jax.random.normal(jax.random.key(3), (2, 16, 8)),
        },
        'bias': jnp.zeros((8,)),
    }
    qp = lab.quantize_linear_pytree(params, bits=4, group_size=4)
    self.assertIsInstance(qp['wte'], jax.Array)
    self.assertIsInstance(qp['lm_head'], jax.Array)
    self.assertIsInstance(qp['norm_f_g'], jax.Array)
    self.assertIsInstance(qp['blocks']['norm1_g'], jax.Array)
    self.assertIsInstance(qp['bias'], jax.Array)
    self.assertIsInstance(qp['blocks']['wq'], lab.QuantizedWeight)
    self.assertEqual((2, 2, 8), qp['blocks']['wq'].scales.shape)
    self.assertEqual((2, 4, 8), qp['blocks']['w_down'].scales.shape)

    self.assertAlmostEqual(4.125, lab.effective_bits_per_weight(4, 128, 16, True))
    self.assertAlmostEqual(4.250, lab.effective_bits_per_weight(4, 128, 16, False))


class QuantizationStretchTest(unittest.TestCase):

  def test_smoothquant_preserves_matmul(self):
    keys = jax.random.split(jax.random.key(5), 2)
    x = jax.random.normal(keys[0], (4, 8)).at[:, 0].set(50.0)
    w = jax.random.normal(keys[1], (8, 6)) * 0.1
    s, x_s, w_s = lab.smoothquant_scale(x, w, alpha=0.5)
    self.assertEqual((8,), s.shape)
    np.testing.assert_allclose(x_s @ w_s, x @ w, atol=1e-4, rtol=1e-4)
    self.assertLess(float(jnp.max(jnp.abs(x_s))), float(jnp.max(jnp.abs(x))))


class ServingParetoTest(unittest.TestCase):

  def test_h100_critical_batches_and_recommender(self):
    model = lab.QuantModelSpec(
        n_params=70_000_000_000, n_layers=80, n_q=64, n_kv=8, d_head=128
    )
    hw = lab.QuantHardware(hbm_bw=3.35e12, hbm_bytes=80_000_000_000)
    itl_w4, tps_w4, hbm_w4, b_w4 = lab.quantized_decode_step(
        model, hw, w_bits=4, kv_bits=16, compute_peak_flops=989e12,
        batch=1, seq_len=1, group_size=None,
    )
    itl_fp8, tps_fp8, hbm_fp8, b_fp8 = lab.quantized_decode_step(
        model, hw, w_bits=8, kv_bits=8, compute_peak_flops=1979e12,
        batch=1, seq_len=1, group_size=None,
    )
    self.assertAlmostEqual(73.8, b_w4, delta=0.5)
    self.assertAlmostEqual(295.4, b_fp8, delta=0.5)
    expected_hbm_w4 = 35_000_000_000.0 + 327_680.0
    expected_itl_w4 = expected_hbm_w4 / 3.35e12
    expected_hbm_fp8 = 70_000_000_000.0 + 163_840.0
    expected_itl_fp8 = expected_hbm_fp8 / 3.35e12
    self.assertAlmostEqual(expected_hbm_w4, hbm_w4, places=1)
    self.assertAlmostEqual(expected_itl_w4, itl_w4, places=9)
    self.assertAlmostEqual(1.0 / expected_itl_w4, tps_w4, places=5)
    self.assertAlmostEqual(expected_hbm_fp8, hbm_fp8, places=1)
    self.assertAlmostEqual(expected_itl_fp8, itl_fp8, places=9)
    self.assertAlmostEqual(1.0 / expected_itl_fp8, tps_fp8, places=5)

    w4_spec = lab.SpecQuantConfig(
        name='w4_spec', w_bits=4, kv_bits=8, compute_peak_flops=989e12,
        group_size=128, gamma=4, alpha=0.8, draft_itl_s=5e-4,
        draft_weight_bytes=2_000_000_000, draft_kv_bytes_per_tok=32_768,
        ppl_delta=0.8, ppl_source='example',
    )
    fp8 = lab.SpecQuantConfig(
        name='fp8', w_bits=8, kv_bits=8, compute_peak_flops=1979e12,
        group_size=128, gamma=0, ppl_delta=0.1, ppl_source='example',
    )
    c1 = lab.joint_spec_quant_metrics(model, hw, w4_spec, batch=1, seq_len=512)
    c2 = lab.joint_spec_quant_metrics(model, hw, fp8, batch=1, seq_len=512)
    expected_c1_weights = 70_000_000_000.0 * (4.125 / 8.0)
    expected_c1_kv = 2 * 80 * 517 * 8 * 128 * 1.0
    expected_c1_draft_hbm = 2_000_000_000.0 + 517 * 32_768.0
    expected_c1_hbm = expected_c1_weights + expected_c1_kv + expected_c1_draft_hbm
    expected_c1_target_s = (expected_c1_weights + expected_c1_kv) / 3.35e12
    expected_c1_draft_s = (4.0 + 0.8**4) * 5e-4
    expected_c1_itl = (expected_c1_target_s + expected_c1_draft_s) / 3.3616
    self.assertAlmostEqual(expected_c1_hbm, c1.total_hbm_bytes, places=1)
    self.assertAlmostEqual(expected_c1_itl, c1.itl_s, places=8)
    self.assertAlmostEqual(1.0 / expected_c1_itl, c1.tok_per_s, places=4)

    expected_c2_hbm = (
        70_000_000_000.0 * (8.125 / 8.0) + 2 * 80 * 512 * 8 * 128 * 1.0
    )
    expected_c2_itl = expected_c2_hbm / 3.35e12
    self.assertAlmostEqual(expected_c2_hbm, c2.total_hbm_bytes, places=1)
    self.assertAlmostEqual(expected_c2_itl, c2.itl_s, places=8)
    self.assertLess(c1.itl_s, c2.itl_s)
    self.assertLess(c1.total_hbm_bytes, c2.total_hbm_bytes)

    # Quality cap rejects the cheaper W4 candidate.
    chosen = lab.recommend_config(
        [c1, c2], max_itl_s=1.0, max_hbm_bytes=80e9, max_ppl_delta=0.2
    )
    self.assertIsNotNone(chosen)
    self.assertEqual('fp8', chosen.name)
    # Impossible memory cap returns None.
    self.assertIsNone(
        lab.recommend_config([c1, c2], max_itl_s=1.0, max_hbm_bytes=1e6, max_ppl_delta=2.0)
    )


class ServingParetoStretchTest(unittest.TestCase):

  def test_sensitivity_per_layer_table_orders_by_output_error(self):
    w = jnp.ones((8, 4)) * 0.25
    w_outlier = w.at[0, 0].set(10.0)
    x = jnp.ones((4, 8))
    table = lab.sensitivity_per_layer_table(
        {'clean': w, 'outlier': w_outlier},
        {'clean': x, 'outlier': x},
        bits=4,
        group_size=8,
    )
    self.assertEqual('outlier', table[0]['layer'])
    self.assertGreater(table[0]['rel_output_err'], table[1]['rel_output_err'])


if __name__ == '__main__':
  unittest.main()
