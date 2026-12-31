"""Contracts for the reference lab or, with LAB_STARTER=1, learner code.

The four core classes (`ReinforceTest`, `PpoClipTest`, `GrpoLossTest`,
`GrpoLoopTest`) cover the in-class functions. The `*StretchTest` classes cover
the after-class functions, so each core class can pass before stretch work.
"""

import importlib
import math
import os
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import optax

_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
lab = importlib.import_module(
    f'{__package__}.{_MODULE}' if __package__ else _MODULE
)


def _bigram_forward(params, ids):
  return params['table'][ids]


class ReinforceTest(unittest.TestCase):

  def test_rloo_exact_values_zero_sum_and_shift_invariance(self):
    rewards = jnp.array([[1.0, 0.0, 1.0, 0.0]], dtype=jnp.float32)
    adv = lab.rloo_advantages(rewards)
    self.assertAlmostEqual(2.0 / 3.0, float(adv[0, 0]), places=6)
    self.assertAlmostEqual(0.0, float(jnp.sum(adv)), places=6)

    shifted = lab.rloo_advantages(rewards + 1000.0)
    np.testing.assert_allclose(adv, shifted, atol=1e-4)

    with self.assertRaises(ValueError):
      lab.rloo_advantages(jnp.array([[1.0]]))

  def test_exact_bandit_grad_and_mc_variance_reduction(self):
    logits = jnp.array([0.2, -0.5, 0.8], dtype=jnp.float32)
    rewards = jnp.array([10.0, 11.0, 12.0], dtype=jnp.float32)
    exact = lab.exact_bandit_grad(logits, rewards)
    probs = jax.nn.softmax(logits)
    expected_r = jnp.sum(probs * rewards)
    np.testing.assert_allclose(exact, probs * (rewards - expected_r), atol=1e-6)

    key = jax.random.key(0)
    mean_base, var_base = lab.estimate_grad_variance(
        key, logits, rewards, group_size=8, num_trials=2000, use_baseline=True
    )
    _, var_raw = lab.estimate_grad_variance(
        key, logits, rewards, group_size=8, num_trials=2000, use_baseline=False
    )
    np.testing.assert_allclose(mean_base, exact, atol=0.1)
    self.assertLess(float(var_base), float(var_raw) * 0.1)

  def test_reinforce_surrogate_stops_advantage_gradient(self):
    logp = jnp.array([-1.0, -2.0], dtype=jnp.float32)
    adv = jnp.array([1.0, -1.0], dtype=jnp.float32)
    grad_adv = jax.grad(lab.reinforce_surrogate, argnums=1)(logp, adv)
    np.testing.assert_array_equal([0.0, 0.0], grad_adv)


class ReinforceStretchTest(unittest.TestCase):
  """After-class stretch: `verify_baseline_unbiased`."""

  def test_large_shift_preserves_rloo_variance_and_explodes_raw(self):
    logits = jnp.array([0.1, -0.3, 0.4], dtype=jnp.float32)
    rewards = jnp.array([0.0, 1.0, 2.0], dtype=jnp.float32)
    report = lab.verify_baseline_unbiased(
        jax.random.key(1), logits, rewards, group_size=8, num_trials=1000
    )
    self.assertLess(report['shifted_grad_max_diff'], 1e-3)
    np.testing.assert_allclose(
        report['baseline_var'], report['baseline_shifted_var'], rtol=1e-2
    )
    self.assertGreater(report['raw_shifted_var'], report['raw_var'] * 100.0)


class PpoClipTest(unittest.TestCase):

  def test_ratio_one_has_zero_clip_frac_and_zero_approx_kl(self):
    lp = jnp.array([[-1.0, -2.0, -0.5]], dtype=jnp.float32)
    adv = jnp.array([[1.0, -1.0, 0.5]], dtype=jnp.float32)
    mask = jnp.array([[1.0, 1.0, 0.0]], dtype=jnp.float32)
    _, metrics = lab.ppo_clipped_surrogate(lp, lp, adv, mask, clip_eps=0.2)
    self.assertAlmostEqual(0.0, float(metrics['clip_frac']), places=6)
    self.assertAlmostEqual(0.0, float(metrics['approx_kl']), places=6)
    self.assertAlmostEqual(1.0, float(metrics['ratio_mean']), places=6)

  def test_clip_boundaries_and_sign_flips(self):
    def _grad(ratio, adv):
      fn = lambda x: lab.ppo_clipped_surrogate(
          jnp.array([x]), jnp.array([0.0]), jnp.array([adv]), jnp.array([1.0])
      )[0]
      return float(jax.grad(fn)(jnp.asarray(math.log(ratio), jnp.float32)))

    self.assertEqual(0.0, _grad(1.3, 1.0))
    self.assertEqual(0.0, _grad(0.7, -1.0))
    self.assertNotEqual(0.0, _grad(0.7, 1.0))
    self.assertNotEqual(0.0, _grad(1.3, -1.0))

    # adv > 0 and ratio = 0.7 is outside [0.8, 1.2] but NOT pessimistically clipped.
    _, m = lab.ppo_clipped_surrogate(
        jnp.array([math.log(0.7)]),
        jnp.array([0.0]),
        jnp.array([1.0]),
        jnp.array([1.0]),
    )
    self.assertAlmostEqual(0.0, float(m['clip_frac']), places=6)

  def test_memory_bill_bytes_full_and_lora(self):
    n = 7_000_000_000
    full = lab.ppo_memory_bill_bytes(n)
    self.assertEqual(36 * n, full['ppo_rlhf_bytes'])
    self.assertEqual(18 * n, full['grpo_rlvr_bytes'])
    self.assertAlmostEqual(2.0, full['ratio'])

    lora = lab.ppo_memory_bill_bytes(n, lora_frac=0.01)
    self.assertEqual(int(round(2 * n + 16 * 0.01 * n)), lora['grpo_rlvr_bytes'])


class PpoClipStretchTest(unittest.TestCase):
  """After-class stretch: `verify_clip_zero_grad`."""

  def test_verify_clip_zero_grad_passes(self):
    self.assertTrue(lab.verify_clip_zero_grad(0.2))


class GrpoLossTest(unittest.TestCase):

  def test_schulman_k3_kl_exact_expectation_and_nonnegativity(self):
    p_cur = jnp.array([0.5, 0.5], dtype=jnp.float32)
    p_ref = jnp.array([0.75, 0.25], dtype=jnp.float32)
    k3 = lab.schulman_k3_kl(jnp.log(p_cur), jnp.log(p_ref))
    self.assertTrue(bool(jnp.all(k3 >= 0.0)))
    expected = 0.5 * math.log(4.0 / 3.0)
    self.assertAlmostEqual(expected, float(jnp.sum(p_cur * k3)), places=6)

  def test_tied_group_gives_zero_reward_gradient_and_finite_metrics(self):
    lp_t = jax.random.normal(jax.random.key(2), (2, 4, 3))
    lp_old = jax.lax.stop_gradient(lp_t)
    lp_ref = jax.random.normal(jax.random.key(3), (2, 4, 3))
    rewards = jnp.array([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 0.0]])
    mask = jnp.ones((2, 4, 3), dtype=jnp.float32)

    adv = lab.grpo_advantages(rewards)
    np.testing.assert_array_equal(jnp.zeros((4,)), adv[0])

    # With beta=0, row 0 (tied) must get zero gradient wrt logp_theta.
    grads = jax.grad(
        lambda x: lab.grpo_loss(x, lp_old, lp_ref, rewards, mask, beta=0.0)[0]
    )(lp_t)
    np.testing.assert_array_equal(jnp.zeros((4, 3)), grads[0])

    loss, metrics = lab.grpo_loss(lp_t, lp_old, lp_ref, rewards, mask)
    self.assertTrue(np.isfinite(float(loss)))
    for value in metrics.values():
      self.assertTrue(np.isfinite(float(value)))
    self.assertAlmostEqual(0.5, float(metrics['zero_std_frac']), places=6)

  def test_grpo_loss_exact_hand_computed_unequal_masks(self):
    # Rewards [1, 0, 1, 0] have mean 0.5 and ddof=0 std 0.5 -> adv = +/-a.
    rewards = jnp.array([[1.0, 0.0, 1.0, 0.0]], dtype=jnp.float32)
    mask = jnp.array(
        [[[1.0, 0.0, 0.0],
          [1.0, 1.0, 1.0],
          [1.0, 1.0, 0.0],
          [1.0, 0.0, 0.0]]],
        dtype=jnp.float32,
    )
    lp_old = jnp.zeros((1, 4, 3), dtype=jnp.float32)
    lp_ref = jnp.zeros((1, 4, 3), dtype=jnp.float32)
    lp_theta = jnp.array(
        [[[math.log(1.5), math.log(3.0), math.log(3.0)],
          [0.0, 0.0, 0.0],
          [math.log(1.1), math.log(1.1), math.log(5.0)],
          [math.log(0.5), math.log(2.0), math.log(2.0)]]],
        dtype=jnp.float32,
    )
    beta = 0.1
    loss, metrics = lab.grpo_loss(
        lp_theta, lp_old, lp_ref, rewards, mask, clip_eps=0.2, beta=beta
    )

    a = 0.5 / (0.5 + 1e-6)
    k3_15 = (1.0 / 1.5 - 1.0) + math.log(1.5)
    k3_11 = (1.0 / 1.1 - 1.0) + math.log(1.1)
    k3_05 = (1.0 / 0.5 - 1.0) + math.log(0.5)
    seq0 = -1.2 * a + beta * k3_15
    seq1 = 1.0 * a
    seq2 = -1.1 * a + beta * k3_11
    seq3 = 0.8 * a + beta * k3_05
    expected_loss = (seq0 + seq1 + seq2 + seq3) / 4.0
    expected_mean_kl = (k3_15 + 2.0 * k3_11 + k3_05) / 7.0

    self.assertAlmostEqual(expected_loss, float(loss), places=5)
    self.assertAlmostEqual(expected_mean_kl, float(metrics['mean_kl']), places=5)
    self.assertAlmostEqual(2.0 / 7.0, float(metrics['clip_frac']), places=6)
    self.assertAlmostEqual(0.5, float(metrics['mean_reward']), places=6)
    self.assertAlmostEqual(0.0, float(metrics['zero_std_frac']), places=6)


class GrpoLossStretchTest(unittest.TestCase):
  """After-class stretch: `verify_k3_unbiased_mc`."""

  def test_k3_mc_matches_exact_kl(self):
    p_t = jnp.array([0.5, 0.5], dtype=jnp.float32)
    p_r = jnp.array([0.75, 0.25], dtype=jnp.float32)
    res = lab.verify_k3_unbiased_mc(jax.random.key(4), p_t, p_r, 40000)
    self.assertAlmostEqual(res['exact_kl'], res['k3_mean'], delta=5 * res['k3_se'])
    self.assertGreater(res['k3_se'], 0.0)


class GrpoLoopTest(unittest.TestCase):

  def test_sample_group_rollouts_includes_first_eos_only(self):
    # Emit token 1 at step 0, EOS (2) at step 1, then token 0 thereafter.
    script = jnp.array(
        [[-10.0, 10.0, -10.0], [-10.0, -10.0, 10.0], [10.0, -10.0, -10.0]],
        dtype=jnp.float32,
    )

    def _step(params, seq_ids, pos):
      del params
      step_idx = jnp.minimum(pos - 1, 2)
      return jnp.broadcast_to(script[step_idx], (seq_ids.shape[0], 3))

    prompts = jnp.array([[0, 1], [1, 0]], dtype=jnp.int32)
    gen_ids, gen_mask = lab.sample_group_rollouts(
        jax.random.key(5),
        params={},
        prompt_ids=prompts,
        group_size=3,
        max_new_tokens=4,
        step_logits_fn=_step,
        eos_id=2,
        temperature=0.0,
    )
    self.assertEqual((2, 3, 4), gen_ids.shape)
    np.testing.assert_array_equal([1, 2, 2, 2], gen_ids[0, 0])
    np.testing.assert_array_equal([1, 1, 0, 0], gen_mask[0, 0])

    # Stochastic sampling (temperature > 0) produces diverse draws across groups.
    sampled_ids, sampled_mask = lab.sample_group_rollouts(
        jax.random.key(6),
        params={},
        prompt_ids=prompts,
        group_size=8,
        max_new_tokens=3,
        step_logits_fn=lambda p, s, pos: jnp.zeros((s.shape[0], 5)),
        eos_id=4,
        temperature=1.0,
    )
    self.assertEqual((2, 8, 3), sampled_ids.shape)
    self.assertEqual((2, 8, 3), sampled_mask.shape)
    for b in range(sampled_ids.shape[0]):
      distinct_rows = {
          tuple(row.tolist()) for row in np.asarray(sampled_ids[b])
      }
      self.assertGreater(len(distinct_rows), 1)

  def test_filter_zero_variance_and_token_entropy(self):
    rewards = jnp.array([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    keep, count = lab.filter_zero_variance_groups(rewards)
    np.testing.assert_array_equal([True, False, False], keep)
    self.assertEqual(1, int(count))

    logits = jnp.zeros((2, 3, 5), dtype=jnp.float32)
    mask = jnp.array([[1, 1, 0], [1, 0, 0]], dtype=jnp.float32)
    self.assertAlmostEqual(
        math.log(5.0), float(lab.token_entropy(logits, mask)), places=5
    )

  def test_asymmetric_clip_higher_and_dr_grpo_fixed_divisor(self):
    lp_125 = jnp.asarray(math.log(1.25), dtype=jnp.float32)
    grad_sym = jax.grad(
        lambda x: lab.asymmetric_ppo_surrogate(
            jnp.array([x]),
            jnp.array([0.0]),
            jnp.array([1.0]),
            jnp.array([1.0]),
            eps_low=0.2,
            eps_high=0.2,
        )[0]
    )(lp_125)
    grad_asym = jax.grad(
        lambda x: lab.asymmetric_ppo_surrogate(
            jnp.array([x]),
            jnp.array([0.0]),
            jnp.array([1.0]),
            jnp.array([1.0]),
            eps_low=0.2,
            eps_high=0.28,
        )[0]
    )(lp_125)
    self.assertEqual(0.0, float(grad_sym))
    self.assertNotEqual(0.0, float(grad_asym))

    # Dr. GRPO divides by max_gen_len, not |y_i|; doubling max_gen_len halves loss.
    lp = jnp.zeros((1, 2, 4), dtype=jnp.float32)
    rewards = jnp.array([[1.0, 0.0]], dtype=jnp.float32)
    mask = jnp.array([[[1, 1, 0, 0], [1, 0, 0, 0]]], dtype=jnp.float32)
    l4, _ = lab.dr_grpo_loss(lp, lp, lp, rewards, mask, max_gen_len=4, beta=0.0)
    l8, _ = lab.dr_grpo_loss(lp, lp, lp, rewards, mask, max_gen_len=8, beta=0.0)
    self.assertAlmostEqual(float(l4) * 0.5, float(l8), places=6)

  def test_grpo_inner_updates_zero_clip_epoch_zero_and_updates_params(self):
    # Tiny arithmetic toy: prompt 0 -> answer 2, prompt 1 -> answer 3.
    params = {'table': jnp.zeros((4, 4), dtype=jnp.float32)}
    ids = jnp.array(
        [[[0, 2], [0, 1]], [[1, 3], [1, 0]]], dtype=jnp.int32
    )
    mask = jnp.ones((2, 2, 1), dtype=jnp.float32)
    rewards = jnp.array([[1.0, 0.0], [1.0, 0.0]], dtype=jnp.float32)
    lp_init = jnp.full((2, 2, 1), -math.log(4.0), dtype=jnp.float32)
    batch = {
        'ids': ids,
        'mask': mask,
        'logp_old': lp_init,
        'logp_ref': lp_init,
        'rewards': rewards,
    }
    tx = optax.adamw(0.5)
    new_params, _, metrics = lab.grpo_inner_updates(
        params, tx.init(params), batch, _bigram_forward, tx, num_epochs=2
    )
    self.assertAlmostEqual(0.0, float(metrics['clip_frac_by_epoch'][0]), places=6)
    self.assertGreater(float(new_params['table'][0, 2]), 0.0)
    self.assertGreater(float(new_params['table'][1, 3]), 0.0)


class GrpoLoopStretchTest(unittest.TestCase):
  """After-class stretch: `length_by_correctness`."""

  def test_tracks_mean_length_for_correct_and_wrong_separately(self):
    mask = jnp.array(
        [[[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0], [1, 1, 1, 0]]],
        dtype=jnp.float32,
    )
    rewards = jnp.array([[1.0, 0.0, 1.0, 0.0]], dtype=jnp.float32)
    mean_c, mean_w = lab.length_by_correctness(mask, rewards)
    self.assertAlmostEqual(1.5, float(mean_c), places=6)
    self.assertAlmostEqual(3.5, float(mean_w), places=6)


if __name__ == '__main__':
  unittest.main()
