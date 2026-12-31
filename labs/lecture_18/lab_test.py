"""Contracts for the reference lab or, with LAB_STARTER=1, learner code.

The four core classes (`RewardModelTest`, `DpoMathTest`, `DpoLossTest`,
`DpoAuditTest`) cover the in-class functions. The `*StretchTest` classes cover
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


def _tiny_lm_forward(params, ids):
  return params['embed'][ids] @ params['head']


def _tiny_lora_lm_forward(base_params, lora_params, ids, *, alpha):
  x = base_params['embed'][ids]
  out = x @ base_params['head']
  if lora_params is not None:
    rank = lora_params['a'].shape[-1]
    out = out + (alpha / rank) * ((x @ lora_params['a']) @ lora_params['b'])
  return out


class RewardModelTest(unittest.TestCase):

  def test_gather_last_valid_hidden_and_reward_head(self):
    hidden = jnp.arange(2 * 4 * 3, dtype=jnp.float32).reshape(2, 4, 3)
    mask = jnp.array([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=jnp.int32)
    gathered = lab.gather_last_valid_hidden(hidden, mask)
    np.testing.assert_array_equal(hidden[0, 1], gathered[0])
    np.testing.assert_array_equal(hidden[1, 3], gathered[1])

    w_r = jnp.array([[1.0], [0.0], [-1.0]], dtype=jnp.float32)
    b_r = jnp.array([0.5], dtype=jnp.float32)
    rewards = lab.reward_head_forward(hidden, mask, w_r, b_r)
    self.assertEqual((2,), rewards.shape)
    np.testing.assert_allclose(rewards, [-1.5, -1.5], atol=1e-6)

  def test_tied_scores_shift_invariance_and_extreme_stability(self):
    tied = jnp.array([2.0, 2.0], dtype=jnp.float32)
    loss_0, metrics = lab.bradley_terry_loss(tied, tied)
    loss_shifted, _ = lab.bradley_terry_loss(tied + 50.0, tied + 50.0)
    self.assertAlmostEqual(math.log(2.0), float(loss_0), places=6)
    self.assertAlmostEqual(float(loss_0), float(loss_shifted), places=6)
    self.assertAlmostEqual(0.0, float(metrics['margin_mean']), places=6)

    # Per-prompt shift invariance.
    shift = jnp.array([12.0, -7.5], dtype=jnp.float32)
    r_w = jnp.array([1.5, -0.2], dtype=jnp.float32)
    r_l = jnp.array([0.3, 0.8], dtype=jnp.float32)
    base, _ = lab.bradley_terry_loss(r_w, r_l)
    moved, _ = lab.bradley_terry_loss(r_w + shift, r_l + shift)
    self.assertAlmostEqual(float(base), float(moved), places=5)

    extreme, _ = lab.bradley_terry_loss(
        jnp.array([-500.0]), jnp.array([500.0])
    )
    self.assertTrue(np.isfinite(float(extreme)))
    self.assertAlmostEqual(1000.0, float(extreme), places=3)

  def test_listwise_k_matches_pairwise_at_k2_and_ignores_ties(self):
    r_w = jnp.array([1.2, -0.4], dtype=jnp.float32)
    r_l = jnp.array([0.1, 0.5], dtype=jnp.float32)
    rewards = jnp.stack([r_w, r_l], axis=-1)
    ranks = jnp.array([[0, 1], [0, 1]], dtype=jnp.int32)
    bt, _ = lab.bradley_terry_loss(r_w, r_l)
    lw = lab.listwise_k_ranking_loss(rewards, ranks)
    self.assertAlmostEqual(float(bt), float(lw), places=6)
    self.assertEqual(
        0.0,
        float(lab.listwise_k_ranking_loss(rewards, jnp.zeros_like(ranks))),
    )


class RewardModelStretchTest(unittest.TestCase):
  """After-class stretch: `calibrate_rewards`."""

  def test_zero_mean_unit_std_and_constant_guard(self):
    scores = jnp.array([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    cal = lab.calibrate_rewards(scores)
    self.assertAlmostEqual(0.0, float(jnp.mean(cal)), places=6)
    self.assertAlmostEqual(1.0, float(jnp.std(cal)), places=6)
    np.testing.assert_array_equal(
        [0.0, 0.0, 0.0], lab.calibrate_rewards(jnp.array([5.0, 5.0, 5.0]))
    )


class DpoMathTest(unittest.TestCase):

  def test_gibbs_policy_exact_two_point_and_optimality(self):
    ref = jnp.array([0.5, 0.5], dtype=jnp.float32)
    rewards = jnp.array([0.0, math.log(3.0)], dtype=jnp.float32)
    pi_star, log_z = lab.gibbs_optimal_policy(ref, rewards, beta=1.0)
    np.testing.assert_allclose(pi_star, [0.25, 0.75], atol=1e-6)
    self.assertAlmostEqual(math.log(2.0), float(log_z), places=6)

    recovered = lab.recover_reward_up_to_shift(pi_star, ref, beta=1.0)
    np.testing.assert_allclose(recovered - rewards, -1.0 * log_z, atol=1e-5)

    # pi_star strictly beats perturbed distributions on |Y| = 8.
    k1, k2 = jax.random.split(jax.random.key(0))
    ref8 = jax.nn.softmax(jax.random.normal(k1, (8,)))
    rew8 = jax.random.normal(k2, (8,))
    opt8, _ = lab.gibbs_optimal_policy(ref8, rew8, beta=0.5)
    opt_val = float(lab.kl_regularized_objective(opt8, ref8, rew8, beta=0.5))
    for seed in range(1, 6):
      alt = jax.nn.softmax(jax.random.normal(jax.random.key(seed), (8,)))
      self.assertLess(
          float(lab.kl_regularized_objective(alt, ref8, rew8, beta=0.5)),
          opt_val,
      )

  def test_kl_objective_zero_support_returns_neg_inf_and_never_beats_gibbs(
      self,
  ):
    q = jnp.array([1.0, 0.0], dtype=jnp.float32)
    r = jnp.array([0.0, 100.0], dtype=jnp.float32)
    pi_out = jnp.array([0.0, 1.0], dtype=jnp.float32)
    pi_mix = jnp.array([0.5, 0.5], dtype=jnp.float32)

    pi_star, _ = lab.gibbs_optimal_policy(q, r, beta=1.0)
    np.testing.assert_allclose(pi_star, [1.0, 0.0], atol=1e-6)
    opt_val = float(lab.kl_regularized_objective(pi_star, q, r, beta=1.0))
    self.assertAlmostEqual(0.0, opt_val, places=6)

    out_val = float(lab.kl_regularized_objective(pi_out, q, r, beta=1.0))
    mix_val = float(lab.kl_regularized_objective(pi_mix, q, r, beta=1.0))
    self.assertEqual(float('-inf'), out_val)
    self.assertEqual(float('-inf'), mix_val)
    self.assertLess(out_val, opt_val)

    jit_val = float(
        jax.jit(lab.kl_regularized_objective, static_argnums=(3,))(
            pi_out, q, r, 1.0
        )
    )
    self.assertEqual(float('-inf'), jit_val)

  def test_analytic_dpo_grad_weights_match_autodiff(self):
    pol_w = jnp.array([-1.2, -0.5, -2.1], dtype=jnp.float32)
    pol_l = jnp.array([-0.8, -1.5, -1.9], dtype=jnp.float32)
    ref_w = jnp.array([-1.0, -0.7, -2.0], dtype=jnp.float32)
    ref_l = jnp.array([-1.1, -1.0, -2.2], dtype=jnp.float32)
    beta = 0.25
    gw, gl = lab.analytic_dpo_grad_weights(
        beta * (pol_w - ref_w), beta * (pol_l - ref_l), beta
    )
    auto_w, auto_l = jax.grad(
        lambda pw, pl: lab.dpo_loss(pw, pl, ref_w, ref_l, beta=beta)[0],
        argnums=(0, 1),
    )(pol_w, pol_l)
    np.testing.assert_allclose(gw / pol_w.shape[0], auto_w, atol=1e-6)
    np.testing.assert_allclose(gl / pol_l.shape[0], auto_l, atol=1e-6)


class DpoMathStretchTest(unittest.TestCase):
  """After-class stretch: `verify_shift_equivalence`."""

  def test_shift_equivalence_holds_for_arbitrary_offset(self):
    ref = jnp.array([0.1, 0.3, 0.4, 0.2], dtype=jnp.float32)
    rewards = jnp.array([1.0, -2.0, 0.5, 3.0], dtype=jnp.float32)
    self.assertTrue(lab.verify_shift_equivalence(ref, rewards, 0.3, 250.0))


class DpoLossTest(unittest.TestCase):

  def test_sequence_logprobs_ignores_masked_prompt_logits(self):
    logits = jax.random.normal(jax.random.key(3), (2, 5, 4))
    ids = jnp.array([[0, 1, 2, 3, 1], [1, 0, 2, 1, 0]], dtype=jnp.int32)
    mask = jnp.array([[0, 0, 1, 1, 0], [0, 0, 0, 1, 1]], dtype=jnp.int32)
    logp, counts = lab.sequence_logprobs(logits, ids, mask)
    np.testing.assert_array_equal([2.0, 2.0], counts)

    # Perturb logits predicting masked targets (pos 0 -> tok 1, pos 3 -> tok 4).
    perturbed = logits.at[0, 0].add(100.0).at[0, 3].add(-50.0)
    logp2, _ = lab.sequence_logprobs(perturbed, ids, mask)
    np.testing.assert_allclose(logp, logp2, atol=1e-6)

  def test_step_zero_loss_ln2_and_zero_reference_grad(self):
    pol_w = jnp.array([-1.5, -2.0], dtype=jnp.float32)
    pol_l = jnp.array([-0.7, -3.1], dtype=jnp.float32)
    loss, metrics = lab.dpo_loss(pol_w, pol_l, pol_w, pol_l, beta=0.1)
    self.assertAlmostEqual(math.log(2.0), float(loss), places=5)
    self.assertAlmostEqual(0.0, float(metrics['margin']), places=6)

    grad_ref_w, grad_ref_l = jax.grad(
        lambda rw, rl: lab.dpo_loss(pol_w, pol_l, rw, rl, beta=0.1)[0],
        argnums=(0, 1),
    )(pol_w, pol_l)
    np.testing.assert_array_equal(jnp.zeros_like(pol_w), grad_ref_w)
    np.testing.assert_array_equal(jnp.zeros_like(pol_l), grad_ref_l)

  def test_cache_and_dpo_train_step_single_batched_call(self):
    k1, k2 = jax.random.split(jax.random.key(4))
    params = {
        'embed': jax.random.normal(k1, (5, 4)) * 0.2,
        'head': jax.random.normal(k2, (4, 5)) * 0.2,
    }
    chosen_ids = jnp.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=jnp.int32)
    rejected_ids = jnp.array([[0, 1, 4, 2], [1, 2, 0, 1]], dtype=jnp.int32)
    mask = jnp.array([[0, 0, 1, 1], [0, 0, 1, 1]], dtype=jnp.int32)

    ref_w, ref_l = lab.cache_reference_logprobs(
        params, _tiny_lm_forward, chosen_ids, mask, rejected_ids, mask
    )
    batch = {
        'chosen_ids': chosen_ids,
        'chosen_mask': mask,
        'rejected_ids': rejected_ids,
        'rejected_mask': mask,
        'ref_w': ref_w,
        'ref_l': ref_l,
    }
    tx = optax.adamw(1e-2)
    opt_state = tx.init(params)
    new_params, _, metrics = lab.dpo_train_step(
        params, opt_state, batch, _tiny_lm_forward, tx, beta=0.1
    )
    self.assertAlmostEqual(math.log(2.0), float(metrics['loss']), places=5)
    self.assertGreater(float(metrics['grad_norm']), 0.0)
    self.assertFalse(bool(jnp.allclose(params['head'], new_params['head'])))


class DpoLossStretchTest(unittest.TestCase):
  """After-class stretch: `lora_dpo_train_step`."""

  def test_lora_dpo_starts_at_ln2_and_freezes_sft_base(self):
    k1, k2, k3 = jax.random.split(jax.random.key(5), 3)
    base = {
        'embed': jax.random.normal(k1, (5, 4)) * 0.2,
        'head': jax.random.normal(k2, (4, 5)) * 0.2,
    }
    base_snap = jax.tree_util.tree_map(np.array, base)
    lora = {
        'a': jax.random.normal(k3, (4, 2)) * 0.2,
        'b': jnp.zeros((2, 5), dtype=jnp.float32),
    }
    batch = {
        'chosen_ids': jnp.array([[0, 1, 2, 3]], dtype=jnp.int32),
        'chosen_mask': jnp.array([[0, 0, 1, 1]], dtype=jnp.int32),
        'rejected_ids': jnp.array([[0, 1, 4, 2]], dtype=jnp.int32),
        'rejected_mask': jnp.array([[0, 0, 1, 1]], dtype=jnp.int32),
    }
    tx = optax.adamw(1e-2)
    new_lora, _, metrics = lab.lora_dpo_train_step(
        lora, tx.init(lora), base, batch, _tiny_lora_lm_forward, tx, alpha=2.0
    )
    self.assertAlmostEqual(math.log(2.0), float(metrics['loss']), places=5)
    np.testing.assert_array_equal(base_snap['embed'], base['embed'])
    np.testing.assert_array_equal(base_snap['head'], base['head'])
    self.assertFalse(bool(jnp.allclose(lora['b'], new_lora['b'])))


class DpoAuditTest(unittest.TestCase):

  def test_dpo_nll_reduces_to_dpo_when_weight_zero(self):
    pol_w = jnp.array([-2.0, -4.0])
    pol_l = jnp.array([-3.0, -5.0])
    ref_w = jnp.array([-2.1, -3.9])
    ref_l = jnp.array([-2.8, -4.5])
    counts = jnp.array([2.0, 4.0])
    base, _ = lab.dpo_loss(pol_w, pol_l, ref_w, ref_l, beta=0.1)
    same, _ = lab.dpo_nll_loss(
        pol_w, pol_l, ref_w, ref_l, counts, beta=0.1, nll_weight=0.0
    )
    mixed, metrics = lab.dpo_nll_loss(
        pol_w, pol_l, ref_w, ref_l, counts, beta=0.1, nll_weight=0.2
    )
    self.assertAlmostEqual(float(base), float(same), places=6)
    self.assertAlmostEqual(1.0, float(metrics['chosen_nll']), places=6)
    self.assertAlmostEqual(float(base) + 0.2, float(mixed), places=6)

  def test_detect_likelihood_displacement_and_length_corr(self):
    history = [
        {'margin': 0.0, 'r_chosen': 0.0, 'r_rejected': 0.0},
        {'margin': 3.0, 'r_chosen': -4.0, 'r_rejected': -7.0},
    ]
    report = lab.detect_likelihood_displacement(history)
    self.assertTrue(report['displaced'])
    self.assertAlmostEqual(4.0, report['chosen_drop'])
    self.assertAlmostEqual(3.0, report['margin_gain'])

    healthy = [
        {'margin': 0.0, 'r_chosen': 0.0, 'r_rejected': 0.0},
        {'margin': 2.0, 'r_chosen': 1.5, 'r_rejected': -0.5},
    ]
    self.assertFalse(lab.detect_likelihood_displacement(healthy)['displaced'])

    self.assertAlmostEqual(
        1.0,
        lab.length_margin_correlation([1.0, 2.0, 3.0], [10, 20, 30], [5, 10, 15]),
        places=6,
    )
    self.assertEqual(
        0.0,
        lab.length_margin_correlation([1.0, 1.0, 1.0], [10, 20, 30], [5, 10, 15]),
    )

  def test_compare_sft_vs_dpo_deltas(self):
    sft = {'reward_acc': 0.6, 'mean_margin': 0.2, 'chosen_nll': 0.9}
    dpo = {'reward_acc': 0.85, 'mean_margin': 1.1, 'chosen_nll': 1.05}
    cmp = lab.compare_sft_vs_dpo(sft, dpo)
    self.assertAlmostEqual(0.25, cmp['delta_reward_acc'])
    self.assertEqual({'sft': 0.6, 'dpo': 0.85}, cmp['reward_acc'])
    self.assertEqual({'sft': 0.9, 'dpo': 1.05}, cmp['chosen_nll'])


class DpoAuditStretchTest(unittest.TestCase):
  """After-class stretch: `simpo_margin_loss`."""

  def test_length_normalized_and_margin_sensitive(self):
    loss, metrics = lab.simpo_margin_loss(
        jnp.array([-2.0]),
        jnp.array([-4.0]),
        jnp.array([2.0]),
        jnp.array([4.0]),
        beta=2.0,
        gamma=0.5,
    )
    # Same per-token log-prob (-1.0), so scaled margin is 0 and loss = -log_sig(-0.5).
    expected = float(-jax.nn.log_sigmoid(-0.5))
    self.assertAlmostEqual(expected, float(loss), places=6)
    self.assertAlmostEqual(0.0, float(metrics['margin']), places=6)


if __name__ == '__main__':
  unittest.main()
