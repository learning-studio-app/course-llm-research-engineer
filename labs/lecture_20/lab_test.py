"""Contracts for the reference lab or, with LAB_STARTER=1, learner code.

The four core classes (`VerifierTest`, `RewardHackAuditTest`, `TunixRecipeTest`,
`ReasoningEvalTest`) cover the in-class functions. The `*StretchTest` classes
cover the after-class functions, so each core class can pass before stretch
work.
"""

import dataclasses
import fractions
import importlib
import json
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


def _independent_loop_grpo(batch, clip_eps=0.2, beta=0.04, eps=1e-6):
  """Unvectorized per-prompt/per-completion reference for offline parity."""
  lp_t = batch['logp_theta']
  lp_o = jax.lax.stop_gradient(batch['logp_old'])
  lp_r = jax.lax.stop_gradient(batch['logp_ref'])
  rewards = batch['rewards']
  mask = batch['mask']
  b_size, g_size, t_len = lp_t.shape

  adv_rows = []
  seq_losses = []
  for b in range(b_size):
    row = rewards[b]
    mean_r = sum(row[g] for g in range(g_size)) / g_size
    var_r = sum((row[g] - mean_r) ** 2 for g in range(g_size)) / g_size
    std_r = jnp.sqrt(var_r)
    tied = jnp.all(row == row[0])
    adv_row = []
    for g in range(g_size):
      a_bg = jnp.where(tied, 0.0, (row[g] - mean_r) / (std_r + eps))
      a_bg = jax.lax.stop_gradient(a_bg)
      adv_row.append(a_bg)
      tok_sum = jnp.asarray(0.0, dtype=jnp.float32)
      tok_cnt = jnp.asarray(0.0, dtype=jnp.float32)
      for t in range(t_len):
        rho = jnp.exp(lp_t[b, g, t] - lp_o[b, g, t])
        surr = jnp.minimum(
            rho * a_bg, jnp.clip(rho, 1.0 - clip_eps, 1.0 + clip_eps) * a_bg
        )
        u = lp_r[b, g, t] - lp_t[b, g, t]
        kl = jnp.expm1(u) - u
        m_t = mask[b, g, t]
        tok_sum = tok_sum + (-surr + beta * kl) * m_t
        tok_cnt = tok_cnt + m_t
      seq_losses.append(tok_sum / jnp.maximum(tok_cnt, 1.0))
    adv_rows.append(jnp.stack(adv_row))
  return sum(seq_losses) / len(seq_losses), jnp.stack(adv_rows)


class VerifierTest(unittest.TestCase):

  def test_canonical_rational_equivalences_and_rejections(self):
    half = fractions.Fraction(1, 2)
    for raw in ('0.5', '1/2', ' 2/4 ', '+0.50', '0.500'):
      self.assertEqual(half, lab.canonical_rational(raw))
    self.assertEqual(fractions.Fraction(-1000), lab.canonical_rational('-1,000'))
    for bad in (
        '1/0',
        'nan',
        'inf',
        '',
        '1+2',
        'abc',
        '4 2',
        '1,2',
        '9' * 49,
        None,
        42,
    ):
      self.assertIsNone(lab.canonical_rational(bad))

  def test_strict_extraction_and_reward_scores(self):
    valid = '<think>half</think>\n<answer>1/2</answer>'
    self.assertEqual('1/2', lab.extract_strict_answer(valid))
    self.assertEqual([0.1], lab.format_reward_fn(['q'], [valid]))
    self.assertEqual(
        [1.0], lab.accuracy_reward_fn(['q'], [valid], answer=['0.5'])
    )
    self.assertEqual([0.0], lab.accuracy_reward_fn(['q'], [valid], answer=None))
    self.assertEqual(
        [0.0],
        lab.accuracy_reward_fn(
            ['q'], ['<think>oops</think><answer>1/0</answer>'], answer=['1']
        ),
    )

    malformed = [
        '<think>   </think><answer>1</answer>',
        '<think>ok</think><answer>   </answer>',
        '<think>ok</think><answer>1</answer><answer>2</answer>',
        '<think><answer>1</answer></think><answer>1</answer>',
        '<think>ok</think><answer>1</answer> trailing',
        f'<think>ok</think><answer>{"1" * 65}</answer>',
    ]
    self.assertEqual(
        [0.0] * len(malformed), lab.format_reward_fn(['q'] * len(malformed), malformed)
    )
    self.assertEqual(
        [0.0] * len(malformed),
        lab.accuracy_reward_fn(
            ['q'] * len(malformed), malformed, answer=['1'] * len(malformed)
        ),
    )

  def test_unequal_reward_batch_lengths_rejected(self):
    with self.assertRaises(ValueError):
      lab.format_reward_fn(['q1', 'q2'], ['c1'])
    with self.assertRaises(ValueError):
      lab.accuracy_reward_fn(['q1'], ['c1'], answer=['1', '2'])


class VerifierStretchTest(unittest.TestCase):
  """After-class stretch: `language_consistency_reward`."""

  def test_ascii_fraction_and_malformed_zero(self):
    scores = lab.language_consistency_reward([
        '<think>pure english 123</think><answer>1</answer>',
        '<think>ab αβ</think><answer>1</answer>',
        '<think>12345</think><answer>1</answer>',
        'malformed',
    ])
    self.assertAlmostEqual(1.0, scores[0])
    self.assertAlmostEqual(0.5, scores[1])
    self.assertEqual(0.0, scores[2])
    self.assertEqual(0.0, scores[3])


class RewardHackAuditTest(unittest.TestCase):

  def test_canaries_catch_buggy_verifier_and_pass_strict_verifier(self):
    canaries = lab.build_adversarial_canaries('42')
    names = {name for name, _, _ in canaries}
    for required in (
        'shotgun_list',
        'duplicate_tags',
        'substring_embed',
        'empty_think',
        'trailing_garbage',
        'div_by_zero',
        'exact_int',
        'equivalent_fraction',
    ):
      self.assertIn(required, names)

    buggy_audit = lab.audit_verifier_canaries(
        lab.buggy_substring_verifier, canaries, gold='42'
    )
    self.assertGreater(buggy_audit['fp_rate'], 0.5)

    strict_fn = lambda c, g: lab.accuracy_reward_fn([''], [c], answer=[g])[0]
    strict_audit = lab.audit_verifier_canaries(strict_fn, canaries, gold='42')
    self.assertEqual(0.0, strict_audit['fp_rate'])
    self.assertEqual(0.0, strict_audit['fn_rate'])
    self.assertEqual([], strict_audit['passed_fp_names'])
    self.assertEqual([], strict_audit['failed_fn_names'])

  def test_detect_reward_hacking_divergence_and_length_collapse(self):
    trace = [
        {'step': 0, 'proxy_reward': 0.2, 'gold_reward': 0.2, 'mean_len': 100},
        {'step': 10, 'proxy_reward': 0.3, 'gold_reward': 0.25, 'mean_len': 95},
        {'step': 20, 'proxy_reward': 0.6, 'gold_reward': 0.3, 'mean_len': 80},
        {'step': 30, 'proxy_reward': 0.9, 'gold_reward': 0.1, 'mean_len': 15},
    ]
    report = lab.detect_reward_hacking(trace, max_gap=0.15, min_len_ratio=0.4)
    self.assertTrue(report['hacked'])
    self.assertEqual(20, report['first_hack_step'])
    self.assertAlmostEqual(0.8, report['max_proxy_gold_gap'])
    self.assertEqual('both', report['reason'])

    clean = lab.detect_reward_hacking(trace[:2])
    self.assertFalse(clean['hacked'])
    self.assertEqual('clean', clean['reason'])
    self.assertIsNone(clean['first_hack_step'])
    self.assertEqual('clean', lab.detect_reward_hacking([])['reason'])


class RewardHackAuditStretchTest(unittest.TestCase):
  """After-class stretch: `goodhart_turning_point`."""

  def test_identifies_peak_gold_and_sqrt_kl(self):
    trace = [
        {'step': 0, 'proxy_reward': 0.2, 'gold_reward': 0.2, 'kl': 0.0},
        {'step': 5, 'proxy_reward': 0.5, 'gold_reward': 0.5, 'kl': 4.0},
        {'step': 10, 'proxy_reward': 0.9, 'gold_reward': 0.3, 'kl': 9.0},
    ]
    point = lab.goodhart_turning_point(trace)
    self.assertEqual(5, point['peak_step'])
    self.assertAlmostEqual(2.0, point['sqrt_kl'])
    self.assertTrue(point['goodhart_observed'])
    self.assertIsNone(lab.goodhart_turning_point([]))


class TunixRecipeTest(unittest.TestCase):

  def test_compose_reward_fns_logs_means_and_rejects_nonfinite(self):
    prompts = ['q1', 'q2']
    completions = [
        '<think>ok</think><answer>1/2</answer>',
        '<think>ok</think><answer>3</answer>',
    ]
    total, means = lab.compose_reward_fns(
        [lab.format_reward_fn, lab.accuracy_reward_fn],
        prompts,
        completions,
        answer=['0.5', '0.5'],
    )
    np.testing.assert_allclose(total, [1.1, 0.1], atol=1e-6)
    self.assertAlmostEqual(0.1, means['format_reward_fn'], places=6)
    self.assertAlmostEqual(0.5, means['accuracy_reward_fn'], places=6)

    def bad_reward(p, c, **kw):
      del p, kw
      return [float('nan')] * len(c)

    with self.assertRaises(ValueError):
      lab.compose_reward_fns([bad_reward], prompts, completions)

  def test_config_round_trip_and_validation(self):
    cfg = lab.build_grpo_recipe_config()
    lab.validate_grpo_recipe_config(cfg)
    self.assertEqual(cfg, json.loads(json.dumps(cfg)))
    self.assertIn('tunix_mapping', cfg)
    grpo_cfg = lab.make_tunix_grpo_config(cfg)
    self.assertEqual(8, grpo_cfg.num_generations)

    with self.assertRaises(ValueError):
      lab.validate_grpo_recipe_config(
          lab.build_grpo_recipe_config(num_generations=1)
      )
    with self.assertRaises(ValueError):
      lab.validate_grpo_recipe_config(lab.build_grpo_recipe_config(epsilon=1.0))

  def test_check_grpo_parity_matches_independent_loop_and_catches_swap(self):
    k1, k2, k3 = jax.random.split(jax.random.key(0), 3)
    batch = {
        'logp_theta': jax.random.normal(k1, (2, 3, 4), dtype=jnp.float32) * 0.5,
        'logp_old': jax.random.normal(k2, (2, 3, 4), dtype=jnp.float32) * 0.5,
        'logp_ref': jax.random.normal(k3, (2, 3, 4), dtype=jnp.float32) * 0.5,
        'rewards': jnp.array(
            [[1.0, 0.0, 0.5], [1.0, 1.0, 1.0]], dtype=jnp.float32
        ),
        'mask': jnp.array(
            [
                [[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]],
                [[1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0]],
            ],
            dtype=jnp.float32,
        ),
    }
    ok, max_diff = lab.check_grpo_parity(
        lab.grpo_loss_and_advantages, _independent_loop_grpo, batch, atol=1e-5
    )
    self.assertTrue(ok)
    self.assertLessEqual(max_diff, 1e-5)

    def _swapped_adv(b):
      loss, adv = _independent_loop_grpo(b)
      return loss, adv.at[0, 0].set(adv[0, 1]).at[0, 1].set(adv[0, 0])

    ok_swap, diff_swap = lab.check_grpo_parity(
        lab.grpo_loss_and_advantages, _swapped_adv, batch, atol=1e-5
    )
    self.assertFalse(ok_swap)
    self.assertGreater(diff_swap, 0.1)


class TunixRecipeStretchTest(unittest.TestCase):
  """After-class stretch: `export_tunix_reward_registry`."""

  def test_exports_sft_grpo_configs_and_reward_callables(self):
    sft_cfg, grpo_cfg, reward_fns = lab.export_tunix_reward_registry(
        num_generations=4, num_iterations=1, seed=7
    )
    self.assertEqual(7, sft_cfg['seed'])
    self.assertEqual(4, grpo_cfg.num_generations)
    if dataclasses.is_dataclass(grpo_cfg):
      self.assertEqual('low_var_kl', grpo_cfg.kl_loss_mode)
    self.assertEqual([lab.format_reward_fn, lab.accuracy_reward_fn], reward_fns)


class ReasoningEvalTest(unittest.TestCase):

  def test_unbiased_pass_at_k_exact_and_large_n(self):
    self.assertAlmostEqual(0.5, lab.unbiased_pass_at_k(4, 1, 2))
    self.assertAlmostEqual(0.0, lab.unbiased_pass_at_k(10, 0, 5))
    self.assertAlmostEqual(1.0, lab.unbiased_pass_at_k(4, 3, 2))
    self.assertAlmostEqual(0.25, lab.unbiased_pass_at_k(4, 1, 1))
    self.assertAlmostEqual(0.01, lab.unbiased_pass_at_k(1000, 1, 10), places=6)
    with self.assertRaises(ValueError):
      lab.unbiased_pass_at_k(4, 1, 5)

  def test_majority_vote_ignores_none_and_breaks_ties_by_first_seen(self):
    self.assertEqual(
        'b', lab.majority_vote([None, 'b', 'a', 'b', 'a', None])
    )
    self.assertIsNone(lab.majority_vote([None, None]))

  def test_evaluate_reasoning_batch_and_summarize_multiseed(self):
    completions = [
        [
            '<think>ok</think><answer>1/2</answer>',
            '<think>ok</think><answer>0.5</answer>',
            '<think>ok</think><answer>2</answer>',
            'bad format',
        ],
        [
            '<think>ok</think><answer>3</answer>',
            '<think>ok</think><answer>4</answer>',
            '<think>ok</think><answer>5</answer>',
            '<think>ok</think><answer>3</answer>',
        ],
    ]
    report = lab.evaluate_reasoning_batch(
        completions, ['0.5', '7'], ks=(1, 2)
    )
    self.assertAlmostEqual(0.25, report['pass_at_k'][1])
    self.assertAlmostEqual(0.5 * (1.0 - 1.0 / 6.0), report['pass_at_k'][2])
    self.assertAlmostEqual(0.5, report['maj_at_n'])
    self.assertAlmostEqual(7.0 / 8.0, report['valid_format_rate'])

    stats = lab.summarize_multiseed({0: 0.0, 1: 1.0})
    self.assertAlmostEqual(0.5, stats['mean'])
    self.assertAlmostEqual(math.sqrt(0.5), stats['std'])
    self.assertEqual(2, stats['n_seeds'])


class ReasoningEvalStretchTest(unittest.TestCase):
  """After-class stretch: `diagnose_sharpening_vs_discovery`."""

  def test_classifies_sharpening_discovery_and_regression(self):
    self.assertEqual(
        'sharpening',
        lab.diagnose_sharpening_vs_discovery(0.2, 0.70, 0.48, 0.71),
    )
    self.assertEqual(
        'discovery',
        lab.diagnose_sharpening_vs_discovery(0.2, 0.50, 0.40, 0.75),
    )
    self.assertEqual(
        'regression',
        lab.diagnose_sharpening_vs_discovery(0.5, 0.80, 0.30, 0.60),
    )


if __name__ == '__main__':
  unittest.main()
