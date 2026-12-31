"""Contracts for Lecture 24 or, with LAB_STARTER=1, learner code.

The four core classes (`EvalAuditTest`, `BudgeterTest`, `HarnessTest`,
`ReportTest`) cover the in-class functions. The `*StretchTest` classes cover
the after-class functions.
"""

import dataclasses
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


class EvalAuditTest(unittest.TestCase):

  def test_normalize_and_ngram_contamination(self):
    self.assertEqual('red fox', lab.normalize_text('  Red,  fox! '))
    flags = lab.ngram_contamination_flags(
        ['the red fox', 'blue fox', 'red'],
        ['Red, fox!'],
        n=2,
    )
    self.assertEqual([True, False, False], flags)
    short_flags = lab.ngram_contamination_flags(['RED!'], ['red'], n=5)
    self.assertEqual([True], short_flags)

  def test_unbiased_pass_at_k_and_bounds(self):
    self.assertAlmostEqual(0.4, lab.unbiased_pass_at_k(5, 1, 2), places=9)
    self.assertEqual(0.0, lab.unbiased_pass_at_k(10, 0, 5))
    self.assertEqual(1.0, lab.unbiased_pass_at_k(10, 6, 5))
    val = lab.unbiased_pass_at_k(1000, 10, 50)
    self.assertTrue(0.0 < val < 1.0)
    for bad in [(5, -1, 1), (5, 6, 1), (5, 1, 0), (5, 1, 6)]:
      with self.assertRaises(ValueError):
        lab.unbiased_pass_at_k(*bad)

  def test_paired_bootstrap_ci_and_split_clean_scores(self):
    key = jax.random.key(0)
    mean, lo, hi = lab.paired_bootstrap_ci([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], key)
    self.assertEqual((1.0, 1.0, 1.0), (mean, lo, hi))

    m1, l1, h1 = lab.paired_bootstrap_ci([0.1, 0.4, 0.2, 0.9], [0.2, 0.3, 0.5, 0.8], key)
    m2, l2, h2 = lab.paired_bootstrap_ci([0.2, 0.3, 0.5, 0.8], [0.1, 0.4, 0.2, 0.9], key)
    self.assertAlmostEqual(m1, -m2, places=6)
    self.assertAlmostEqual(l1, -h2, places=6)
    self.assertAlmostEqual(h1, -l2, places=6)

    # Non-degenerate paired diffs must satisfy lo < mean < hi with width ~ 2 * 1.96 * SE.
    scores_a = np.zeros(100, dtype=np.float32)
    scores_b = np.linspace(-1.0, 3.0, 100, dtype=np.float32)
    bm, blo, bhi = lab.paired_bootstrap_ci(
        scores_a, scores_b, key, num_resamples=4000, alpha=0.05
    )
    self.assertAlmostEqual(1.0, bm, places=5)
    self.assertLess(blo, bm)
    self.assertLess(bm, bhi)
    se = float(np.std(scores_b - scores_a, ddof=1)) / math.sqrt(len(scores_b))
    expected_width = 2.0 * 1.96 * se
    self.assertAlmostEqual(
        expected_width, bhi - blo, delta=0.15 * expected_width
    )

    all_m, clean_m, contam_m, frac = lab.split_clean_scores(
        [0.5, 1.0], [True, True]
    )
    self.assertAlmostEqual(0.75, all_m)
    self.assertIsNone(clean_m)
    self.assertAlmostEqual(0.75, contam_m)
    self.assertEqual(1.0, frac)


class EvalAuditStretchTest(unittest.TestCase):

  def test_minhash_jaccard_flag(self):
    a = [f'tok_{i}' for i in range(40)]
    flagged_same, est_same = lab.minhash_jaccard_flag(a, a, threshold=0.9)
    self.assertTrue(flagged_same)
    self.assertAlmostEqual(1.0, est_same)
    b = [f'other_{i}' for i in range(40)]
    flagged_diff, est_diff = lab.minhash_jaccard_flag(a, b, threshold=0.5)
    self.assertFalse(flagged_diff)
    self.assertEqual(0.0, est_diff)


class BudgeterTest(unittest.TestCase):

  def test_flops_chinchilla_campaign_and_isoflop(self):
    run_flops = lab.training_run_flops(25e6, 500e6)
    self.assertAlmostEqual(7.5e16, run_flops, delta=1e8)
    n_p, n_t = lab.chinchilla_config(7.5e16, tokens_per_param=20.0)
    self.assertAlmostEqual(25e6, n_p, delta=1.0)
    self.assertAlmostEqual(500e6, n_t, delta=20.0)

    budget = lab.campaign_budget(
        runs=[run_flops] * 4,
        n_seeds=3,
        n_sweep_runs=0,
        reserve_frac=0.25,
        n_chips=1,
        peak_flops=989e12,
        mfu=0.30,
        dollar_per_chip_hr=4.0,
    )
    self.assertAlmostEqual(9.0e17, budget['nominal_flops'], delta=1e9)
    self.assertAlmostEqual(1.125e18, budget['total_flops'], delta=1e9)
    self.assertAlmostEqual(1.053252, budget['chip_hours'], places=4)
    self.assertAlmostEqual(budget['chip_hours'] * 4.0, budget['total_cost_usd'], places=6)

    ok_fail, diff_fail = lab.check_isoflop_fairness(100.0, 106.0, tol=0.05)
    self.assertFalse(ok_fail)
    self.assertAlmostEqual(0.06, diff_fail)
    ok_pass, _ = lab.check_isoflop_fairness(100.0, 105.0, tol=0.05)
    self.assertTrue(ok_pass)


class BudgeterStretchTest(unittest.TestCase):

  def test_estimate_moe_vs_dense_parity(self):
    res = lab.estimate_moe_vs_dense_parity(30_000_000, 120_000_000, 30_000_000)
    self.assertEqual(1.0, res['active_flop_ratio'])
    self.assertEqual(4.0, res['memory_ratio'])


class HarnessTest(unittest.TestCase):

  def test_config_hash_is_canonical_and_matches_known_digest(self):
    self.assertEqual('3e20230cacc5', lab.config_hash({'seed': 7, 'width': 64}))
    self.assertEqual('3e20230cacc5', lab.config_hash({'width': 64, 'seed': 7}))
    cfg = lab.RunConfig('mla', 7, 4, 64, use_mla=True)
    self.assertEqual(12, len(lab.config_hash(dataclasses.asdict(cfg))))

  def test_deterministic_step_keys(self):
    k0 = lab.deterministic_step_keys(7, 500, n_keys=2)
    k0_again = lab.deterministic_step_keys(7, 500, n_keys=2)
    k1 = lab.deterministic_step_keys(7, 501, n_keys=2)
    self.assertEqual((2,), k0.shape)
    np.testing.assert_array_equal(
        jax.random.key_data(k0), jax.random.key_data(k0_again)
    )
    self.assertFalse(
        bool(jnp.all(jax.random.key_data(k0) == jax.random.key_data(k1)))
    )

  def test_expand_ablation_matrix_and_single_variable_check(self):
    base = {'lr': 3e-4, 'use_mla': False}
    rows = lab.expand_ablation_matrix(base, {'mla': {'use_mla': True}}, [0, 1, 2])
    self.assertEqual({'lr': 3e-4, 'use_mla': False}, base)
    self.assertEqual(6, len(rows))
    self.assertEqual(6, len({h for _, _, h in rows}))
    self.assertTrue(
        lab.is_single_variable_ablation(
            {'lr': 3e-4, 'use_mla': False, 'seed': 0},
            {'lr': 3e-4, 'use_mla': True, 'seed': 99},
        )
    )
    self.assertFalse(
        lab.is_single_variable_ablation(
            {'lr': 3e-4, 'use_mla': False},
            {'lr': 1e-4, 'use_mla': True},
        )
    )

  def test_aggregate_seeds(self):
    mean, std, se, vmin, vmax = lab.aggregate_seeds([1.0, 2.0, 3.0])
    self.assertAlmostEqual(2.0, mean)
    self.assertAlmostEqual(1.0, std)
    self.assertAlmostEqual(1.0 / math.sqrt(3.0), se)
    self.assertEqual((1.0, 3.0), (vmin, vmax))
    with self.assertRaises(ValueError):
      lab.aggregate_seeds([1.0])


class HarnessStretchTest(unittest.TestCase):

  def test_verify_resume_parity(self):
    def step_fn(state, step, keys):
      del step
      noise = jax.random.normal(keys[0], state['w'].shape) * 0.1
      return {'w': state['w'] + noise, 'step_sum': state['step_sum'] + 1}

    init = {'w': jnp.zeros((4,), dtype=jnp.float32), 'step_sum': 0}
    ok, diff = lab.verify_resume_parity(
        init, step_fn, seed=11, split_step=5, total_steps=10
    )
    self.assertTrue(ok)
    self.assertEqual(0.0, diff)

  def test_verify_resume_parity_rejects_trailing_nan(self):
    def nan_step(state, step, keys):
      del keys
      return {
          'a': state['a'] + float(step),
          'z_nan': jnp.array([1.0, jnp.nan], dtype=jnp.float32),
      }

    init = {
        'a': jnp.zeros((2,), dtype=jnp.float32),
        'z_nan': jnp.zeros((2,), dtype=jnp.float32),
    }
    ok, diff = lab.verify_resume_parity(
        init, nan_step, seed=3, split_step=2, total_steps=4
    )
    self.assertFalse(ok)
    self.assertFalse(math.isfinite(diff))


class ReportTest(unittest.TestCase):

  def test_classify_claim_verdict_three_outcomes_and_mla_noninferiority(self):
    self.assertEqual('inconclusive', lab.classify_claim_verdict(-0.01, 0.015))
    self.assertEqual('confirmed', lab.classify_claim_verdict(0.02, 0.05))
    self.assertEqual('did_not_replicate', lab.classify_claim_verdict(-0.05, -0.01))
    # Lower is better (e.g., validation loss).
    self.assertEqual(
        'confirmed',
        lab.classify_claim_verdict(-0.05, -0.02, higher_is_better=False),
    )
    self.assertEqual(
        'did_not_replicate',
        lab.classify_claim_verdict(0.01, 0.04, higher_is_better=False),
    )
    # Separate MLA noninferiority decision rule.
    self.assertEqual(
        'confirmed', lab.classify_mla_noninferiority(3.5, 1.0, -0.01, 0.015)
    )
    self.assertEqual(
        'inconclusive', lab.classify_mla_noninferiority(3.5, 1.0, -0.01, 0.03)
    )
    self.assertEqual(
        'did_not_replicate', lab.classify_mla_noninferiority(2.0, 1.0, -0.01, 0.015)
    )

  def test_format_cost_and_render_report(self):
    table = lab.format_results_summary({'baseline': [1.0, 2.0, 3.0], 'mla': [0.9, 1.0, 1.1]})
    self.assertIn('baseline', table)
    self.assertIn('mla', table)
    self.assertIn('3', table)

    cost = lab.compute_cost_report(
        final_runs=[{'chip_hours': 1.5}, {'chip_hours': 2.5}],
        debug_runs=[{'chip_hours': 2.0}],
    )
    self.assertAlmostEqual(4.0, cost['final_chip_hours'])
    self.assertAlmostEqual(6.0, cost['total_chip_hours'])

    md = lab.render_capstone_report_md(
        meta={'config_hash': '3e20230cacc5', 'git_sha': 'abc1234', 'data_status': 'mock'},
        results_md=table,
        verdict='confirmed',
        cost_md='4 final / 6 total chip-hours',
        discrepancies=['Smaller batch size than paper'],
    )
    for heading in (
        'Claim & Scope',
        'Method & Controls',
        'Main Results',
        'Error Analysis',
        'Compute & Cost',
        'Discrepancy Log',
        '3e20230cacc5',
        'abc1234',
        '4 final / 6 total chip-hours',
    ):
      self.assertIn(heading, md)


class ReportStretchTest(unittest.TestCase):

  def test_build_error_taxonomy_counts(self):
    counts = lab.build_error_taxonomy_counts(
        ['truncation', 'arithmetic', 'truncation', ' ', 'format']
    )
    self.assertEqual({'truncation': 2, 'arithmetic': 1, 'format': 1}, counts)
    self.assertEqual(4, sum(counts.values()))


if __name__ == '__main__':
  unittest.main()
