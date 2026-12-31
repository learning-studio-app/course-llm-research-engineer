"""Contracts for the reference lab or, with LAB_STARTER=1, learner code.

The four core classes (`ScalingFitTest`, `BudgetPlannerTest`, `MupConfigTest`,
`CoordCheckTest`) cover the main functions. The `*StretchTest` classes cover
the after-class functions.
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

_E = 1.69
_A = 406.4
_B = 410.7
_ALPHA = 0.34
_BETA = 0.28


def _make_v2_tree(cfg):
  d = cfg.d_model
  l = cfg.n_layers
  h = cfg.head_dim
  q_dim = cfg.n_q_heads * h
  kv_dim = cfg.n_kv_heads * h
  blocks = {
      'norm1_g': jnp.ones((l, d), jnp.float32),
      'norm2_g': jnp.ones((l, d), jnp.float32),
      'wq': jnp.zeros((l, d, q_dim), jnp.float32),
      'wk': jnp.zeros((l, d, kv_dim), jnp.float32),
      'wv': jnp.zeros((l, d, kv_dim), jnp.float32),
      'wo': jnp.zeros((l, q_dim, d), jnp.float32),
      'w_gate': jnp.zeros((l, d, cfg.d_ff), jnp.float32),
      'w_up': jnp.zeros((l, d, cfg.d_ff), jnp.float32),
      'w_down': jnp.zeros((l, cfg.d_ff, d), jnp.float32),
  }
  if cfg.qk_norm:
    blocks['q_norm_g'] = jnp.ones((l, h), jnp.float32)
    blocks['k_norm_g'] = jnp.ones((l, h), jnp.float32)
  params = {
      'wte': jnp.zeros((cfg.vocab_size, d), jnp.float32),
      'blocks': blocks,
      'norm_f_g': jnp.ones((d,), jnp.float32),
  }
  if cfg.pos_enc == 'learned':
    params['wpe'] = jnp.zeros((cfg.max_seq_len, d), jnp.float32)
  if not cfg.tie_weights:
    params['lm_head'] = jnp.zeros((d, cfg.vocab_size), jnp.float32)
  return params


class ScalingFitTest(unittest.TestCase):

  def test_fit_isoflop_vertex_exact_parabola_and_validation(self):
    ns = np.geomspace(1e7, 1e9, 7)
    losses = 2.0 + 0.1 * (np.log(ns) - math.log(1e8)) ** 2
    n_opt, min_loss = lab.fit_isoflop_vertex(ns, losses)
    self.assertLess(abs(n_opt - 1e8) / 1e8, 1e-3)
    self.assertAlmostEqual(2.0, min_loss, places=6)

    # Downward-opening parabola must be rejected.
    with self.assertRaises(ValueError):
      lab.fit_isoflop_vertex(ns, -losses)

  def test_fit_isoflop_power_law(self):
    budgets = np.array([1e16, 1e18, 1e20, 1e22])
    n_opts = 3.0 * np.sqrt(budgets)
    a, k = lab.fit_isoflop_power_law(budgets, n_opts)
    self.assertAlmostEqual(0.5, a, places=3)
    self.assertAlmostEqual(3.0, k, places=3)

  def test_chinchilla_loss_reference_point(self):
    val = float(lab.chinchilla_loss(1e9, 2e10, E=_E, A=_A, B=_B, alpha=_ALPHA, beta=_BETA))
    self.assertAlmostEqual(2.580, val, places=3)

  def test_fit_chinchilla_parametric_recovers_grid(self):
    grid_n = np.geomspace(3e7, 3e10, 7)
    grid_d = np.geomspace(1e9, 1e12, 7)
    nn, dd = np.meshgrid(grid_n, grid_d, indexing='ij')
    losses = _E + _A * np.power(nn, -_ALPHA) + _B * np.power(dd, -_BETA)
    e_f, a_f, b_f, alpha_f, beta_f = lab.fit_chinchilla_parametric(
        nn.ravel(), dd.ravel(), losses.ravel(), steps=2000
    )
    self.assertLess(abs(alpha_f - _ALPHA), 0.03)
    self.assertLess(abs(beta_f - _BETA), 0.03)

    held_n = np.array([1e8, 1e9, 1e10])
    held_d = np.array([5e9, 5e10, 5e11])
    true_l = _E + _A * np.power(held_n, -_ALPHA) + _B * np.power(held_d, -_BETA)
    pred_l = np.asarray(
        lab.chinchilla_loss(held_n, held_d, e_f, a_f, b_f, alpha_f, beta_f),
        dtype=np.float64,
    )
    self.assertLess(float(np.max(np.abs(pred_l - true_l) / true_l)), 0.02)


class ScalingFitStretchTest(unittest.TestCase):
  """After-class stretch: `run_toy_isoflop_sweep`."""

  def test_toy_isoflop_sweep_recovers_exponent(self):
    res = lab.run_toy_isoflop_sweep(
        budgets_c=(1e17, 1e18, 1e19),
        E=_E,
        A=_A,
        B=_B,
        alpha=_ALPHA,
        beta=_BETA,
    )
    expected_a = _BETA / (_ALPHA + _BETA)
    self.assertEqual(3, len(res['n_opts']))
    self.assertAlmostEqual(expected_a, res['a'], places=3)


class BudgetPlannerTest(unittest.TestCase):

  def test_compute_optimal_split_and_lagrange_condition(self):
    n_opt, d_opt, a, b = lab.compute_optimal_split(
        1e21, _A, _B, _ALPHA, _BETA
    )
    self.assertAlmostEqual(0.4516, a, places=4)
    self.assertAlmostEqual(0.5484, b, places=4)
    self.assertAlmostEqual(1.0, a + b, places=12)
    self.assertLess(abs(n_opt - 1.824e9) / 1.824e9, 1e-2)
    self.assertLess(abs(d_opt - 9.136e10) / 9.136e10, 1e-2)
    self.assertLess(abs(6.0 * n_opt * d_opt - 1e21) / 1e21, 1e-5)
    lhs = _ALPHA * _A * (n_opt ** (-_ALPHA))
    rhs = _BETA * _B * (d_opt ** (-_BETA))
    self.assertLess(abs(lhs - rhs) / lhs, 1e-5)

  def test_tokens_for_target_loss_round_trip_and_infeasible(self):
    n, d = 2e9, 5e10
    target = float(lab.chinchilla_loss(n, d, _E, _A, _B, _ALPHA, _BETA))
    got_d = lab.tokens_for_target_loss(n, target, _E, _A, _B, _ALPHA, _BETA)
    self.assertLess(abs(got_d - d) / d, 1e-5)
    with self.assertRaises(ValueError):
      lab.tokens_for_target_loss(n, _E, _E, _A, _B, _ALPHA, _BETA)

  def test_plan_lifecycle_optimal_overtrains_with_inference_volume(self):
    target_loss = 2.6
    n_grid = np.geomspace(1e8, 1e10, 60)
    n0, d0, _ = lab.plan_lifecycle_optimal(
        target_loss, 0.0, _E, _A, _B, _ALPHA, _BETA, n_grid
    )
    prev_n, prev_ratio = n0, d0 / n0
    for d_inf in (1e12, 1e13, 1e14):
      ni, di, total = lab.plan_lifecycle_optimal(
          target_loss, d_inf, _E, _A, _B, _ALPHA, _BETA, n_grid
      )
      self.assertAlmostEqual(
          1.0, (6.0 * ni * di + 2.0 * ni * d_inf) / total, places=9
      )
      self.assertLessEqual(ni, prev_n)
      self.assertGreaterEqual(di / ni, prev_ratio)
      prev_n, prev_ratio = ni, di / ni
    self.assertLess(prev_n, n0)


class BudgetPlannerStretchTest(unittest.TestCase):
  """After-class stretch: `estimate_cluster_days`."""

  def test_estimate_cluster_days(self):
    one_day = 8 * 989e12 * 0.40 * 86400.0
    self.assertAlmostEqual(
        1.0, lab.estimate_cluster_days(one_day, 8, 989e12, 0.40), places=9
    )
    with self.assertRaises(ValueError):
      lab.estimate_cluster_days(1.0, 8, mfu=0.0)


class MupConfigTest(unittest.TestCase):

  def test_mup_init_std_base_and_scaled(self):
    for kind in ('embed', 'hidden', 'head_untied'):
      self.assertAlmostEqual(0.02, lab.mup_init_std(kind, 0.02, 1.0), places=12)
    self.assertEqual(0.0, lab.mup_init_std('norm', 0.02, 4.0))
    self.assertAlmostEqual(0.01, lab.mup_init_std('hidden', 0.02, 4.0), places=12)
    self.assertAlmostEqual(
        0.005, lab.mup_init_std('head_untied', 0.02, 4.0), places=12
    )
    with self.assertRaises(ValueError):
      lab.mup_init_std('unknown', 0.02, 1.0)

  def test_mup_label_fn_uses_keys_not_rank(self):
    cfg = lab.ModelConfig(
        vocab_size=32, d_model=16, n_layers=2, n_q_heads=2, n_kv_heads=1,
        d_ff=32, tie_weights=False,
    )
    params = _make_v2_tree(cfg)
    labels = lab.mup_label_fn(params)
    self.assertEqual('embed', labels['wte'])
    self.assertEqual('head', labels['lm_head'])
    self.assertEqual('norm', labels['norm_f_g'])
    self.assertEqual('hidden', labels['blocks']['wq'])
    self.assertEqual('hidden', labels['blocks']['w_gate'])
    self.assertEqual('norm', labels['blocks']['norm1_g'])
    self.assertEqual('norm', labels['blocks']['q_norm_g'])

  def test_mup_attention_scale_and_readout_logits(self):
    self.assertAlmostEqual(0.125, lab.mup_attention_scale(64, 64), places=12)
    self.assertAlmostEqual(0.03125, lab.mup_attention_scale(256, 64), places=12)
    h = jax.random.normal(jax.random.key(50), (2, 16), jnp.float32)
    w = jax.random.normal(jax.random.key(51), (16, 8), jnp.float32)
    np.testing.assert_allclose(
        lab.mup_readout_logits(h, w, 4.0, tied=True), (h @ w) / 4.0, atol=1e-6
    )
    np.testing.assert_allclose(
        lab.mup_readout_logits(h, w, 4.0, tied=False), h @ w, atol=1e-6
    )

  def test_mup_adamw_step_sizes_and_independent_wd(self):
    cfg = lab.ModelConfig(
        vocab_size=8, d_model=8, n_layers=1, n_q_heads=2, n_kv_heads=1,
        d_ff=16, tie_weights=False,
    )
    params = _make_v2_tree(cfg)
    ones = jax.tree_util.tree_map(jnp.ones_like, params)
    tx = lab.mup_adamw(eta_base=1e-2, width_mult=4.0, wd_base=0.0)
    upd, _ = tx.update(ones, tx.init(params), params)
    np.testing.assert_allclose(jnp.abs(upd['wte']), 1e-2, atol=1e-5)
    np.testing.assert_allclose(jnp.abs(upd['norm_f_g']), 1e-2, atol=1e-5)
    np.testing.assert_allclose(jnp.abs(upd['blocks']['wq']), 2.5e-3, atol=1e-5)
    np.testing.assert_allclose(jnp.abs(upd['lm_head']), 2.5e-3, atol=1e-5)

    # Independent weight decay keeps eta_hidden * wd_hidden constant across m.
    ones_p = jax.tree_util.tree_map(jnp.ones_like, params)
    zeros_g = jax.tree_util.tree_map(jnp.zeros_like, params)
    tx_wd = lab.mup_adamw(
        eta_base=1e-2, width_mult=4.0, wd_base=0.1, independent_wd=True
    )
    upd_wd, _ = tx_wd.update(zeros_g, tx_wd.init(ones_p), ones_p)
    np.testing.assert_allclose(upd_wd['blocks']['wq'], -1e-3, atol=1e-6)
    np.testing.assert_allclose(upd_wd['wte'], 0.0, atol=1e-7)
    np.testing.assert_allclose(upd_wd['lm_head'], 0.0, atol=1e-7)


class MupConfigStretchTest(unittest.TestCase):
  """After-class stretch: `init_mup_transformer_params`."""

  def test_init_mup_transformer_params_scales_by_group(self):
    cfg = lab.ModelConfig(
        vocab_size=256, d_model=128, n_layers=8, n_q_heads=4, n_kv_heads=2,
        d_ff=256, tie_weights=False,
    )
    # m = 128 / 32 = 4, res_scale = 1 / sqrt(16) = 0.25.
    params = lab.init_mup_transformer_params(
        jax.random.key(60), cfg, d_base=32, sigma_base=0.04
    )
    self.assertAlmostEqual(0.04, float(jnp.std(params['wte'])), delta=0.004)
    self.assertAlmostEqual(
        0.02, float(jnp.std(params['blocks']['wq'])), delta=0.002
    )
    self.assertAlmostEqual(
        0.005, float(jnp.std(params['blocks']['wo'])), delta=0.001
    )
    self.assertAlmostEqual(
        0.01, float(jnp.std(params['lm_head'])), delta=0.001
    )
    np.testing.assert_allclose(params['norm_f_g'], jnp.ones(128))


class CoordCheckTest(unittest.TestCase):

  def test_loglog_slope(self):
    self.assertAlmostEqual(
        1.0, lab.loglog_slope([64, 128, 256], [8.0, 16.0, 32.0]), places=6
    )
    self.assertAlmostEqual(
        0.0, lab.loglog_slope([64, 128, 256], [3.0, 3.0, 3.0]), places=6
    )

  def test_mup_passes_while_sp_and_buggy_head_fail(self):
    widths = [64, 128, 256, 512, 1024]
    # Average over 3 seeds to eliminate finite-width sampling jitter.
    def avg_table(param_kind: str):
      tables = [
          lab.run_mlp_coord_check(widths, 64, 3e-3, param_kind, num_steps=5, seed=s)
          for s in (0, 1, 2)
      ]
      return {
          k: [float(np.mean([t[k][i] for t in tables])) for i in range(len(widths))]
          for k in tables[0]
      }

    mup_tbl = avg_table('mup')
    for vals in mup_tbl.values():
      self.assertEqual(len(widths), len(vals))
      self.assertTrue(all(math.isfinite(v) and v > 0.0 for v in vals))

    mup_ok, mup_slopes = lab.check_mup_invariance(mup_tbl, widths, max_abs_slope=0.15)
    self.assertTrue(mup_ok, f'Expected muP invariance, got slopes={mup_slopes}')

    sp_ok, sp_slopes = lab.check_mup_invariance(
        avg_table('sp'), widths, max_abs_slope=0.15
    )
    self.assertFalse(sp_ok)
    self.assertGreater(
        max(s for (layer, _), s in sp_slopes.items() if layer in ('hidden', 'logits')),
        0.3,
    )

    bug_ok, bug_slopes = lab.check_mup_invariance(
        avg_table('mup_buggy_head'), widths, max_abs_slope=0.15
    )
    self.assertFalse(bug_ok)
    self.assertGreater(
        max(s for (layer, _), s in bug_slopes.items() if layer in ('hidden', 'logits')),
        0.3,
    )


class CoordCheckStretchTest(unittest.TestCase):
  """After-class stretch: `sweep_lr_sp_vs_mup`."""

  def test_sweep_lr_sp_vs_mup_returns_valid_best_lrs(self):
    widths = (32, 64, 128)
    lrs = (1e-3, 1e-2, 1e-1)
    res = lab.sweep_lr_sp_vs_mup(
        widths=widths, lrs=lrs, d_base=32, num_steps=8, seed=0
    )
    self.assertEqual({'sp', 'mup'}, set(res.keys()))
    for kind in ('sp', 'mup'):
      self.assertEqual(set(widths), set(res[kind].keys()))
      for w in widths:
        self.assertIn(res[kind][w], lrs)


if __name__ == '__main__':
  unittest.main()
