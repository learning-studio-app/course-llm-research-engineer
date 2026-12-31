"""Contracts for the reference lab or, with LAB_STARTER=1, learner code.

The four core classes (`DiagnosticsTest`, `SignalPropTest`, `ForensicsTest`,
`StabilizeTest`) cover the main functions. The `*StretchTest` classes cover the
after-class functions.
"""

import importlib
import math
import os
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import optax

# Support both an installed package and a standalone copy of this directory.
_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
lab = importlib.import_module(
    f'{__package__}.{_MODULE}' if __package__ else _MODULE
)


def _healthy_trace(n_steps: int = 20) -> dict[str, list[float]]:
  return {
      'loss': [4.0 - 0.1 * t for t in range(n_steps)],
      'act_rms': [1.0 + 0.01 * t for t in range(n_steps)],
      'max_attn_logit': [5.0 + 0.1 * t for t in range(n_steps)],
      'pre_clip_grad_norm': [1.0] * n_steps,
      'update_ratio': [1e-3] * n_steps,
  }


class DiagnosticsTest(unittest.TestCase):

  def test_tensor_rms_bf16_upcasts_to_float32(self):
    x = jnp.full((4, 8), 3.0, dtype=jnp.bfloat16)
    rms = lab.tensor_rms(x)
    self.assertEqual(jnp.float32, rms.dtype)
    self.assertAlmostEqual(3.0, float(rms), places=5)

  def test_global_l2_norm_nested_and_empty(self):
    tree = {'a': jnp.ones((2, 2)), 'b': [jnp.full((3,), 2.0)]}
    norm = lab.global_l2_norm(tree)
    self.assertEqual(jnp.float32, norm.dtype)
    self.assertAlmostEqual(4.0, float(norm), places=5)
    empty = lab.global_l2_norm({})
    self.assertEqual(jnp.float32, empty.dtype)
    self.assertAlmostEqual(0.0, float(empty), places=6)

  def test_update_weight_ratios_structure_and_values(self):
    params = {
        'w': jnp.ones((3, 4), dtype=jnp.float32) * 2.0,
        'nested': (jnp.full((5,), -3.0, dtype=jnp.bfloat16),),
    }
    updates = jax.tree_util.tree_map(lambda p: (0.001 * p).astype(p.dtype), params)
    ratios = lab.update_weight_ratios(updates, params)
    self.assertEqual(
        jax.tree_util.tree_structure(params),
        jax.tree_util.tree_structure(ratios),
    )
    self.assertAlmostEqual(1e-3, float(ratios['w']), places=5)
    self.assertAlmostEqual(1e-3, float(ratios['nested'][0]), places=4)

  def test_tree_has_nonfinite_and_jit_with_bf16(self):
    clean = {'a': jnp.ones((2, 3), dtype=jnp.bfloat16), 'b': jnp.zeros(2)}
    with_nan = {'a': jnp.array([1.0, jnp.nan], dtype=jnp.bfloat16)}
    with_inf = {'a': jnp.array([1.0, -jnp.inf], dtype=jnp.bfloat16)}

    @jax.jit
    def check_all(t):
      return (
          lab.tensor_rms(t['a']),
          lab.global_l2_norm(t),
          lab.update_weight_ratios(t, t),
          lab.tree_has_nonfinite(t),
      )

    _, _, _, has_bad = check_all(clean)
    self.assertEqual(jnp.bool_, has_bad.dtype)
    self.assertFalse(bool(has_bad))
    self.assertTrue(bool(jax.jit(lab.tree_has_nonfinite)(with_nan)))
    self.assertTrue(bool(jax.jit(lab.tree_has_nonfinite)(with_inf)))
    self.assertFalse(bool(lab.tree_has_nonfinite({})))


class DiagnosticsStretchTest(unittest.TestCase):
  """After-class stretch: `summarize_layer_scan`."""

  def test_summarize_layer_scan_min_mean_max(self):
    stats = {'act_rms': jnp.array([1.0, 2.0, 3.0, 6.0], dtype=jnp.bfloat16)}
    summary = lab.summarize_layer_scan(stats)
    self.assertEqual(jnp.float32, summary['min_act_rms'].dtype)
    self.assertAlmostEqual(1.0, float(summary['min_act_rms']), places=5)
    self.assertAlmostEqual(3.0, float(summary['mean_act_rms']), places=5)
    self.assertAlmostEqual(6.0, float(summary['max_act_rms']), places=5)


class SignalPropTest(unittest.TestCase):

  def test_init_linear_schemes_and_validation(self):
    key = jax.random.key(0)
    d_in, d_out = 512, 2048
    expected_stds = {
        'lecun': 1.0 / math.sqrt(d_in),
        'xavier': math.sqrt(2.0 / (d_in + d_out)),
        'kaiming': math.sqrt(2.0 / d_in),
        'fixed': 0.02,
    }
    for scheme, target in expected_stds.items():
      key, sub = jax.random.split(key)
      w = lab.init_linear(sub, d_in, d_out, scheme=scheme, std=0.02)
      self.assertEqual((d_in, d_out), w.shape)
      self.assertAlmostEqual(target, float(jnp.std(w)), delta=0.02 * target)
    with self.assertRaises(ValueError):
      lab.init_linear(key, 4, 4, scheme='bogus')
    with self.assertRaises(ValueError):
      lab.init_linear(key, 0, 4)

  def test_residual_scale(self):
    self.assertAlmostEqual(0.125, lab.residual_scale(32), places=12)
    self.assertAlmostEqual(
        1.0 / math.sqrt(36), lab.residual_scale(12, 3), places=12
    )
    with self.assertRaises(ValueError):
      lab.residual_scale(0)

  def test_spectral_norm_power_iter(self):
    k_w, k_p = jax.random.split(jax.random.key(1))
    w = jax.random.normal(k_w, (64, 256), dtype=jnp.float32)
    exact = float(jnp.linalg.svd(w, compute_uv=False)[0])
    est = float(lab.spectral_norm_power_iter(w, k_p, num_iters=100))
    self.assertLess(abs(est - exact) / exact, 0.02)

    diag = jnp.diag(jnp.array([0.5, -5.0, 2.0, 1.0], dtype=jnp.float32))
    self.assertAlmostEqual(
        5.0, float(lab.spectral_norm_power_iter(diag, k_p, num_iters=32)),
        places=3,
    )
    with self.assertRaises(ValueError):
      lab.spectral_norm_power_iter(diag, k_p, num_iters=0)

  def test_probe_residual_rms_scaled_vs_unscaled(self):
    key = jax.random.key(42)
    unscaled = lab.probe_residual_rms(key, 32, 256, False)
    scaled = lab.probe_residual_rms(key, 32, 256, True)
    self.assertEqual((32,), unscaled.shape)
    self.assertEqual((32,), scaled.shape)
    expected_unscaled = math.sqrt(65.0)
    expected_scaled = math.sqrt(2.0)
    self.assertLess(
        abs(float(unscaled[-1]) - expected_unscaled) / expected_unscaled, 0.12
    )
    self.assertLess(
        abs(float(scaled[-1]) - expected_scaled) / expected_scaled, 0.12
    )


class SignalPropStretchTest(unittest.TestCase):
  """After-class stretch: `compare_pre_vs_post_ln_grads`."""

  def test_pre_vs_post_ln_grads_are_finite_and_positive(self):
    norms = lab.compare_pre_vs_post_ln_grads(
        jax.random.key(3), n_layers=12, d_model=64
    )
    self.assertEqual({'pre_ln', 'post_ln'}, set(norms.keys()))
    for name in ('pre_ln', 'post_ln'):
      val = float(norms[name])
      self.assertTrue(math.isfinite(val))
      self.assertGreater(val, 0.0)


class ForensicsTest(unittest.TestCase):

  def test_safe_masked_softmax_values_and_all_masked_grad(self):
    logits = jnp.array(
        [[100.0, 101.0, 99.0], [1.0, 100.0, 2.0], [1.0, 2.0, 3.0]]
    )
    mask = jnp.array(
        [[True, True, True], [True, False, True], [False, False, False]]
    )
    probs = lab.safe_masked_softmax(logits, mask)
    self.assertEqual(jnp.float32, probs.dtype)
    np.testing.assert_allclose(
        probs[0], jax.nn.softmax(logits[0]), atol=1e-6
    )
    # Partial-mask row must ignore the huge masked logit (100.0) before softmax.
    valid_probs = jax.nn.softmax(jnp.array([1.0, 2.0], dtype=jnp.float32))
    np.testing.assert_allclose(
        probs[1],
        jnp.array([valid_probs[0], 0.0, valid_probs[1]], dtype=jnp.float32),
        atol=1e-6,
    )
    np.testing.assert_allclose(probs[2], jnp.zeros(3), atol=1e-6)

    weights = jnp.array([[1.0, -2.0, 0.5], [2.0, 5.0, -1.0], [3.0, 1.0, -1.0]])
    grad_fn = jax.grad(
        lambda z: jnp.sum(lab.safe_masked_softmax(z, mask) * weights)
    )
    grads = grad_fn(logits)
    self.assertTrue(bool(jnp.all(jnp.isfinite(grads))))
    self.assertAlmostEqual(0.0, float(grads[1, 1]), places=6)
    np.testing.assert_allclose(grads[2], jnp.zeros(3), atol=1e-6)

  def test_cross_entropy_with_z_loss(self):
    logits = jax.random.normal(jax.random.key(5), (4, 8))
    targets = jnp.array([0, 3, 5, 7], dtype=jnp.int32)
    ref = jnp.mean(
        optax.softmax_cross_entropy_with_integer_labels(logits, targets)
    )
    ce = lab.cross_entropy_with_z_loss(logits, targets, z_loss_weight=0.0)
    self.assertAlmostEqual(float(ref), float(ce), places=6)

    zero_logits = jnp.zeros((2, 8), dtype=jnp.float32)
    zero_targets = jnp.array([1, 4], dtype=jnp.int32)
    expected = math.log(8.0) + 1e-4 * math.log(8.0) ** 2
    got = lab.cross_entropy_with_z_loss(
        zero_logits, zero_targets, z_loss_weight=1e-4
    )
    self.assertAlmostEqual(expected, float(got), places=6)

    # Non-zero max logits: z-loss must use unshifted logsumexp(logits), not shifted.
    const_logits = jnp.full((2, 8), 10.0, dtype=jnp.float32)
    expected_const = math.log(8.0) + 1e-4 * (10.0 + math.log(8.0)) ** 2
    got_const = lab.cross_entropy_with_z_loss(
        const_logits, zero_targets, z_loss_weight=1e-4
    )
    self.assertAlmostEqual(expected_const, float(got_const), places=5)

    shifted_logits = logits + 10.0
    expected_shifted = float(
        jnp.mean(
            optax.softmax_cross_entropy_with_integer_labels(
                shifted_logits, targets
            )
            + 1e-4 * jnp.square(jax.nn.logsumexp(shifted_logits, axis=-1))
        )
    )
    got_shifted = float(
        lab.cross_entropy_with_z_loss(
            shifted_logits, targets, z_loss_weight=1e-4
        )
    )
    self.assertAlmostEqual(expected_shifted, got_shifted, places=5)

  def test_softcap_logits(self):
    self.assertAlmostEqual(30.0, float(lab.softcap_logits(1000.0, 30.0)), places=4)
    self.assertAlmostEqual(0.1, float(lab.softcap_logits(0.1, 30.0)), places=5)
    self.assertAlmostEqual(-30.0, float(lab.softcap_logits(-1000.0, 30.0)), places=4)
    with self.assertRaises(ValueError):
      lab.softcap_logits(1.0, 0.0)

  def test_diagnose_run_trace_rules_and_priority(self):
    self.assertEqual((-1, 'healthy'), lab.diagnose_run_trace(_healthy_trace()))

    t_overflow = _healthy_trace()
    t_overflow['loss'][0] = float('nan')
    t_overflow['update_ratio'][0] = 0.5
    self.assertEqual((0, 'step0_overflow'), lab.diagnose_run_trace(t_overflow))

    t_rms = _healthy_trace()
    t_rms['act_rms'][0] = 150.0
    self.assertEqual((0, 'step0_overflow'), lab.diagnose_run_trace(t_rms))

    t_lr = _healthy_trace()
    t_lr['update_ratio'][3] = 0.2
    self.assertEqual((3, 'lr_too_high'), lab.diagnose_run_trace(t_lr))

    t_swamp = _healthy_trace()
    t_swamp['update_ratio'][7] = 1e-7
    self.assertEqual((7, 'bf16_swamping'), lab.diagnose_run_trace(t_swamp))

    t_drift = _healthy_trace()
    t_drift['max_attn_logit'][12] = 35.0
    self.assertEqual((12, 'logit_drift'), lab.diagnose_run_trace(t_drift))

    t_spike = _healthy_trace()
    t_spike['pre_clip_grad_norm'][15] = 25.0
    self.assertEqual((15, 'grad_spike'), lab.diagnose_run_trace(t_spike))

    # Non-finite values at t > 0 must never be reported 'healthy'.
    t_nan = _healthy_trace()
    t_nan['loss'][5] = float('nan')
    nan_step, nan_tag = lab.diagnose_run_trace(t_nan)
    self.assertEqual(5, nan_step)
    self.assertNotEqual('healthy', nan_tag)

    t_inf = _healthy_trace()
    t_inf['act_rms'][8] = float('inf')
    inf_step, inf_tag = lab.diagnose_run_trace(t_inf)
    self.assertEqual(8, inf_step)
    self.assertNotEqual('healthy', inf_tag)

    t_gnan = _healthy_trace()
    t_gnan['pre_clip_grad_norm'][12] = float('nan')
    gnan_step, gnan_tag = lab.diagnose_run_trace(t_gnan)
    self.assertEqual(12, gnan_step)
    self.assertNotEqual('healthy', gnan_tag)


class ForensicsStretchTest(unittest.TestCase):
  """After-class stretch: `bf16_swamping_demo`."""

  def test_bf16_swamping_stalls_while_fp32_progresses(self):
    w_bf16, w_fp32 = lab.bf16_swamping_demo(lr=1e-4, steps=100)
    self.assertEqual(jnp.bfloat16, w_bf16.dtype)
    self.assertEqual(jnp.float32, w_fp32.dtype)
    self.assertAlmostEqual(1.0, float(w_bf16), places=6)
    self.assertGreater(float(w_fp32), 1.015)


class StabilizeTest(unittest.TestCase):

  def test_clip_by_global_norm_matches_optax_and_preserves_direction(self):
    grads = {
        'a': jnp.array([3.0, 0.0], dtype=jnp.float32),
        'b': jnp.array([0.0, 4.0], dtype=jnp.float32),
    }
    clipped, pre_norm, was_clipped = lab.clip_by_global_norm(grads, 1.0)
    self.assertAlmostEqual(5.0, float(pre_norm), places=5)
    self.assertTrue(bool(was_clipped))
    self.assertAlmostEqual(1.0, float(lab.global_l2_norm(clipped)), places=5)

    g_flat = jnp.concatenate([grads['a'], grads['b']])
    c_flat = jnp.concatenate([clipped['a'], clipped['b']])
    cos = float(
        jnp.dot(g_flat, c_flat)
        / (jnp.linalg.norm(g_flat) * jnp.linalg.norm(c_flat))
    )
    self.assertAlmostEqual(1.0, cos, places=6)

    ref_tx = optax.clip_by_global_norm(1.0)
    ref_clipped, _ = ref_tx.update(grads, ref_tx.init(grads))
    np.testing.assert_allclose(clipped['a'], ref_clipped['a'], atol=1e-6)
    np.testing.assert_allclose(clipped['b'], ref_clipped['b'], atol=1e-6)

    small = {'a': jnp.array([0.4], dtype=jnp.bfloat16)}
    unchanged, s_norm, s_clipped = lab.clip_by_global_norm(small, 1.0)
    self.assertAlmostEqual(0.4, float(s_norm), places=2)
    self.assertFalse(bool(s_clipped))
    self.assertEqual(jnp.bfloat16, unchanged['a'].dtype)

  def test_warmup_cosine_lr_canonical_points_and_jit(self):
    fn = jax.jit(
        lambda s: lab.warmup_cosine_lr(s, 3e-4, 100, 1000, min_lr=0.0)
    )
    expected = {
        0: 0.0,
        50: 1.5e-4,
        100: 3e-4,
        550: 1.5e-4,
        1000: 0.0,
        2000: 0.0,
    }
    for step, val in expected.items():
      self.assertAlmostEqual(val, float(fn(step)), places=8)
    no_warm = jax.jit(
        lambda s: lab.warmup_cosine_lr(s, 3e-4, 0, 100, min_lr=3e-5)
    )
    self.assertAlmostEqual(3e-4, float(no_warm(0)), places=8)
    self.assertAlmostEqual(3e-5, float(no_warm(100)), places=8)

  def test_broken_vs_rescued_stabilized_train_step(self):
    key = jax.random.key(7)
    k1, k2, k3, kx, ky, kloop = jax.random.split(key, 6)
    params = {
        'w1': lab.init_linear(k1, 32, 32, 'fixed', std=0.02),
        'w2': lab.init_linear(k2, 32, 32, 'fixed', std=0.02),
        'w_out': lab.init_linear(k3, 32, 16, 'fixed', std=0.02),
    }
    batch = (
        jax.random.normal(kx, (8, 32), dtype=jnp.float32),
        jax.random.randint(ky, (8,), 0, 16),
    )

    def loss_fn(p, b):
      bx, by = b
      h = jnp.tanh(jnp.tanh(bx @ p['w1']) @ p['w2'])
      logits = h @ p['w_out']
      aux = {
          'act_rms': lab.tensor_rms(h),
          'max_attn_logit': jnp.max(jnp.abs(logits)),
      }
      return lab.cross_entropy_with_z_loss(logits, by, z_loss_weight=0.0), aux

    def run(tx, max_norm, n_steps):
      st = lab.TrainState(params, tx.init(params), jnp.array(0, jnp.int32), kloop)
      st, hist = jax.lax.scan(
          lambda s, _: lab.stabilized_train_step(s, batch, loss_fn, tx, max_norm),
          st,
          None,
          length=n_steps,
      )
      trace = {
          'loss': np.asarray(hist['loss'], dtype=np.float32).tolist(),
          'act_rms': np.asarray(hist['act_rms'], dtype=np.float32).tolist(),
          'max_attn_logit': np.asarray(hist['max_attn_logit'], dtype=np.float32).tolist(),
          'pre_clip_grad_norm': np.asarray(hist['pre_clip_norm'], dtype=np.float32).tolist(),
          'update_ratio': np.asarray(hist['median_update_ratio'], dtype=np.float32).tolist(),
      }
      return st, hist, trace

    broken_tx = optax.adamw(learning_rate=3e-2, b1=0.9, b2=0.95, weight_decay=0.0)
    _, _, broken_trace = run(broken_tx, max_norm=1e9, n_steps=15)
    b_step, b_tag = lab.diagnose_run_trace(broken_trace)
    self.assertEqual('lr_too_high', b_tag)
    self.assertLessEqual(b_step, 1)

    schedule = lambda s: lab.warmup_cosine_lr(s + 1, 3e-4, 100, 200, min_lr=3e-5)
    good_tx = optax.adamw(learning_rate=schedule, b1=0.9, b2=0.95, weight_decay=0.0)
    final_st, good_hist, good_trace = run(good_tx, max_norm=1.0, n_steps=200)
    self.assertEqual(200, int(final_st.step))
    self.assertFalse(bool(lab.tree_has_nonfinite(good_hist)))
    self.assertLess(max(good_trace['update_ratio']), 1e-1)
    self.assertLess(good_trace['loss'][-1], good_trace['loss'][0])
    self.assertEqual((-1, 'healthy'), lab.diagnose_run_trace(good_trace))


class StabilizeStretchTest(unittest.TestCase):
  """After-class stretch: `ablate_minimal_fix`."""

  def test_ablate_minimal_fix_identifies_lr_failure(self):
    results = lab.ablate_minimal_fix({'total_steps': 60, 'warmup_steps': 20})
    self.assertEqual(
        {'full_fix', 'no_lr_fix', 'no_warmup', 'no_clip'}, set(results.keys())
    )
    self.assertEqual((-1, 'healthy'), results['full_fix'])
    self.assertEqual('lr_too_high', results['no_lr_fix'][1])


if __name__ == '__main__':
  unittest.main()
