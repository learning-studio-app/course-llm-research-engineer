"""Contracts for Lecture 12 or, with LAB_STARTER=1, learner code.

Core classes (`RematPolicyTest`, `GradAccumTest`, `MixedPrecisionTest`,
`Fp8BlockScaleTest`) cover the required functions. `*StretchTest` classes cover
the after-class stretch functions.
"""

from dataclasses import dataclass
import importlib
import os
import unittest

import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
import numpy as np
import optax

# Support both an installed package and a standalone copy of this directory.
_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
lab = importlib.import_module(
    f'{__package__}.{_MODULE}' if __package__ else _MODULE
)


def _toy_layer(x, w):
  hidden = checkpoint_name(jnp.tanh(x @ w), 'mlp_hidden')
  return x + 0.1 * hidden, None


class RematPolicyTest(unittest.TestCase):

  def test_all_four_modes_produce_identical_loss_and_grads(self):
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    x = jax.random.normal(k1, (4, 16), dtype=jnp.float32)
    params = jax.random.normal(k2, (16, 16, 16), dtype=jnp.float32) * 0.2

    def loss_fn(inp, p, mode):
      return jnp.mean(lab.run_scanned_stack(_toy_layer, inp, p, mode) ** 2)

    base_val, base_grad = jax.value_and_grad(loss_fn, argnums=1)(
        x, params, 'none'
    )
    for mode in ('full', 'dots', 'named_mlp'):
      val, grad = jax.value_and_grad(loss_fn, argnums=1)(x, params, mode)
      np.testing.assert_allclose(val, base_val, atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(grad, base_grad, atol=1e-5, rtol=1e-5)

  def test_remat_primitive_inside_scan_body_iff_enabled(self):
    k1, k2 = jax.random.split(jax.random.PRNGKey(3))
    x = jax.random.normal(k1, (4, 16), dtype=jnp.float32)
    params = jax.random.normal(k2, (8, 16, 16), dtype=jnp.float32) * 0.2
    remat_prims = {'remat2', 'checkpoint'}

    for mode in ('none', 'full', 'dots', 'named_mlp'):
      jaxpr = jax.make_jaxpr(
          lambda inp, p, m=mode: lab.run_scanned_stack(_toy_layer, inp, p, m)
      )(x, params)
      top_prims = {eqn.primitive.name for eqn in jaxpr.eqns}
      scan_eqns = [eqn for eqn in jaxpr.eqns if eqn.primitive.name == 'scan']
      self.assertEqual(1, len(scan_eqns))
      body_prims = {
          eqn.primitive.name for eqn in scan_eqns[0].params['jaxpr'].eqns
      }
      if mode == 'none':
        self.assertFalse(top_prims & remat_prims)
        self.assertFalse(body_prims & remat_prims)
      else:
        self.assertTrue(body_prims & remat_prims)

  def test_unknown_policy_mode_raises(self):
    with self.assertRaises(ValueError):
      lab.get_remat_policy('bogus')

  def test_measure_grad_temp_bytes_full_not_larger_than_none(self):
    k1, k2 = jax.random.split(jax.random.PRNGKey(1))
    x = jax.random.normal(k1, (16, 128), dtype=jnp.float32)
    params = jax.random.normal(k2, (16, 128, 128), dtype=jnp.float32) * 0.1

    def loss_fn(inp, p, mode):
      return jnp.mean(lab.run_scanned_stack(_toy_layer, inp, p, mode) ** 2)

    temp_none = lab.measure_grad_temp_bytes(loss_fn, x, params, 'none')
    temp_full = lab.measure_grad_temp_bytes(loss_fn, x, params, 'full')
    # 16 layers x (16, 128) f32 residuals = 131,072 bytes minimum per saved
    # tensor, rejecting constant/zero stubs and proving full remat saves temp
    # activation memory on CPU.
    self.assertIsInstance(temp_none, int)
    self.assertIsInstance(temp_full, int)
    self.assertGreater(temp_none, 0)
    self.assertGreater(temp_full, 0)
    self.assertGreaterEqual(temp_none, 16 * 16 * 128 * 4)
    self.assertLess(temp_full, temp_none)
    with self.assertRaises(ValueError):
      lab.measure_grad_temp_bytes(loss_fn, x, params, 'bogus')


class RematPolicyStretchTest(unittest.TestCase):
  """After-class stretch: `nested_sqrt_scan`."""

  def test_nested_sqrt_scan_matches_plain_scan_value_and_grad(self):
    k1, k2 = jax.random.split(jax.random.PRNGKey(2))
    x = jax.random.normal(k1, (4, 8), dtype=jnp.float32)
    params = jax.random.normal(k2, (16, 8, 8), dtype=jnp.float32) * 0.2

    v_ref, g_ref = jax.value_and_grad(
        lambda p: jnp.mean(lab.run_scanned_stack(_toy_layer, x, p, 'none') ** 2)
    )(params)
    v_sq, g_sq = jax.value_and_grad(
        lambda p: jnp.mean(lab.nested_sqrt_scan(_toy_layer, x, p) ** 2)
    )(params)
    np.testing.assert_allclose(v_sq, v_ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_sq, g_ref, atol=1e-5, rtol=1e-5)


class GradAccumTest(unittest.TestCase):

  def test_accumulate_grads_matches_full_batch_in_fp32(self):
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(10), 3)
    params = {
        'w': jax.random.normal(k1, (8, 4), dtype=jnp.float32),
        'b': jnp.zeros((4,), dtype=jnp.float32),
    }
    xs = jax.random.normal(k2, (4, 2, 8), dtype=jnp.float32)
    ys = jax.random.normal(k3, (4, 2, 4), dtype=jnp.float32)

    def loss_fn(p, batch):
      pred = batch['x'] @ p['w'] + p['b']
      return jnp.mean((pred - batch['y']) ** 2)

    acc_loss, acc_grads = lab.accumulate_grads(
        loss_fn, params, {'x': xs, 'y': ys}
    )
    full_loss, full_grads = jax.value_and_grad(loss_fn)(
        params, {'x': xs.reshape(8, 8), 'y': ys.reshape(8, 4)}
    )
    self.assertEqual(jnp.float32, acc_loss.dtype)
    np.testing.assert_allclose(acc_loss, full_loss, atol=1e-5, rtol=1e-5)
    for g_a, g_f in zip(
        jax.tree_util.tree_leaves(acc_grads),
        jax.tree_util.tree_leaves(full_grads),
    ):
      self.assertEqual(jnp.float32, g_a.dtype)
      np.testing.assert_allclose(g_a, g_f, atol=1e-5, rtol=1e-5)

  def test_estimate_activation_bytes_7b_numbers(self):
    self.assertEqual(
        146_028_888_064,
        lab.estimate_activation_bytes(
            32, 8, 4096, 4096, 32, use_flash=True, remat_mode='none'
        ),
    )
    self.assertEqual(
        13_153_337_344,
        lab.estimate_activation_bytes(
            32, 8, 4096, 4096, 32, use_flash=True, remat_mode='full'
        ),
    )
    eager = lab.estimate_activation_bytes(
        32, 8, 4096, 4096, 32, use_flash=False, remat_mode='none'
    )
    self.assertGreater(eager, 800_000_000_000)
    with self.assertRaises(ValueError):
      lab.estimate_activation_bytes(1, 1, 8, 8, 1, remat_mode='bad')

  def test_plan_microbatch_config_7b_oom_and_1b_fits(self):
    self.assertIsNone(
        lab.plan_microbatch_config(
            7_000_000_000, 32, 4096, 32, 8, 4096, 80e9
        )
    )
    plan = lab.plan_microbatch_config(
        1_000_000_000, 16, 2048, 16, 8, 4096, 80e9
    )
    self.assertIsNotNone(plan)
    self.assertEqual('none', plan['remat_mode'])
    self.assertEqual(8, plan['b_micro'])
    self.assertEqual(1, plan['grad_accum_steps'])
    self.assertEqual(52_507_222_016, plan['total_bytes'])


class MixedPrecisionTest(unittest.TestCase):

  def test_bf16_ulp_and_fp16_underflow_contrast(self):
    self.assertEqual(0.0078125, lab.bf16_min_nonzero_step(1.0))
    self.assertEqual(0.015625, lab.bf16_min_nonzero_step(2.0))
    # bf16 swallows 1e-4 at 1.0, while fp16 underflows (1e-4)^2 to zero.
    self.assertEqual(
        jnp.bfloat16(1.0), jnp.bfloat16(1.0) + jnp.bfloat16(1e-4)
    )
    self.assertEqual(0.0, float(jnp.float16(1e-4) ** 2))
    self.assertGreater(float(jnp.bfloat16(1e-4) ** 2), 0.0)

  def test_safe_rmsnorm_and_cross_entropy_f32(self):
    k1, k2 = jax.random.split(jax.random.PRNGKey(20))
    x_bf = (
        jax.random.normal(k1, (2, 8, 16), dtype=jnp.bfloat16)
        * jnp.bfloat16(5.0)
    )
    w_bf = jnp.linspace(0.5, 2.0, 16, dtype=jnp.bfloat16)
    normed = lab.safe_rmsnorm_f32(x_bf, w_bf)
    self.assertEqual(jnp.bfloat16, normed.dtype)
    self.assertEqual(x_bf.shape, normed.shape)
    self.assertTrue(bool(jnp.all(jnp.isfinite(normed))))
    x_f32 = x_bf.astype(jnp.float32)
    w_f32 = w_bf.astype(jnp.float32)
    ref_rms = jnp.sqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + 1e-6)
    ref_normed = ((x_f32 / ref_rms) * w_f32).astype(jnp.bfloat16)
    np.testing.assert_allclose(
        normed.astype(jnp.float32),
        ref_normed.astype(jnp.float32),
        atol=1e-2,
        rtol=1.6e-2,
    )

    logits = jax.random.normal(k2, (2, 8, 32), dtype=jnp.bfloat16)
    targets = jax.random.randint(jax.random.PRNGKey(21), (2, 8), 0, 32)
    loss = lab.safe_cross_entropy_f32(logits, targets)
    self.assertEqual(jnp.float32, loss.dtype)
    self.assertEqual((), loss.shape)
    ref = optax.softmax_cross_entropy_with_integer_labels(
        logits.astype(jnp.float32), targets
    ).mean()
    np.testing.assert_allclose(loss, ref, atol=1e-6, rtol=1e-6)

  def test_make_mixed_precision_step_keeps_fp32_master_and_updates(self):
    @dataclass(frozen=True)
    class TinyCfg:
      vocab_size: int = 16
      d_model: int = 8

    cfg = TinyCfg()
    seen_dtypes = []

    def forward_fn(params, ids, c):
      seen_dtypes.append(params['emb'].dtype)
      h = params['emb'][ids]
      return (h @ params['head'])[..., : c.vocab_size]

    k1, k2 = jax.random.split(jax.random.PRNGKey(22))
    master = {
        'emb': jnp.ones((cfg.vocab_size, cfg.d_model), dtype=jnp.float32)
        + 0.01 * jax.random.normal(k1, (cfg.vocab_size, cfg.d_model)),
        'head': jax.random.normal(k2, (cfg.d_model, cfg.vocab_size)) * 0.5,
    }
    batch = {
        'ids': jnp.array([[0, 1, 2, 3]], dtype=jnp.int32),
        'targets': jnp.array([[1, 2, 3, 4]], dtype=jnp.int32),
    }

    # Tiny SGD step moves fp32 master weights even though bf16 would swamp.
    sgd = optax.sgd(1e-4)
    step_sgd = lab.make_mixed_precision_step(forward_fn, sgd, cfg)
    new_master, new_state, loss = step_sgd(master, sgd.init(master), batch)
    self.assertEqual([jnp.bfloat16], seen_dtypes)
    self.assertEqual(jnp.float32, loss.dtype)
    self.assertFalse(bool(jnp.allclose(new_master['head'], master['head'], atol=0.0)))
    for leaf in jax.tree_util.tree_leaves(new_master):
      self.assertEqual(jnp.float32, leaf.dtype)

    # AdamW moments also remain float32.
    adamw = optax.adamw(3e-4)
    step_adam = lab.make_mixed_precision_step(forward_fn, adamw, cfg)
    new_m2, new_s2, _ = step_adam(master, adamw.init(master), batch)
    for leaf in jax.tree_util.tree_leaves((new_m2, new_s2)):
      if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating):
        self.assertEqual(jnp.float32, leaf.dtype)

  def test_stochastic_round_bf16_unbiased_mean(self):
    # At 1.001, bf16 neighbors are 1.0 and 1.0078125 (p_up = 0.128), so N=10_000
    # has sigma_mean ~= 2.61e-5 (>11 sigma margin for delta=3e-4) while plain
    # .astype(jnp.bfloat16) has bias |1.001 - 1.0| = 1e-3 > 3e-4.
    draws = lab.stochastic_round_bf16(
        jax.random.PRNGKey(23), jnp.full((10_000,), 1.001, dtype=jnp.float32)
    )
    self.assertEqual(jnp.bfloat16, draws.dtype)
    self.assertAlmostEqual(
        1.001, float(jnp.mean(draws.astype(jnp.float32))), delta=3e-4
    )


class Fp8BlockScaleTest(unittest.TestCase):

  def test_quantize_and_dequantize_shapes_and_dtypes(self):
    x = jax.random.normal(jax.random.PRNGKey(30), (256, 256), dtype=jnp.float32)
    q, scales = lab.quantize_fp8_e4m3_blocks(x, block_h=128, block_w=128)
    self.assertEqual(jnp.float8_e4m3fn, q.dtype)
    self.assertEqual((256, 256), q.shape)
    self.assertEqual(jnp.float32, scales.dtype)
    self.assertEqual((2, 2), scales.shape)
    x_hat = lab.dequantize_fp8_e4m3_blocks(q, scales, block_h=128, block_w=128)
    self.assertEqual(jnp.float32, x_hat.dtype)
    self.assertEqual((256, 256), x_hat.shape)

  def test_compare_fp8_scaling_error_extreme_vs_modest_outlier(self):
    base = jax.random.normal(
        jax.random.PRNGKey(31), (1024, 1024), dtype=jnp.float32
    )
    _, scales = lab.quantize_fp8_e4m3_blocks(base, 128, 128)
    self.assertEqual((8, 8), scales.shape)

    extreme = base.at[0, 0].set(1e6)
    res_ext = lab.compare_fp8_scaling_error(
        extreme, block_h=128, block_w=128, exclude_block=(0, 0)
    )
    self.assertGreater(res_ext['per_tensor_rel_err'], 0.9)
    self.assertLess(res_ext['blockwise_rel_err'], 0.05)
    self.assertGreater(
        res_ext['per_tensor_rel_err'] / res_ext['blockwise_rel_err'], 30.0
    )

    modest = base.at[0, 0].set(100.0)
    res_mod = lab.compare_fp8_scaling_error(
        modest, block_h=128, block_w=128, exclude_block=(0, 0)
    )
    ratio = res_mod['per_tensor_rel_err'] / res_mod['blockwise_rel_err']
    self.assertAlmostEqual(1.0, ratio, delta=0.15)


class Fp8BlockScaleStretchTest(unittest.TestCase):
  """After-class stretch: `memory_time_pareto_report`."""

  def test_marks_pareto_optimal_and_dominated_rows(self):
    entries = [
        {'remat_mode': 'none', 'dtype': 'bf16', 'memory_bytes': 200, 'step_time_s': 0.5},
        {'remat_mode': 'full', 'dtype': 'bf16', 'memory_bytes': 100, 'step_time_s': 0.7},
        {'remat_mode': 'none', 'dtype': 'fp32', 'memory_bytes': 300, 'step_time_s': 1.0},
    ]
    md = lab.memory_time_pareto_report(entries)
    rows = [line for line in md.splitlines() if line.startswith('| ')]
    # Header + 3 data rows.
    self.assertEqual(4, len(rows))
    self.assertTrue(rows[1].endswith('| yes |'))
    self.assertTrue(rows[2].endswith('| yes |'))
    self.assertTrue(rows[3].endswith('| no |'))


if __name__ == '__main__':
  unittest.main()
