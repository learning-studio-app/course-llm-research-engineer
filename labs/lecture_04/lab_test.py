"""Contracts for the reference lab or, with LAB_STARTER=1, learner code.

The four core classes (`BasicVjpTest`, `NonlinearVjpTest`,
`AttentionAndBlockVjpTest`, `AuditTest`) cover the in-class functions. The
`*StretchTest` classes cover the after-class functions, so a core class can
pass before the stretch work is done.
"""

import importlib
import math
import os
import unittest

import jax
import jax.numpy as jnp
from jax import test_util
import numpy as np

# Support both an installed package and a standalone copy of this directory.
_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
lab = importlib.import_module(
    f'{__package__}.{_MODULE}' if __package__ else _MODULE
)


def _tiny_cfg(tie_weights: bool = True, n_layers: int = 2) -> object:
  return lab.TransformerConfig(
      vocab_size=32,
      max_seq_len=16,
      n_layers=n_layers,
      d_model=16,
      n_heads=2,
      d_ff=64,
      tie_weights=tie_weights,
      eps=1e-5,
  )


def _ref_ce(logits: jax.Array, targets: jax.Array) -> jax.Array:
  log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
  return -jnp.mean(
      jnp.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
  )


class BasicVjpTest(unittest.TestCase):

  def test_my_matmul_batched_grad_and_check_grads(self):
    self.assertIsInstance(lab.my_matmul, jax.custom_vjp)
    k_x, k_w, k_u = jax.random.split(jax.random.key(0), 3)
    x = jax.random.normal(k_x, (2, 3, 4))
    w = jax.random.normal(k_w, (4, 5))
    u = jax.random.normal(k_u, (2, 3, 5))

    dx, dw = jax.grad(lambda a, b: jnp.sum(lab.my_matmul(a, b) * u), (0, 1))(
        x, w
    )
    rx, rw = jax.grad(lambda a, b: jnp.sum((a @ b) * u), (0, 1))(x, w)
    np.testing.assert_allclose(dx, rx, atol=1e-5)
    np.testing.assert_allclose(dw, rw, atol=1e-5)
    test_util.check_grads(
        lab.my_matmul, (x, w), order=1, modes=['rev'], eps=1e-3, atol=5e-3, rtol=5e-3
    )

  def test_my_embedding_accumulates_duplicate_ids(self):
    self.assertIsInstance(lab.my_embedding, jax.custom_vjp)
    k_w, k_u = jax.random.split(jax.random.key(1))
    wte = jax.random.normal(k_w, (10, 4))
    ids = jnp.array([3, 3, 7], dtype=jnp.int32)
    dy = jax.random.normal(k_u, (3, 4))

    out, pullback = jax.vjp(lambda w: lab.my_embedding(w, ids), wte)
    np.testing.assert_allclose(out, wte[ids], atol=1e-6)
    (dwte,) = pullback(dy)
    np.testing.assert_allclose(dwte[3], dy[0] + dy[1], atol=1e-6)
    np.testing.assert_allclose(dwte[7], dy[2], atol=1e-6)
    np.testing.assert_allclose(dwte[0], jnp.zeros(4), atol=1e-6)

    ref_dwte = jax.grad(lambda w: jnp.sum(w[ids] * dy))(wte)
    np.testing.assert_allclose(dwte, ref_dwte, atol=1e-5)
    test_util.check_grads(
        lambda w: lab.my_embedding(w, ids),
        (wte,),
        order=1,
        modes=['rev'],
        eps=1e-3,
        atol=5e-3,
        rtol=5e-3,
    )

  def test_fused_softmax_ce_grad_stability_and_check_grads(self):
    self.assertIsInstance(lab.fused_softmax_cross_entropy, jax.custom_vjp)
    k_z, k_y = jax.random.split(jax.random.key(2))
    logits = jax.random.normal(k_z, (2, 4, 11))
    targets = jax.random.randint(k_y, (2, 4), 0, 11, dtype=jnp.int32)

    val, grad = jax.value_and_grad(lab.fused_softmax_cross_entropy)(
        logits, targets
    )
    r_val, r_grad = jax.value_and_grad(_ref_ce)(logits, targets)
    np.testing.assert_allclose(val, r_val, atol=1e-5)
    np.testing.assert_allclose(grad, r_grad, atol=1e-5)

    # Adding +1e4 to one logit must stay finite and match reference grad.
    big = logits.at[0, 0, 0].add(1e4)
    g_big = jax.grad(lab.fused_softmax_cross_entropy)(big, targets)
    rg_big = jax.grad(_ref_ce)(big, targets)
    self.assertTrue(bool(jnp.all(jnp.isfinite(g_big))))
    np.testing.assert_allclose(g_big, rg_big, atol=1e-5)

    test_util.check_grads(
        lambda z: lab.fused_softmax_cross_entropy(z, targets),
        (logits,),
        order=1,
        modes=['rev'],
        eps=1e-3,
        atol=5e-3,
        rtol=5e-3,
    )

    # bfloat16 logits must produce a float32 loss and bfloat16 cotangent.
    logits_bf16 = logits.astype(jnp.bfloat16)
    val_bf, grad_bf = jax.value_and_grad(lab.fused_softmax_cross_entropy)(
        logits_bf16, targets
    )
    r_val_bf, r_grad_bf = jax.value_and_grad(_ref_ce)(logits_bf16, targets)
    self.assertEqual(jnp.float32, val_bf.dtype)
    self.assertEqual(jnp.bfloat16, grad_bf.dtype)
    np.testing.assert_allclose(val_bf, r_val_bf, atol=1e-4)
    np.testing.assert_allclose(
        grad_bf.astype(jnp.float32),
        r_grad_bf.astype(jnp.float32),
        atol=1e-2,
        rtol=1e-2,
    )


class BasicVjpStretchTest(unittest.TestCase):
  """After-class stretch: `masked_fused_cross_entropy`."""

  def test_masked_ce_zeros_masked_rows_and_handles_all_false(self):
    self.assertIsInstance(lab.masked_fused_cross_entropy, jax.custom_vjp)
    logits = jax.random.normal(jax.random.key(3), (2, 3, 7))
    targets = jnp.array([[0, 1, 2], [3, 4, 5]], dtype=jnp.int32)
    mask = jnp.array([[True, False, True], [False, True, False]])

    def ref(z):
      lp = jax.nn.log_softmax(z, axis=-1)
      nll = -jnp.take_along_axis(lp, targets[..., None], axis=-1)[..., 0]
      w = mask.astype(jnp.float32)
      return jnp.sum(nll * w) / jnp.maximum(jnp.sum(w), 1.0)

    val, grad = jax.value_and_grad(lab.masked_fused_cross_entropy)(
        logits, targets, mask
    )
    r_val, r_grad = jax.value_and_grad(ref)(logits)
    np.testing.assert_allclose(val, r_val, atol=1e-5)
    np.testing.assert_allclose(grad, r_grad, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(grad)[~np.asarray(mask)], 0.0)

    z_val, z_grad = jax.value_and_grad(lab.masked_fused_cross_entropy)(
        logits, targets, jnp.zeros_like(mask)
    )
    self.assertEqual(0.0, float(z_val))
    np.testing.assert_array_equal(np.asarray(z_grad), 0.0)

    logits_bf16 = logits.astype(jnp.bfloat16)
    bf_val, bf_grad = jax.value_and_grad(lab.masked_fused_cross_entropy)(
        logits_bf16, targets, mask
    )
    self.assertEqual(jnp.float32, bf_val.dtype)
    self.assertEqual(jnp.bfloat16, bf_grad.dtype)
    np.testing.assert_array_equal(np.asarray(bf_grad)[~np.asarray(mask)], 0.0)


class NonlinearVjpTest(unittest.TestCase):

  def test_my_softmax_grad_and_row_sum_zero_invariant(self):
    self.assertIsInstance(lab.my_softmax, jax.custom_vjp)
    for shape in ((5, 7), (2, 5, 7)):
      k_s, k_dp = jax.random.split(jax.random.key(10 + len(shape)))
      s = jax.random.normal(k_s, shape)
      dp = jax.random.normal(k_dp, shape)
      out, pullback = jax.vjp(lab.my_softmax, s)
      (ds,) = pullback(dp)
      ref_ds = jax.grad(lambda z: jnp.sum(jax.nn.softmax(z, axis=-1) * dp))(s)
      np.testing.assert_allclose(out, jax.nn.softmax(s, axis=-1), atol=1e-6)
      np.testing.assert_allclose(ds, ref_ds, atol=1e-5)
      self.assertLess(float(jnp.max(jnp.abs(jnp.sum(ds, axis=-1)))), 1e-5)

    s_small = jax.random.normal(jax.random.key(15), (3, 4))
    test_util.check_grads(
        lab.my_softmax,
        (s_small,),
        order=1,
        modes=['rev'],
        eps=1e-3,
        atol=5e-3,
        rtol=5e-3,
    )

  def test_my_layer_norm_grad_and_invariants(self):
    self.assertIsInstance(lab.my_layer_norm, jax.custom_vjp)
    for shape in ((5, 8), (2, 5, 8)):
      k_x, k_g, k_b, k_dy = jax.random.split(jax.random.key(20 + len(shape)), 4)
      x = jax.random.normal(k_x, shape)
      gamma = jax.random.normal(k_g, (shape[-1],))
      beta = jax.random.normal(k_b, (shape[-1],))
      dy = jax.random.normal(k_dy, shape)

      grads = jax.grad(
          lambda a, g, b: jnp.sum(lab.my_layer_norm(a, g, b, eps=1e-5) * dy),
          (0, 1, 2),
      )(x, gamma, beta)
      ref = jax.grad(
          lambda a, g, b: jnp.sum(
              lab.reference_layer_norm(a, g, b, eps=1e-5) * dy
          ),
          (0, 1, 2),
      )(x, gamma, beta)
      for a, b in zip(grads, ref):
        np.testing.assert_allclose(a, b, atol=1e-5)

      dx = grads[0]
      self.assertLess(float(jnp.max(jnp.abs(jnp.mean(dx, axis=-1)))), 1e-5)

    # Check exact shift and scale invariance with tiny eps.
    x = jax.random.normal(jax.random.key(25), (4, 16))
    gamma = jnp.ones((16,))
    beta = jnp.zeros((16,))
    dy = jax.random.normal(jax.random.key(26), (4, 16))
    x_hat = lab.reference_layer_norm(x, gamma, beta, eps=1e-7)
    dx = jax.grad(lambda a: jnp.sum(lab.my_layer_norm(a, gamma, beta, 1e-7) * dy))(x)
    self.assertLess(float(jnp.max(jnp.abs(jnp.mean(dx, axis=-1)))), 1e-5)
    self.assertLess(float(jnp.max(jnp.abs(jnp.mean(dx * x_hat, axis=-1)))), 1e-5)

    test_util.check_grads(
        lambda a, g, b: lab.my_layer_norm(a, g, b, 1e-4),
        (x[:2, :4], gamma[:4], beta[:4]),
        order=1,
        modes=['rev'],
        eps=1e-3,
        atol=5e-3,
        rtol=5e-3,
    )

  def test_my_gelu_grad_and_check_grads(self):
    self.assertIsInstance(lab.my_gelu, jax.custom_vjp)
    k_x, k_dy = jax.random.split(jax.random.key(30))
    x = jax.random.normal(k_x, (3, 7))
    dy = jax.random.normal(k_dy, (3, 7))
    np.testing.assert_allclose(
        lab.my_gelu(x), jax.nn.gelu(x, approximate=False), atol=1e-6
    )
    dx = jax.grad(lambda a: jnp.sum(lab.my_gelu(a) * dy))(x)
    ref = jax.grad(
        lambda a: jnp.sum(jax.nn.gelu(a, approximate=False) * dy)
    )(x)
    np.testing.assert_allclose(dx, ref, atol=1e-5)
    test_util.check_grads(
        lab.my_gelu, (x,), order=1, modes=['rev'], eps=1e-3, atol=5e-3, rtol=5e-3
    )


class NonlinearVjpStretchTest(unittest.TestCase):
  """After-class stretch: `my_rmsnorm`."""

  def test_my_rmsnorm_matches_jax_grad(self):
    self.assertIsInstance(lab.my_rmsnorm, jax.custom_vjp)
    k_x, k_g, k_dy = jax.random.split(jax.random.key(35), 3)
    x = jax.random.normal(k_x, (2, 4, 6))
    gamma = jax.random.normal(k_g, (6,))
    dy = jax.random.normal(k_dy, (2, 4, 6))

    def ref_rms(a, g, eps=1e-6):
      return g * a * jax.lax.rsqrt(jnp.mean(a**2, axis=-1, keepdims=True) + eps)

    dx, dg = jax.grad(lambda a, g: jnp.sum(lab.my_rmsnorm(a, g) * dy), (0, 1))(
        x, gamma
    )
    rx, rg = jax.grad(lambda a, g: jnp.sum(ref_rms(a, g) * dy), (0, 1))(
        x, gamma
    )
    np.testing.assert_allclose(dx, rx, atol=1e-5)
    np.testing.assert_allclose(dg, rg, atol=1e-5)
    test_util.check_grads(
        lambda a, g: lab.my_rmsnorm(a, g, eps=1e-4),
        (x[0, :2, :4], gamma[:4]),
        order=1,
        modes=['rev'],
        eps=1e-3,
        atol=5e-3,
        rtol=5e-3,
    )


class AttentionAndBlockVjpTest(unittest.TestCase):

  def test_causal_sdpa_grad_and_residuals_exclude_scores(self):
    k_q, k_k, k_v, k_do = jax.random.split(jax.random.key(40), 4)
    h, t, d_h = 2, 8, 4
    q = jax.random.normal(k_q, (h, t, d_h))
    k = jax.random.normal(k_k, (h, t, d_h))
    v = jax.random.normal(k_v, (h, t, d_h))
    do = jax.random.normal(k_do, (h, t, d_h))

    def ref_sdpa(qq, kk, vv):
      mask = jnp.tril(jnp.ones((t, t), dtype=jnp.bool_))
      s = jnp.einsum('htd,hsd->hts', qq, kk) / math.sqrt(d_h)
      p = jax.nn.softmax(jnp.where(mask[None], s, -jnp.inf), axis=-1)
      return jnp.einsum('hts,hsd->htd', p, vv)

    out, grads = jax.value_and_grad(
        lambda qq, kk, vv: jnp.sum(lab.causal_sdpa(qq, kk, vv) * do), (0, 1, 2)
    )(q, k, v)
    r_out, r_grads = jax.value_and_grad(
        lambda qq, kk, vv: jnp.sum(ref_sdpa(qq, kk, vv) * do), (0, 1, 2)
    )(q, k, v)
    np.testing.assert_allclose(out, r_out, atol=1e-5)
    for g, rg in zip(grads, r_grads):
      np.testing.assert_allclose(g, rg, atol=1e-5)

    # Verify custom_vjp forward rule saves exactly (q, k, v, p), not s.
    self.assertIsInstance(lab.causal_sdpa, jax.custom_vjp)
    self.assertIsNotNone(lab.causal_sdpa.fwd)
    _, res = lab.causal_sdpa.fwd(q, k, v)
    self.assertEqual(4, len(res))
    self.assertEqual((h, t, d_h), res[0].shape)
    self.assertEqual((h, t, d_h), res[1].shape)
    self.assertEqual((h, t, d_h), res[2].shape)
    self.assertEqual((h, t, t), res[3].shape)
    np.testing.assert_allclose(jnp.sum(res[3], axis=-1), np.ones((h, t)), atol=1e-6)
    upper = ~np.tril(np.ones((t, t), dtype=bool))
    np.testing.assert_array_equal(np.asarray(res[3])[:, upper], 0.0)

  def test_manual_block_and_full_loss_match_reference_tied_and_untied(self):
    for tie in (True, False):
      cfg = _tiny_cfg(tie_weights=tie, n_layers=2)
      k_p, k_x, k_y = jax.random.split(jax.random.key(50 if tie else 51), 3)
      params = lab.init_params(k_p, cfg)
      x = jax.random.randint(k_x, (2, 6), 0, cfg.vocab_size, dtype=jnp.int32)
      y = jax.random.randint(k_y, (2, 6), 0, cfg.vocab_size, dtype=jnp.int32)

      bp0 = jax.tree_util.tree_map(lambda leaf: leaf[0], params['blocks'])
      h_in = jax.random.normal(jax.random.key(52), (6, cfg.d_model))
      mask = lab.causal_mask(6)
      np.testing.assert_allclose(
          lab.manual_transformer_block(bp0, h_in, cfg.n_heads, cfg.eps),
          lab.reference_transformer_block(
              bp0, h_in, cfg.n_heads, cfg.eps, mask
          ),
          atol=1e-5,
      )

      val, grads = jax.value_and_grad(lab.manual_loss_fn)(params, x, y, cfg)
      r_val, r_grads = jax.value_and_grad(lab.reference_loss_fn)(
          params, x, y, cfg
      )
      np.testing.assert_allclose(val, r_val, atol=1e-5)
      for g, rg in zip(
          jax.tree_util.tree_leaves(grads), jax.tree_util.tree_leaves(r_grads)
      ):
        np.testing.assert_allclose(g, rg, atol=1e-5)


class AttentionAndBlockVjpStretchTest(unittest.TestCase):
  """After-class stretch: `verify_flash_rowdot_identity`."""

  def test_rowdot_identity_holds(self):
    k_s, k_v, k_do = jax.random.split(jax.random.key(60), 3)
    p = jax.nn.softmax(jax.random.normal(k_s, (2, 6, 6)), axis=-1)
    v = jax.random.normal(k_v, (2, 6, 4))
    do = jax.random.normal(k_do, (2, 6, 4))
    o = jnp.einsum('hts,hsd->htd', p, v)
    dp = jnp.einsum('htd,hsd->hts', do, v)
    self.assertLess(lab.verify_flash_rowdot_identity(p, dp, o, do), 1e-5)


class AuditTest(unittest.TestCase):

  def test_activation_bytes_gpt2_small_exact(self):
    gpt2_small = lab.TransformerConfig(
        vocab_size=50257,
        max_seq_len=1024,
        n_layers=12,
        d_model=768,
        n_heads=12,
        d_ff=3072,
    )
    mem = lab.activation_bytes(gpt2_small, batch_size=16, seq_len=1024)
    self.assertEqual(4_227_858_432, mem['linear_blocks'])
    self.assertEqual(4_831_838_208, mem['attn_probs'])
    self.assertEqual(786_432, mem['norm_stats'])
    self.assertEqual(1_646_821_376, mem['logits_probs'])
    self.assertEqual(10_707_304_448, mem['total'])

    mem_fp32_logits = lab.activation_bytes(
        gpt2_small, batch_size=16, seq_len=1024, logits_bytes_per_elem=4
    )
    self.assertEqual(2 * mem['logits_probs'], mem_fp32_logits['logits_probs'])
    with self.assertRaises(ValueError):
      lab.activation_bytes(gpt2_small, 0, 1024)

  def test_training_step_flops_ratios_and_breakdown(self):
    cfg = lab.TransformerConfig(
        vocab_size=100, max_seq_len=16, n_layers=2, d_model=16, n_heads=2, d_ff=64
    )
    flops = lab.training_step_flops(cfg, batch_size=4, seq_len=8)
    self.assertEqual(2 * flops['fwd'], flops['bwd'])
    self.assertEqual(3 * flops['fwd'], flops['total'])
    self.assertEqual(
        flops['total'], flops['linear'] + flops['attention'] + flops['unembed']
    )
    self.assertEqual(12 * 2 * 4 * 64 * 16, flops['attention'])
    self.assertEqual(6 * 4 * 8 * 16 * 100, flops['unembed'])

  def test_inspect_compiled_step_scales_with_batch_size(self):
    cfg = _tiny_cfg(n_layers=1)
    params = lab.init_params(jax.random.key(70), cfg)

    def sgd_step(state, x, y):
      loss, grads = jax.value_and_grad(lab.reference_loss_fn)(state, x, y, cfg)
      new_state = jax.tree_util.tree_map(lambda p, g: p - 1e-2 * g, state, grads)
      return new_state, loss

    x4 = jnp.zeros((4, 8), dtype=jnp.int32)
    y4 = jnp.ones((4, 8), dtype=jnp.int32)
    x8 = jnp.zeros((8, 8), dtype=jnp.int32)
    y8 = jnp.ones((8, 8), dtype=jnp.int32)

    s4 = lab.inspect_compiled_step(sgd_step, params, x4, y4)
    s8 = lab.inspect_compiled_step(sgd_step, params, x8, y8)
    expected_keys = {'flops', 'temp_bytes', 'arg_bytes', 'output_bytes'}
    self.assertEqual(expected_keys, set(s4.keys()))
    for v in s4.values():
      self.assertIsInstance(v, (int, float))
      self.assertNotIsInstance(v, bool)
      self.assertGreaterEqual(v, 0)
    self.assertGreater(s8['temp_bytes'], s4['temp_bytes'])
    self.assertGreater(s8['arg_bytes'], s4['arg_bytes'])


class AuditStretchTest(unittest.TestCase):
  """After-class stretch: `format_audit_table`."""

  def test_format_audit_table_markdown_and_ratios(self):
    table = lab.format_audit_table(
        {'flops': 1000, 'temp_bytes': 200},
        {'flops': 1250, 'temp_bytes': 150},
    )
    lines = table.splitlines()
    self.assertEqual(4, len(lines))
    self.assertIn('| --- |', lines[1])
    self.assertIn('flops', lines[2])
    self.assertIn('1.250', lines[2])
    self.assertIn('temp_bytes', lines[3])
    self.assertIn('0.750', lines[3])


if __name__ == '__main__':
  unittest.main()
