"""Contracts for the reference lab or, with LAB_STARTER=1, learner code.

The four core classes (`AdamWTest`, `ShampooSoapTest`, `MuonTest`,
`HybridOptimTest`) cover the main functions. The `*StretchTest` classes cover
the after-class functions.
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


def _rot3(i: int, j: int, theta: float) -> jax.Array:
  mat = np.eye(3, dtype=np.float32)
  c, s = math.cos(theta), math.sin(theta)
  mat[i, i] = c
  mat[j, j] = c
  mat[i, j] = -s
  mat[j, i] = s
  return jnp.asarray(mat)


def _sample_l2_tree(key: jax.Array, n_layers: int = 2, d: int = 8, vocab: int = 16):
  keys = jax.random.split(key, 15)
  return {
      'wte': jax.random.normal(keys[0], (vocab, d), jnp.float32),
      'wpe': jax.random.normal(keys[1], (8, d), jnp.float32),
      'blocks': {
          'ln1_g': jnp.ones((n_layers, d), jnp.float32),
          'ln1_b': jnp.zeros((n_layers, d), jnp.float32),
          'wq': jax.random.normal(keys[2], (n_layers, d, d), jnp.float32),
          'wk': jax.random.normal(keys[3], (n_layers, d, d), jnp.float32),
          'wv': jax.random.normal(keys[4], (n_layers, d, d), jnp.float32),
          'wo': jax.random.normal(keys[5], (n_layers, d, d), jnp.float32),
          'ln2_g': jnp.ones((n_layers, d), jnp.float32),
          'ln2_b': jnp.zeros((n_layers, d), jnp.float32),
          'w_up': jax.random.normal(keys[6], (n_layers, d, 2 * d), jnp.float32),
          'w_down': jax.random.normal(keys[7], (n_layers, 2 * d, d), jnp.float32),
      },
      'ln_f_g': jnp.ones((d,), jnp.float32),
      'ln_f_b': jnp.zeros((d,), jnp.float32),
      'lm_head': jax.random.normal(keys[8], (d, vocab), jnp.float32),
  }


class AdamWTest(unittest.TestCase):

  def test_adamw_matches_optax_over_20_steps(self):
    key = jax.random.key(0)
    kp, kg = jax.random.split(key)
    params = {
        'wte': jax.random.normal(kp, (16, 8), jnp.float32),
        'blocks': {
            'wq': jax.random.normal(jax.random.fold_in(kp, 1), (2, 8, 8), jnp.float32),
            'ln1_g': jnp.ones((2, 8), jnp.float32),
        },
        'ln_f_b': jnp.zeros((8,), jnp.float32),
    }
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0, peak_value=1e-2, warmup_steps=5, decay_steps=20, end_value=1e-3
    )
    ours = lab.adamw(
        schedule, b1=0.9, b2=0.95, eps=1e-8, weight_decay=0.1, mask=lab.decay_mask
    )
    ref = optax.adamw(
        schedule, b1=0.9, b2=0.95, eps=1e-8, weight_decay=0.1, mask=lab.decay_mask
    )
    p_our, s_our = params, ours.init(params)
    p_ref, s_ref = params, ref.init(params)

    for step in range(20):
      gk = jax.random.fold_in(kg, step)
      leaves, treedef = jax.tree_util.tree_flatten(params)
      grad_leaves = [
          jax.random.normal(jax.random.fold_in(gk, i), leaf.shape, jnp.float32)
          for i, leaf in enumerate(leaves)
      ]
      grads = jax.tree_util.tree_unflatten(treedef, grad_leaves)
      u_our, s_our = ours.update(grads, s_our, p_our)
      u_ref, s_ref = ref.update(grads, s_ref, p_ref)
      for a, b in zip(
          jax.tree_util.tree_leaves(u_our), jax.tree_util.tree_leaves(u_ref)
      ):
        np.testing.assert_allclose(a, b, atol=1e-6)
      p_our = lab.apply_updates(p_our, u_our)
      p_ref = optax.apply_updates(p_ref, u_ref)

  def test_adamw_zero_grad_decays_only_matrix_keys(self):
    params = {
        'wte': jnp.ones((4, 4), jnp.float32),
        'blocks': {
            'wq': jnp.full((2, 4, 4), 2.0, jnp.float32),
            'ln1_g': jnp.ones((2, 4), jnp.float32),
        },
        'ln_f_b': jnp.full((4,), 0.5, jnp.float32),
    }
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    tx = lab.adamw(0.1, weight_decay=0.1, mask=lab.decay_mask)
    upd, _ = tx.update(zeros, tx.init(params), params)
    updated = lab.apply_updates(params, upd)
    np.testing.assert_allclose(updated['blocks']['wq'], 2.0 * (1.0 - 0.01), atol=1e-6)
    np.testing.assert_allclose(updated['blocks']['ln1_g'], params['blocks']['ln1_g'], atol=1e-6)
    np.testing.assert_allclose(updated['wte'], params['wte'], atol=1e-6)
    np.testing.assert_allclose(updated['ln_f_b'], params['ln_f_b'], atol=1e-6)

  def test_sgd_momentum_matches_optax(self):
    params = {'w': jnp.ones((3, 3), jnp.float32)}
    for nesterov in (False, True):
      ours = lab.sgd_momentum(0.05, beta=0.9, nesterov=nesterov)
      ref = optax.sgd(0.05, momentum=0.9, nesterov=nesterov)
      s_our, s_ref = ours.init(params), ref.init(params)
      for step in range(5):
        g = {'w': jax.random.normal(jax.random.key(step), (3, 3), jnp.float32)}
        u_our, s_our = ours.update(g, s_our, params)
        u_ref, s_ref = ref.update(g, s_ref, params)
        np.testing.assert_allclose(u_our['w'], u_ref['w'], atol=1e-6)

  def test_chain_transforms_and_dtype_preservation(self):
    scale2 = lab.Transform(
        init=lambda p: (),
        update=lambda g, s, p=None: (jax.tree_util.tree_map(lambda x: 2.0 * x, g), s),
    )
    chained = lab.chain_transforms(scale2, lab.sgd_momentum(0.1, beta=0.0))
    params = {'w': jnp.ones((2, 2), dtype=jnp.bfloat16)}
    grads = {'w': jnp.ones((2, 2), dtype=jnp.bfloat16)}
    st = chained.init(params)
    upd, _ = chained.update(grads, st, params)
    np.testing.assert_allclose(
        upd['w'].astype(jnp.float32), jnp.full((2, 2), -0.2), atol=1e-2
    )
    adam_tx = lab.adamw(0.01, mask=lab.decay_mask)
    adam_st = adam_tx.init(params)
    for leaf in jax.tree_util.tree_leaves(adam_st):
      if leaf.ndim > 0:
        self.assertEqual(jnp.float32, leaf.dtype)
    new_p = lab.apply_updates(params, upd)
    self.assertEqual(jnp.bfloat16, new_p['w'].dtype)


class AdamWStretchTest(unittest.TestCase):
  """After-class stretch: `compare_l2_vs_decoupled_decay`."""

  def test_adamw_decays_uniformly_while_coupled_l2_skews(self):
    res = lab.compare_l2_vs_decoupled_decay(lr=1e-2, wd=0.5, steps=20)
    tw, tl2 = res['adamw'], res['adam_l2']
    self.assertEqual((21, 2), tw.shape)
    self.assertEqual((21, 2), tl2.shape)
    self.assertLess(abs(float(tw[-1, 0] - tw[-1, 1])), 1e-3)
    self.assertLess(float(tw[-1, 0]), 0.95)
    # Coupled L2 barely decays the large-gradient coordinate (0) vs (1).
    self.assertGreater(float(tl2[-1, 0] - tl2[-1, 1]), 0.05)


class ShampooSoapTest(unittest.TestCase):

  def test_matrix_inv_fourth_root(self):
    b = jax.random.normal(jax.random.key(10), (8, 8), jnp.float32)
    a = b @ b.T + jnp.eye(8, dtype=jnp.float32)
    r = lab.matrix_inv_fourth_root(a)
    r4 = r @ r @ r @ r
    np.testing.assert_allclose(r4 @ a, jnp.eye(8), atol=1e-3)

    theta = 0.7
    q = jnp.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=jnp.float32,
    )
    mat = q @ jnp.diag(jnp.array([16.0, 1.0])) @ q.T
    expected = q @ jnp.diag(jnp.array([0.5, 1.0])) @ q.T
    np.testing.assert_allclose(
        lab.matrix_inv_fourth_root(mat, eps=1e-12), expected, atol=1e-4
    )

  def test_shampoo_scale_invariance_and_jit(self):
    noise = jax.random.normal(jax.random.key(11), (8, 8), jnp.float32)
    g = jnp.eye(8, dtype=jnp.float32) + 0.1 * noise
    params = {'w': jnp.zeros((8, 8), jnp.float32)}
    tx = lab.shampoo_2d(0.05, b1=0.0, b2=0.95, eps=1e-12, update_freq=1)
    step_fn = jax.jit(tx.update)
    u1, st1 = step_fn({'w': g}, tx.init(params), params)
    u10, _ = step_fn({'w': 10.0 * g}, tx.init(params), params)
    rel = float(jnp.linalg.norm(u1['w'] - u10['w']) / jnp.linalg.norm(u1['w']))
    self.assertLess(rel, 0.01)
    for leaf in jax.tree_util.tree_leaves(st1):
      if leaf.ndim > 0:
        self.assertEqual(jnp.float32, leaf.dtype)

  def test_soap_identity_basis_matches_adamw_and_jits(self):
    params = {'w': jax.random.normal(jax.random.key(12), (4, 6), jnp.float32)}
    soap = lab.soap_2d(1e-2, b1=0.9, b2=0.95, eps=1e-8, update_freq=0)
    adam = lab.adamw(1e-2, b1=0.9, b2=0.95, eps=1e-8, weight_decay=0.0)
    s_soap, s_adam = soap.init(params), adam.init(params)
    soap_step = jax.jit(soap.update)
    for step in range(5):
      g = {'w': jax.random.normal(jax.random.key(100 + step), (4, 6), jnp.float32)}
      u_s, s_soap = soap_step(g, s_soap, params)
      u_a, s_adam = adam.update(g, s_adam, params)
      np.testing.assert_allclose(u_s['w'], u_a['w'], atol=1e-5)

    # Also verify periodic refresh runs cleanly under jit.
    soap_ref = lab.soap_2d(1e-2, update_freq=2)
    st = soap_ref.init(params)
    g = {'w': jax.random.normal(jax.random.key(200), (4, 6), jnp.float32)}
    u, st = jax.jit(soap_ref.update)(g, st, params)
    self.assertEqual((4, 6), u['w'].shape)
    self.assertTrue(bool(jnp.all(jnp.isfinite(u['w']))))

  def test_shampoo_step1_matches_closed_form(self):
    # On step 1 with G = U diag(s) V^T, Shampoo gives
    # -lr * (1 - b1) * U diag(s / sqrt((1 - b2) * s^2 + eps)) V^T,
    # rejecting scalar-normalized updates like -lr * G / ||G||.
    u = _rot3(0, 1, 0.6) @ _rot3(1, 2, -0.5)
    v = _rot3(0, 2, 0.8) @ _rot3(0, 1, -0.4)
    s = jnp.array([4.0, 1.0, 0.25], dtype=jnp.float32)
    g = u @ jnp.diag(s) @ v.T
    lr, b1, b2, eps = 0.1, 0.2, 0.75, 1e-4
    params = {'w': jnp.zeros((3, 3), dtype=jnp.float32)}
    tx = lab.shampoo_2d(lr, b1=b1, b2=b2, eps=eps, update_freq=1)
    upd, _ = tx.update({'w': g}, tx.init(params), params)
    eff_s = s / jnp.sqrt((1.0 - b2) * jnp.square(s) + eps)
    expected = -lr * (1.0 - b1) * (u @ jnp.diag(eff_s) @ v.T)
    np.testing.assert_allclose(upd['w'], expected, atol=1e-4, rtol=1e-4)

  def test_soap_rotated_basis_refresh_and_moment_transport(self):
    lr, b1, b2, eps = 0.1, 0.9, 0.5, 1e-6
    u1 = _rot3(0, 1, 0.7) @ _rot3(1, 2, 0.5)
    v1 = _rot3(0, 1, -0.6) @ _rot3(1, 2, 0.8)
    u2 = _rot3(0, 1, 1.3) @ _rot3(0, 2, 0.9)
    v2 = _rot3(0, 2, -0.7) @ _rot3(1, 2, 1.1)
    grads_seq = [
        u1 @ jnp.diag(jnp.array([3.0, 1.0, 0.2], jnp.float32)) @ v1.T,
        u1 @ jnp.diag(jnp.array([2.5, -1.2, 0.3], jnp.float32)) @ v1.T,
        u1 @ jnp.diag(jnp.array([2.8, 0.8, -0.4], jnp.float32)) @ v1.T,
        u2 @ jnp.diag(jnp.array([5.0, 2.0, 0.5], jnp.float32)) @ v2.T,
        u2 @ jnp.diag(jnp.array([4.5, -1.8, 0.6], jnp.float32)) @ v2.T,
    ]
    params = {'w': jnp.zeros((3, 3), dtype=jnp.float32)}
    soap = lab.soap_2d(lr, b1=b1, b2=b2, eps=eps, update_freq=2)
    adam = lab.adamw(lr, b1=b1, b2=b2, eps=eps, weight_decay=0.0)
    st_soap, st_adam = soap.init(params), adam.init(params)

    # Step 0 must skip eigenbasis refresh even with update_freq=1.
    soap_f1 = lab.soap_2d(lr, b1=b1, b2=b2, eps=eps, update_freq=1)
    u0_f1, _ = soap_f1.update({'w': grads_seq[0]}, soap_f1.init(params), params)
    u0_adam_check, _ = adam.update({'w': grads_seq[0]}, adam.init(params), params)
    np.testing.assert_allclose(u0_f1['w'], u0_adam_check['w'], atol=1e-5)

    # Inline reference tracking L, R, Q_L, Q_R, m_rot, v_rot with m transport.
    eye3 = jnp.eye(3, dtype=jnp.float32)
    l_ref = jnp.zeros((3, 3), dtype=jnp.float32)
    r_ref = jnp.zeros((3, 3), dtype=jnp.float32)
    ql_ref, qr_ref = eye3, eye3
    m_ref = jnp.zeros((3, 3), dtype=jnp.float32)
    v_ref = jnp.zeros((3, 3), dtype=jnp.float32)

    for step, g in enumerate(grads_seq):
      u_s, st_soap = soap.update({'w': g}, st_soap, params)
      u_a, st_adam = adam.update({'w': g}, st_adam, params)

      l_ref = b2 * l_ref + (1.0 - b2) * (g @ g.T)
      r_ref = b2 * r_ref + (1.0 - b2) * (g.T @ g)
      if step > 0 and step % 2 == 0:
        _, ql_new = jnp.linalg.eigh(0.5 * (l_ref + l_ref.T) + eps * eye3)
        _, qr_new = jnp.linalg.eigh(0.5 * (r_ref + r_ref.T) + eps * eye3)
        m_ref = ql_new.T @ (ql_ref @ m_ref @ qr_ref.T) @ qr_new
        ql_ref, qr_ref = ql_new, qr_new

      t = step + 1
      g_rot = ql_ref.T @ g @ qr_ref
      m_ref = b1 * m_ref + (1.0 - b1) * g_rot
      v_ref = b2 * v_ref + (1.0 - b2) * jnp.square(g_rot)
      bc1 = 1.0 - b1**t
      bc2 = 1.0 - b2**t
      u_ref = -lr * (
          ql_ref @ ((m_ref / bc1) / (jnp.sqrt(v_ref / bc2) + eps)) @ qr_ref.T
      )

      np.testing.assert_allclose(u_s['w'], u_ref, atol=1e-4, rtol=1e-4)
      if step == 0:
        np.testing.assert_allclose(u_s['w'], u_a['w'], atol=1e-5)
      if step in (2, 4):
        # Rotated SOAP must diverge substantially from axis-aligned plain Adam.
        self.assertGreater(float(jnp.max(jnp.abs(u_s['w'] - u_a['w']))), 1e-2)


class ShampooSoapStretchTest(unittest.TestCase):
  """After-class stretch: `shampoo_state_bytes`."""

  def test_shampoo_state_bytes_counts(self):
    counts = lab.shampoo_state_bytes(4096, 16384)
    expected_fac = 4 * (4096**2 + 16384**2)
    self.assertEqual(expected_fac, counts['factors'])
    self.assertEqual(expected_fac, counts['cached_roots'])
    self.assertEqual(4 * 4096 * 16384, counts['momentum'])
    with self.assertRaises(ValueError):
      lab.shampoo_state_bytes(0, 8)


class MuonTest(unittest.TestCase):

  def test_exact_polar_factor_is_semi_orthogonal(self):
    g_wide = jax.random.normal(jax.random.key(20), (32, 128), jnp.float32)
    o = lab.exact_polar_factor(g_wide)
    self.assertEqual((32, 128), o.shape)
    np.testing.assert_allclose(o @ o.T, jnp.eye(32), atol=1e-5)

  def test_newton_schulz_5_shapes_and_spectrum(self):
    key = jax.random.key(21)
    for shape in ((64, 256), (256, 64)):
      g = jax.random.normal(key, shape, jnp.float32)
      out = lab.newton_schulz_5(g)
      self.assertEqual(shape, out.shape)
      sv = jnp.linalg.svd(out.astype(jnp.float32), compute_uv=False)
      self.assertEqual((64,), sv.shape)
      self.assertGreater(float(jnp.min(sv)), 0.6)
      self.assertLess(float(jnp.max(sv)), 1.25)

  def test_muon_2d_state_aspect_and_stacked_leaves(self):
    lr = 0.02
    tx = lab.muon_2d(lr, weight_decay=0.0, scale_by_aspect=True)
    wide = jax.random.normal(jax.random.key(22), (32, 128), jnp.float32)
    tall = jax.random.normal(jax.random.key(23), (128, 32), jnp.float32)
    params = {'wide': jnp.zeros_like(wide), 'tall': jnp.zeros_like(tall)}
    state = tx.init(params)

    non_scalar = [x for x in jax.tree_util.tree_leaves(state) if x.ndim > 0]
    self.assertEqual(2, len(non_scalar))
    for buf in non_scalar:
      self.assertEqual(jnp.float32, buf.dtype)
    total_buf_bytes = sum(int(x.size) * x.dtype.itemsize for x in non_scalar)
    self.assertEqual(4 * (32 * 128 * 2), total_buf_bytes)

    upd, _ = tx.update({'wide': wide, 'tall': tall}, state, params)
    sv_wide = jnp.linalg.svd(upd['wide'].astype(jnp.float32), compute_uv=False)
    sv_tall = jnp.linalg.svd(upd['tall'].astype(jnp.float32), compute_uv=False)
    # Wide (d_in=32, d_out=128) gets aspect factor sqrt(4) = 2; tall gets 1.
    self.assertGreater(float(jnp.min(sv_wide)), 0.6 * 2.0 * lr)
    self.assertLess(float(jnp.max(sv_wide)), 1.25 * 2.0 * lr)
    self.assertGreater(float(jnp.min(sv_tall)), 0.6 * lr)
    self.assertLess(float(jnp.max(sv_tall)), 1.25 * lr)

    # Stacked (3, 16, 64) matches three independent (16, 64) calls.
    stacked_g = jax.random.normal(jax.random.key(24), (3, 16, 64), jnp.float32)
    stacked_p = jnp.zeros_like(stacked_g)
    stacked_u, _ = tx.update(stacked_g, tx.init(stacked_p), stacked_p)
    for i in range(3):
      single_u, _ = tx.update(
          stacked_g[i], tx.init(stacked_p[i]), stacked_p[i]
      )
      np.testing.assert_allclose(stacked_u[i], single_u, atol=1e-5)

  def test_muon_2d_two_step_matches_polar_and_exercises_momentum_wd(self):
    lr, beta, wd = 0.05, 0.5, 0.25
    shape = (8, 16)
    aspect = math.sqrt(shape[1] / shape[0])
    kp, kg0, kg1 = jax.random.split(jax.random.key(25), 3)
    p0 = jax.random.normal(kp, shape, jnp.float32)
    g0 = jax.random.normal(kg0, shape, jnp.float32) * 4.0
    g1 = jax.random.normal(kg1, shape, jnp.float32)

    m2 = beta * g0 + g1
    b2_nest = g1 + beta * m2
    b2_nonest = m2
    polar_nest = lab.exact_polar_factor(b2_nest)
    polar_nonest = lab.exact_polar_factor(b2_nonest)
    polar_g1 = lab.exact_polar_factor(g1)

    def cos_sim(a: jax.Array, b: jax.Array) -> float:
      return float(jnp.sum(a * b) / (jnp.linalg.norm(a) * jnp.linalg.norm(b)))

    for nesterov in (True, False):
      tx = lab.muon_2d(
          lr,
          beta=beta,
          nesterov=nesterov,
          ns_steps=5,
          weight_decay=wd,
          scale_by_aspect=True,
      )
      st0 = tx.init(p0)
      u1, st1 = tx.update(g0, st0, p0)
      p1 = lab.apply_updates(p0, u1)
      u2, _ = tx.update(g1, st1, p1)

      b2 = b2_nest if nesterov else b2_nonest
      ref_u2 = -lr * (
          aspect * lab.newton_schulz_5(b2, steps=5).astype(jnp.float32)
          + wd * p1
      )
      np.testing.assert_allclose(u2, ref_u2, atol=1e-5)

      # Verify orthogonal step aligns with exact_polar_factor(b2) and
      # distinguishes Nesterov vs non-Nesterov vs zero-momentum.
      orth_got = -(u2 + lr * wd * p1) / (lr * aspect)
      polar_target = polar_nest if nesterov else polar_nonest
      polar_other = polar_nonest if nesterov else polar_nest
      sim_target = cos_sim(orth_got, polar_target)
      sim_other = cos_sim(orth_got, polar_other)
      sim_g1 = cos_sim(orth_got, polar_g1)
      rel_err = float(
          jnp.linalg.norm(orth_got - polar_target)
          / jnp.linalg.norm(polar_target)
      )
      self.assertGreater(sim_target, 0.95)
      self.assertLess(rel_err, 0.25)
      self.assertGreater(sim_target, sim_other + 0.03)
      self.assertGreater(sim_target, sim_g1 + 0.05)

      # Verify decoupled weight decay contribution on step 2.
      tx_nowd = lab.muon_2d(
          lr,
          beta=beta,
          nesterov=nesterov,
          ns_steps=5,
          weight_decay=0.0,
          scale_by_aspect=True,
      )
      u2_nowd, _ = tx_nowd.update(g1, st1, p1)
      np.testing.assert_allclose(u2 - u2_nowd, -lr * wd * p1, atol=1e-5)


class MuonStretchTest(unittest.TestCase):
  """After-class stretch: `cubic_vs_quintic_spectrum`."""

  def test_quintic_lifts_small_singular_values_faster_than_cubic(self):
    sv = jnp.geomspace(1.0, 0.01, 16, dtype=jnp.float32)
    g = jnp.diag(sv)
    spec = lab.cubic_vs_quintic_spectrum(g, steps=5)
    self.assertEqual({'cubic', 'quintic'}, set(spec.keys()))
    self.assertGreater(float(jnp.min(spec['quintic'])), float(jnp.min(spec['cubic'])))


class HybridOptimTest(unittest.TestCase):

  def test_partition_param_labels_on_stacked_tree(self):
    params = _sample_l2_tree(jax.random.key(30), n_layers=2, d=8, vocab=16)
    labels = lab.partition_param_labels(params)
    expected_muon = {'wq', 'wk', 'wv', 'wo', 'w_up', 'w_down'}
    for k in expected_muon:
      self.assertEqual('muon', labels['blocks'][k])
    for k in ('ln1_g', 'ln1_b', 'ln2_g', 'ln2_b'):
      self.assertEqual('adamw', labels['blocks'][k])
    for k in ('wte', 'wpe', 'ln_f_g', 'ln_f_b', 'lm_head'):
      self.assertEqual('adamw', labels[k])

  def test_wsd_schedule_boundaries(self):
    fn = jax.jit(lambda s: lab.wsd_schedule(s, 1e-3, 100, 800, 100, min_lr=0.0))
    expected = {
        0: 0.0,
        50: 5e-4,
        100: 1e-3,
        900: 1e-3,
        950: 5e-4,
        1000: 0.0,
        5000: 0.0,
    }
    for step, val in expected.items():
      self.assertAlmostEqual(val, float(fn(step)), places=8)

  def test_make_hybrid_muon_adamw_state_and_jit_step(self):
    params = _sample_l2_tree(jax.random.key(31), n_layers=2, d=8, vocab=16)
    tx = lab.make_hybrid_muon_adamw(0.02, 3e-4, weight_decay=0.1)
    state = tx.init(params)
    muon_bufs = [
        x
        for x in jax.tree_util.tree_leaves(state.inner_states['muon'])
        if isinstance(x, jax.Array) and x.ndim > 0
    ]
    adamw_bufs = [
        x
        for x in jax.tree_util.tree_leaves(state.inner_states['adamw'])
        if isinstance(x, jax.Array) and x.ndim > 0
    ]
    self.assertEqual(6, len(muon_bufs))
    self.assertEqual(18, len(adamw_bufs))

    grads = jax.tree_util.tree_map(jnp.ones_like, params)
    upd, _ = jax.jit(tx.update)(grads, state, params)
    self.assertEqual(
        jax.tree_util.tree_structure(params), jax.tree_util.tree_structure(upd)
    )
    for p, u in zip(
        jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(upd)
    ):
      self.assertEqual(p.shape, u.shape)
      self.assertTrue(bool(jnp.all(jnp.isfinite(u))))


class HybridOptimStretchTest(unittest.TestCase):
  """After-class stretch: `benchmark_optimizers`."""

  def test_benchmark_optimizers_reports_metrics_and_state_bytes(self):
    report = lab.benchmark_optimizers(steps=5, seed=0)
    self.assertEqual({'adamw', 'shampoo', 'hybrid_muon'}, set(report.keys()))
    for name in ('adamw', 'shampoo', 'hybrid_muon'):
      entry = report[name]
      self.assertEqual(5, len(entry['losses']))
      self.assertEqual(5, len(entry['times_s']))
      self.assertTrue(all(math.isfinite(v) for v in entry['losses']))
      self.assertGreater(entry['state_bytes'], 0)
    self.assertLess(
        report['hybrid_muon']['state_bytes'], report['adamw']['state_bytes']
    )


if __name__ == '__main__':
  unittest.main()
