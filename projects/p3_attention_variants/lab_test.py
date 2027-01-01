"""Contracts for the reference or, with LAB_STARTER=1, learner code."""

from dataclasses import replace
import importlib
import math
import os
import unittest

import jax
import jax.numpy as jnp
import numpy as np

_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
llm = importlib.import_module(_MODULE)


def _story():
  """Short, regular English: whole words matter, so a bigram is not enough."""
  rng = np.random.default_rng(0)
  who = ['the old sailor', 'a young clerk', 'the quiet baker', 'my tall uncle']
  did = ['mended', 'painted', 'carried', 'counted']
  what = ['the blue boat', 'a brass clock', 'nine loaves', 'the iron key']
  pick = lambda words: words[rng.integers(len(words))]
  return '\n\n'.join(
      ' '.join(f'{pick(who)} {pick(did)} {pick(what)}.' for _ in range(6))
      for _ in range(40))


CFG = llm.ModelConfig(vocab_size=280, max_seq_len=32, n_layers=2, d_model=32,
                      n_heads=4, d_ff=64)
MODERN = llm.modern_config(280, max_seq_len=32, n_layers=2, d_model=32,
                           n_heads=4, d_ff=43)
RUN = llm.RunConfig(steps=200, batch_size=8, seq_len=32, learning_rate=3e-3,
                    warmup_steps=20, eval_every=200)
MIXED = replace(MODERN, layer_pattern=('local', 'global'), window=5,
                gated=True)
HYBRID = replace(MODERN, layer_pattern=('linear', 'global'), gated=True)
IDS = jnp.arange(20)[None] + 97


def _forward(params, ids, cfg):
  """forward under jit: much faster than running it op by op."""
  return jax.jit(llm.forward, static_argnums=2)(params, ids, cfg)


def _tiled(q, k, v, block, window=None):
  """tiled_attention under jit, which compiles its loop once per shape."""
  return jax.jit(llm.tiled_attention, static_argnums=(3, 4))(
      q, k, v, block, window)


def _dense(q, k, v, window=None):
  return jax.jit(llm.grouped_attention, static_argnums=3)(q, k, v, window)


def _qkv(t, n_heads=4, n_kv=2, d=8, batch=2, seed=0):
  # NumPy, because every eager jax operation on a new shape compiles first.
  rng = np.random.default_rng(seed)
  make = lambda h: jnp.asarray(
      rng.standard_normal((batch, h, t, d)), jnp.float32)
  return make(n_heads), make(n_kv), make(n_kv)


def _delta_inputs(t, n_heads=4, n_kv=2, d=6):
  q, k, v = _qkv(t, n_heads, n_kv, d)
  k = np.asarray(k) / np.linalg.norm(k, axis=-1, keepdims=True)
  gates = np.random.default_rng(5).uniform(0.3, 1.0, (2, 2, n_kv, t))
  alpha, beta = jnp.asarray(gates, jnp.float32)
  return q, jnp.asarray(k), v, alpha, beta


def _p2_init(key, cfg):
  """Project 2's init_params for MODERN, copied so this folder stands alone."""
  d, f, n = cfg.d_model, cfg.d_ff, cfg.n_layers
  d_kv = cfg.kv_heads * cfg.head_dim
  k_tok, _, k_blocks = jax.random.split(key, 3)
  small = 0.02 / math.sqrt(2 * n)
  shapes = {
      'wq': ((d, d), 0.02), 'wk': ((d, d_kv), 0.02), 'wv': ((d, d_kv), 0.02),
      'wo': ((d, d), small), 'w_up': ((d, f), 0.02), 'w_down': ((f, d), small),
  }
  blocks = {
      name: jax.random.normal(k, (n, *shape)) * std
      for k, (name, (shape, std)) in zip(
          jax.random.split(k_blocks, len(shapes)), shapes.items())
  }
  blocks['w_gate'] = jax.random.normal(
      jax.random.fold_in(k_blocks, 1), (n, d, f)) * 0.02
  blocks.update(
      ln1_g=jnp.ones((n, d)), ln2_g=jnp.ones((n, d)),
      q_norm_g=jnp.ones((n, cfg.head_dim)),
      k_norm_g=jnp.ones((n, cfg.head_dim)))
  return {'wte': jax.random.normal(k_tok, (cfg.vocab_size, d)) * 0.02,
          'blocks': blocks, 'ln_f_g': jnp.ones(d)}


class TiledTest(unittest.TestCase):

  def test_online_softmax_by_hand(self):
    m = jnp.full((2,), -jnp.inf)
    l, acc = jnp.zeros(2), jnp.zeros((2, 1))
    # Row 1 sees nothing in the first block. Large scores must not overflow.
    first = jnp.array([[1000.0, 1000.0], [-jnp.inf, -jnp.inf]])
    m, l, acc = llm.online_softmax_update(
        m, l, acc, first, jnp.array([[1.0], [3.0]]))
    self.assertTrue(bool(jnp.isfinite(l).all() and jnp.isfinite(acc).all()))
    second = jnp.array([[1000.0 + math.log(2)], [5.0]])
    m, l, acc = llm.online_softmax_update(
        m, l, acc, second, jnp.array([[6.0]]))
    # Row 0: weights 1, 1, 2 on the values 1, 3, 6. Row 1: only the 6.
    np.testing.assert_allclose(acc[:, 0] / l, [4.0, 6.0], rtol=1e-4)
    np.testing.assert_allclose(
        m + jnp.log(l), [1000.0 + math.log(4), 5.0], rtol=1e-6)

  def test_equals_dense_for_any_length_and_block_size(self):
    for t, block in ((7, 3), (5, 16)):
      with self.subTest(t=t, block=block):
        q, k, v = _qkv(t)  # Two query heads per key-value head.
        np.testing.assert_allclose(
            _tiled(q, k, v, block), _dense(q, k, v), atol=1e-5)

  def test_gradients_match_dense(self):
    q, k, v = _qkv(7)

    def grads(attention):
      loss = lambda *a: jnp.sum(jnp.sin(attention(*a)))
      return jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(q, k, v)

    got = grads(lambda *a: llm.tiled_attention(*a, block_size=3))
    for a, b in zip(got, grads(llm.grouped_attention)):
      np.testing.assert_allclose(a, b, atol=1e-5)

  def test_model_gives_the_same_logits(self):
    params = llm.init_params(jax.random.key(0), MODERN)
    tiled = replace(MODERN, attention='tiled', block_size=12)
    np.testing.assert_allclose(_forward(params, IDS, tiled),
                               _forward(params, IDS, MODERN), atol=1e-5)


class RecomputeTest(unittest.TestCase):
  """The stretch part."""

  def test_output_and_gradients_match_dense(self):
    for t, block, window in ((7, 3, None), (9, 4, 3)):
      with self.subTest(t=t, block=block, window=window):
        q, k, v = _qkv(t)

        def run(attention):
          def both(*a):
            out, pull = jax.vjp(attention, *a)
            return (out, *pull(jnp.cos(out)))
          return jax.jit(both)(q, k, v)

        got = run(lambda *a: llm.recompute_attention(*a, block, window))
        want = run(lambda *a: llm.grouped_attention(*a, window=window))
        for a, b in zip(got, want):
          np.testing.assert_allclose(a, b, atol=1e-5)

  def test_needs_far_less_memory_than_autodiff(self):
    q, k, v = jax.eval_shape(lambda: _qkv(128, batch=1))

    def temp(attention):
      loss = lambda *a: jnp.sum(attention(*a, 16, None))
      memory = jax.jit(jax.grad(loss, argnums=(0, 1, 2))).lower(
          q, k, v).compile().memory_analysis()
      return getattr(memory, 'temp_size_in_bytes', None)

    ours = temp(llm.recompute_attention)
    autodiff = temp(llm.tiled_attention)
    if ours is None or autodiff is None:
      self.skipTest('this backend has no memory_analysis')
    self.assertLess(ours, 0.5 * autodiff)


class WindowTest(unittest.TestCase):

  def test_mask_by_hand(self):
    got = llm.window_mask(4, 2)
    np.testing.assert_array_equal(
        got, [[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]])
    self.assertEqual(jnp.bool_, got.dtype)

  def test_tiled_window_equals_dense_window(self):
    q, k, v = _qkv(13)
    for block, window in ((4, 1), (3, 7), (5, 100)):
      with self.subTest(block=block, window=window):
        np.testing.assert_allclose(
            _tiled(q, k, v, block, window), _dense(q, k, v, window),
            atol=1e-5)

  def test_a_token_outside_the_window_has_no_effect(self):
    changed = IDS.at[0, 4].set(3)
    for attention, n_layers in (('dense', 1), ('dense', 2), ('tiled', 2)):
      with self.subTest(attention=attention, n_layers=n_layers):
        cfg = replace(MODERN, layer_pattern=('local',), window=5,
                      n_layers=n_layers, attention=attention, block_size=3)
        params = llm.init_params(jax.random.key(0), cfg)
        a, b = (_forward(params, i, cfg) for i in (IDS, changed))
        # Each layer carries the change at most window - 1 tokens further.
        end = 4 + n_layers * 4 + 1
        np.testing.assert_array_equal(a[0, end:], b[0, end:])
        self.assertGreater(float(jnp.abs(a[0, end - 1] - b[0, end - 1])
                                 .max()), 1e-7)

  def test_a_wide_window_is_global(self):
    params = llm.init_params(jax.random.key(0), MODERN)
    wide = replace(MODERN, layer_pattern=('local', 'global'), window=20)
    np.testing.assert_allclose(_forward(params, IDS, wide),
                               _forward(params, IDS, MODERN), atol=1e-6)
    narrow = replace(wide, window=4)
    self.assertGreater(float(jnp.abs(_forward(params, IDS, narrow)
                                     - _forward(params, IDS, MODERN)).max()),
                       1e-5)

  def test_cache_bytes_by_layout(self):
    # Per token and layer: 2 (k and v) x 2 KV heads x 8 = 32 values.
    base = replace(MODERN, n_layers=6, window=1024)
    every = lambda *pattern: replace(base, layer_pattern=pattern)
    kv = llm.kv_cache_bytes
    self.assertEqual(6 * 32 * 4096 * 4, kv(base, 4096))
    gemma = every(*['local'] * 5, 'global')  # Gemma 3: five to one.
    self.assertEqual((5 * 1024 + 4096) * 32 * 4, kv(gemma, 4096))
    alternating = every('local', 'global')  # gpt-oss.
    self.assertEqual(3 * (1024 + 4096) * 32 * 4, kv(alternating, 4096))
    self.assertEqual(6 * 100 * 32 * 4, kv(gemma, 100))  # Shorter than w.
    self.assertEqual(3 * 2 * (1024 + 4096) * 32 * 2,
                     kv(alternating, 4096, batch=2, bytes_per_value=2))
    cost = llm.predict_cost(alternating, RUN, context=4096)
    self.assertEqual(kv(alternating, 4096), cost['kv_cache_bytes'])
    bf16 = replace(RUN, compute_dtype='bfloat16')
    self.assertEqual(kv(base, 32, bytes_per_value=2),
                     llm.predict_cost(base, bf16)['kv_cache_bytes'])


class GatedTest(unittest.TestCase):

  def test_gate_formula(self):
    x = jnp.array([[[1.0, 2.0]]])
    w = jnp.array([[1.0, 0.0], [0.0, -1.0]])
    got = llm.gated_output(jnp.full((1, 1, 2), 10.0), x, w, jnp.zeros(2))
    sigmoid = lambda a: 1 / (1 + math.exp(-a))
    np.testing.assert_allclose(got, [[[10 * sigmoid(1), 10 * sigmoid(-2)]]],
                               rtol=1e-6)

  def test_starts_almost_ungated(self):
    gate = llm.init_gate(jax.random.key(0), 3, 32)
    self.assertEqual((3, 32, 32), gate['w_ag'].shape)
    self.assertEqual((3, 32), gate['b_ag'].shape)
    x = jax.random.normal(jax.random.key(1), (1, 50, 32))
    ones = jnp.ones((1, 50, 32))
    got = llm.gated_output(ones, x, gate['w_ag'][0], gate['b_ag'][0])
    self.assertGreater(float(got.mean()), 0.95)
    self.assertLess(float(got.max()), 1.0)

  def test_model_only_adds_gates(self):
    gated = replace(MODERN, gated=True)
    params = llm.init_params(jax.random.key(0), gated)
    plain = llm.init_params(jax.random.key(0), MODERN)
    self.assertEqual((2, 32, 32), params['ag']['w_ag'].shape)
    for a, b in zip(jax.tree_util.tree_leaves(plain),
                    jax.tree_util.tree_leaves(
                        {k: v for k, v in params.items() if k != 'ag'})):
      np.testing.assert_array_equal(a, b)
    a = _forward(params, IDS, gated)
    self.assertEqual((1, 20, 280), a.shape)
    b = _forward(params, IDS.at[0, 12].set(3), gated)
    np.testing.assert_allclose(a[:, :12], b[:, :12], atol=1e-6)
    self.assertGreater(float(jnp.abs(a[:, 12:] - b[:, 12:]).max()), 1e-5)
    # A closed gate removes attention: then no token sees an earlier one.
    params['ag']['b_ag'] = jnp.full((2, 32), -50.0)
    a = _forward(params, IDS, gated)
    b = _forward(params, IDS.at[0, 12].set(3), gated)
    np.testing.assert_allclose(a[:, 13:], b[:, 13:], atol=1e-6)


class LinearTest(unittest.TestCase):

  def test_two_tokens_by_hand(self):
    q = jnp.array([[1.0, 0.0], [1.0, 0.0]])[None, None]
    k = q
    v = jnp.array([[2.0, 0.0], [0.0, 4.0]])[None, None]
    alpha = jnp.array([1.0, 0.5])[None, None]
    beta = jnp.array([0.5, 1.0])[None, None]
    out, state = llm.delta_rule_attention(q, k, v, alpha, beta)
    # Token 1 writes half of (2, 0). Token 2 halves that and, with beta 1,
    # replaces what the same key answers by (0, 4).
    np.testing.assert_allclose(out[0, 0], [[1.0, 0.0], [0.0, 4.0]], atol=1e-6)
    np.testing.assert_allclose(state[0, 0], [[0.0, 0.0], [4.0, 0.0]],
                               atol=1e-6)

  def test_recurrence_equals_parallel_form(self):
    for t in (1, 9):
      with self.subTest(t=t):
        inputs = _delta_inputs(t)
        out, _ = jax.jit(llm.delta_rule_attention)(*inputs)
        np.testing.assert_allclose(
            out, jax.jit(llm.delta_rule_parallel)(*inputs), atol=1e-5)

  def test_state_does_not_grow_and_can_be_carried(self):
    inputs = _delta_inputs(12)
    whole, last = llm.delta_rule_attention(*inputs)
    cut = lambda s: [u[:, :, s] for u in inputs]
    first, state = llm.delta_rule_attention(*cut(slice(0, 5)))
    rest, state2 = llm.delta_rule_attention(*cut(slice(5, None)), state=state)
    self.assertEqual((2, 2, 6, 6), state.shape)  # No T in it.
    self.assertEqual(state.shape, last.shape)
    np.testing.assert_allclose(jnp.concatenate([first, rest], 2), whole,
                               atol=1e-5)
    np.testing.assert_allclose(state2, last, atol=1e-5)
    cfg = replace(MODERN, layer_pattern=('linear',))
    for context in (10, 100000):
      self.assertEqual(2 * 2 * 8 * 8 * 4, llm.kv_cache_bytes(cfg, context))

  def test_model_is_causal(self):
    params = llm.init_params(jax.random.key(0), HYBRID)
    self.assertEqual((1, 32, 2), params['gdn']['w_alpha'].shape)
    self.assertEqual((1, 32, 32), params['ag']['w_ag'].shape)
    for cfg in (HYBRID, replace(HYBRID, layer_pattern=('linear',))):
      params = llm.init_params(jax.random.key(0), cfg)
      a = _forward(params, IDS, cfg)
      b = _forward(params, IDS.at[0, 12].set(3), cfg)
      np.testing.assert_allclose(a[:, :12], b[:, :12], atol=1e-6)
      self.assertGreater(float(jnp.abs(a[:, 12:] - b[:, 12:]).max()), 1e-5)

  def test_cost_matches_the_real_state_for_every_layout(self):
    for name, cfg in (('mixed', MIXED), ('hybrid', HYBRID),
                      ('linear', replace(HYBRID, layer_pattern=('linear',)))):
      with self.subTest(name):
        cost = llm.predict_cost(cfg, RUN)
        state = jax.eval_shape(lambda c=cfg: llm.init_state(c, RUN))
        size = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
        self.assertEqual(size, cost['params'])

  def test_mixed_model_trains(self):
    corpus = llm.prepare_corpus(_story(), 280)
    cfg = replace(MODERN, vocab_size=corpus.vocab_size, n_layers=3,
                  layer_pattern=('linear', 'local', 'global'), window=8,
                  gated=True)
    run = replace(RUN, steps=150, eval_every=150)
    _, history = llm.fit(corpus, cfg, run)
    self.assertLess(history[-1]['val_bpb'],
                    0.8 * llm.ngram_baselines(corpus)['bigram'])


class ScaleTest(unittest.TestCase):

  def setUp(self):
    self.params = llm.init_params(jax.random.key(0), HYBRID)
    ids = jax.random.randint(jax.random.key(1), (2, 17), 0, 280)
    self.x, self.y = ids[:, :-1], ids[:, 1:]

  def _grads(self, **kw):
    run = replace(RUN, **kw)
    step = jax.jit(lambda p: llm.loss_and_grad(
        p, self.x, self.y, HYBRID, run))
    return step(self.params)

  def test_defaults_are_project_2(self):
    cfg = MODERN
    old = _p2_init(jax.random.key(3), cfg)
    new = llm.init_params(jax.random.key(3), cfg)
    self.assertEqual(jax.tree_util.tree_structure(old),
                     jax.tree_util.tree_structure(new))
    for a, b in zip(jax.tree_util.tree_leaves(old),
                    jax.tree_util.tree_leaves(new)):
      np.testing.assert_array_equal(a, b)
    run = llm.RunConfig()
    self.assertEqual(('none', 'float32'), (run.remat, run.compute_dtype))
    params = llm.init_params(jax.random.key(0), MODERN)
    want = llm.token_losses(params, self.x, self.y, MODERN).mean()
    loss, _ = llm.loss_and_grad(params, self.x, self.y, MODERN, run)
    np.testing.assert_allclose(loss, want, rtol=1e-6)

  def test_remat_changes_nothing(self):
    loss, grads = self._grads()
    for mode in ('full', 'dots'):
      with self.subTest(mode):
        got_loss, got = self._grads(remat=mode)
        np.testing.assert_allclose(got_loss, loss, rtol=1e-6)
        for a, b in zip(jax.tree_util.tree_leaves(got),
                        jax.tree_util.tree_leaves(grads)):
          np.testing.assert_allclose(a, b, atol=1e-6)
    with self.assertRaises(ValueError):
      llm.remat_layer(lambda x: x, 'half')

  def test_bfloat16_computes_and_float32_learns(self):
    tree = {'a': jnp.ones(2), 'b': jnp.arange(2)}
    got = llm.cast_floating(tree, jnp.bfloat16)
    self.assertEqual(jnp.bfloat16, got['a'].dtype)
    self.assertEqual(tree['b'].dtype, got['b'].dtype)
    loss, grads = self._grads()
    half_loss, half = self._grads(compute_dtype='bfloat16')
    self.assertEqual(jnp.float32, half_loss.dtype)
    for leaf in jax.tree_util.tree_leaves(half):
      self.assertEqual(jnp.float32, leaf.dtype)
    self.assertAlmostEqual(float(loss), float(half_loss), delta=0.02)
    # Close, but not equal: the model really computed in 16 bits.
    wte = np.asarray(grads['wte'])
    self.assertGreater(float(np.abs(wte - half['wte']).max()), 0.0)
    np.testing.assert_allclose(half['wte'], wte, atol=0.05 * np.abs(wte).max())

  def test_remat_lowers_temporary_memory(self):
    cfg = replace(MODERN, max_seq_len=128, n_layers=6, d_model=64, d_ff=256)
    run = replace(RUN, batch_size=8, seq_len=128)
    plain = llm.grad_temp_bytes(cfg, run)
    saved = llm.grad_temp_bytes(cfg, replace(run, remat='full'))
    if plain is None or saved is None:
      self.skipTest('this backend has no memory_analysis')
    self.assertLess(saved, 0.75 * plain)

  def test_training_runs_with_remat_and_bfloat16(self):
    corpus = llm.prepare_corpus(_story(), 280)
    cfg = replace(MODERN, vocab_size=corpus.vocab_size)
    run = replace(RUN, remat='full', compute_dtype='bfloat16')
    state, history = llm.fit(corpus, cfg, run)
    for leaf in jax.tree_util.tree_leaves(state.params):
      self.assertEqual(jnp.float32, leaf.dtype)
    self.assertLess(history[-1]['val_bpb'],
                    0.8 * llm.ngram_baselines(corpus)['bigram'])


if __name__ == '__main__':
  unittest.main()
