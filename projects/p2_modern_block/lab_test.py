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


STORY = _story()


def _forward(params, ids, cfg):
  """forward under jit: much faster than running it op by op."""
  return jax.jit(llm.forward, static_argnums=2)(params, ids, cfg)
CFG = llm.ModelConfig(vocab_size=280, max_seq_len=32, n_layers=2, d_model=32,
                      n_heads=4, d_ff=64)
MODERN = llm.modern_config(280, max_seq_len=32, n_layers=2, d_model=32,
                           n_heads=4, d_ff=43)
RUN = llm.RunConfig(steps=200, batch_size=8, seq_len=32, learning_rate=3e-3,
                    warmup_steps=20, eval_every=200)
# Each new field on its own, then all of them together.
SETTINGS = {
    'baseline': CFG,
    'rmsnorm': replace(CFG, norm='rmsnorm'),
    'rope': replace(CFG, positions='rope'),
    'none': replace(CFG, positions='none'),
    'swiglu': replace(CFG, mlp='swiglu', d_ff=43),
    'gqa': replace(CFG, n_kv_heads=2),
    'one_kv_head': replace(CFG, n_kv_heads=1),
    'qk_norm': replace(CFG, qk_norm=True),
    'modern': MODERN,
}


def _p1_init(key, cfg):
  """Project 1's init_params, copied so that this folder stands alone."""
  d, f, n = cfg.d_model, cfg.d_ff, cfg.n_layers
  k_tok, k_pos, k_blocks = jax.random.split(key, 3)
  small = 0.02 / math.sqrt(2 * n)
  shapes = {
      'wq': ((d, d), 0.02), 'wk': ((d, d), 0.02), 'wv': ((d, d), 0.02),
      'wo': ((d, d), small), 'w_up': ((d, f), 0.02), 'w_down': ((f, d), small),
  }
  blocks = {
      name: jax.random.normal(k, (n, *shape)) * std
      for k, (name, (shape, std)) in zip(
          jax.random.split(k_blocks, len(shapes)), shapes.items())
  }
  for name in ('ln1', 'ln2'):
    blocks[f'{name}_g'] = jnp.ones((n, d))
    blocks[f'{name}_b'] = jnp.zeros((n, d))
  return {
      'wte': jax.random.normal(k_tok, (cfg.vocab_size, d)) * 0.02,
      'wpe': jax.random.normal(k_pos, (cfg.max_seq_len, d)) * 0.02,
      'blocks': blocks,
      'ln_f_g': jnp.ones(d),
      'ln_f_b': jnp.zeros(d),
  }


def _p1_forward(params, ids, cfg):
  """Project 1's forward, with its scan written as a loop."""
  b, t = ids.shape
  d, h = cfg.d_model, cfg.n_heads

  def norm(x, gain, bias):
    mean = jnp.mean(x, -1, keepdims=True)
    var = jnp.mean(jnp.square(x - mean), -1, keepdims=True)
    return gain * (x - mean) * jax.lax.rsqrt(var + cfg.eps) + bias

  x = params['wte'][ids] + params['wpe'][:t]
  for i in range(cfg.n_layers):
    block = {name: w[i] for name, w in params['blocks'].items()}
    y = norm(x, block['ln1_g'], block['ln1_b'])
    q, k, v = ((y @ block[w]).reshape(b, t, h, -1).transpose(0, 2, 1, 3)
               for w in ('wq', 'wk', 'wv'))
    scores = q @ k.swapaxes(-1, -2) / math.sqrt(d // h)
    mask = jnp.tril(jnp.ones((t, t), dtype=bool))
    probs = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
    x = x + (probs @ v).transpose(0, 2, 1, 3).reshape(b, t, d) @ block['wo']
    y = norm(x, block['ln2_g'], block['ln2_b'])
    x = x + jax.nn.gelu(y @ block['w_up'], approximate=False) @ block['w_down']
  return norm(x, params['ln_f_g'], params['ln_f_b']) @ params['wte'].T


class NormAndMlpTest(unittest.TestCase):

  def test_rms_norm_formula(self):
    x = jnp.array([[3.0, -4.0], [0.0, 0.0]])
    gain = jnp.array([1.0, 2.0])
    got = llm.rms_norm(x, gain, eps=1e-12)
    rms = math.sqrt(12.5)  # Of the first row. The mean is not subtracted.
    np.testing.assert_allclose(got[0], [3 / rms, -8 / rms], rtol=1e-6)
    np.testing.assert_array_equal(got[1], [0.0, 0.0])
    # eps is added to the mean square, inside the root.
    np.testing.assert_allclose(
        llm.rms_norm(x[0], jnp.ones(2), eps=12.5), x[0] / 5.0, rtol=1e-6)

  def test_rms_norm_keeps_bfloat16(self):
    x = jnp.full((4, 8), 300.0, jnp.bfloat16)
    got = llm.rms_norm(x, jnp.ones(8, jnp.bfloat16))
    self.assertEqual(jnp.bfloat16, got.dtype)
    np.testing.assert_allclose(got.astype(jnp.float32), 1.0, rtol=1e-2)

  def test_swiglu_by_hand(self):
    x = jnp.array([[2.0]])
    got = llm.swiglu(x, jnp.array([[1.0, 0.0]]), jnp.array([[3.0, 5.0]]),
                     jnp.array([[1.0], [10.0]]))
    silu = lambda a: a / (1.0 + math.exp(-a))
    np.testing.assert_allclose(got, [[silu(2.0) * 6 + silu(0.0) * 100]],
                               rtol=1e-6)


class RopeTest(unittest.TestCase):

  def test_rotation_by_hand(self):
    got = llm.apply_rope(jnp.array([[1.0, 0.0]]), jnp.array([1]))
    np.testing.assert_allclose(got, [[math.cos(1), math.sin(1)]], rtol=1e-6)
    # Pair 1 is (x[1], x[3]) and turns base ** -0.5 = 0.1 radians per step.
    got = llm.apply_rope(
        jnp.array([[0.0, 1.0, 0.0, 0.0]]), jnp.array([2]), base=100.0)
    np.testing.assert_allclose(got, [[0.0, math.cos(0.2), 0.0, math.sin(0.2)]],
                               rtol=1e-6)

  def test_only_relative_positions_matter(self):
    q, k = jax.random.normal(jax.random.key(0), (2, 3, 6, 8))
    pos = jnp.arange(6)
    scores = lambda p: llm.apply_rope(q, p) @ llm.apply_rope(k, p).swapaxes(
        -1, -2)
    np.testing.assert_allclose(scores(pos), scores(pos + 37), atol=1e-4)
    # The rotation does something, and it does not change any length.
    self.assertGreater(float(jnp.abs(scores(pos) - q @ k.swapaxes(-1, -2))
                             .max()), 0.1)
    np.testing.assert_allclose(jnp.linalg.norm(llm.apply_rope(q, pos), axis=-1),
                               jnp.linalg.norm(q, axis=-1), rtol=1e-5)


class AttentionTest(unittest.TestCase):

  def test_zero_queries_average_the_past(self):
    v = jax.random.normal(jax.random.key(0), (1, 2, 5, 3))
    got = llm.grouped_attention(jnp.zeros((1, 4, 5, 3)), v, v)
    mean = jnp.cumsum(v, axis=2) / jnp.arange(1, 6)[:, None]
    # Heads 0 and 1 share the first key-value head, 2 and 3 the second.
    np.testing.assert_allclose(got, mean[:, [0, 0, 1, 1]], atol=1e-6)

  def test_grouped_equals_multi_head_with_copied_keys(self):
    k1, k2, k3 = jax.random.split(jax.random.key(1), 3)
    q = jax.random.normal(k1, (2, 4, 6, 8))
    k = jax.random.normal(k2, (2, 2, 6, 8))
    v = jax.random.normal(k3, (2, 2, 6, 8))
    copy = lambda u: u[:, [0, 0, 1, 1]]
    np.testing.assert_allclose(
        llm.grouped_attention(q, k, v),
        llm.grouped_attention(q, copy(k), copy(v)), atol=1e-6)

  def test_scores_are_scaled_by_root_head_dim(self):
    q = jnp.ones((1, 1, 2, 4))
    k = jnp.stack([jnp.zeros(4), jnp.ones(4)])[None, None]
    v = jnp.array([[0.0], [1.0]])[None, None]
    # The second query scores the two keys 0 and 4 / sqrt(4) = 2.
    got = llm.grouped_attention(q, k, v)
    self.assertAlmostEqual(1 / (1 + math.exp(-2)), float(got[0, 0, 1, 0]),
                           places=5)


class ModelTest(unittest.TestCase):

  def test_defaults_are_project_1_bit_for_bit(self):
    params = llm.init_params(jax.random.key(3), CFG)
    old = _p1_init(jax.random.key(3), CFG)
    self.assertEqual(jax.tree_util.tree_structure(old),
                     jax.tree_util.tree_structure(params))
    for a, b in zip(jax.tree_util.tree_leaves(old),
                    jax.tree_util.tree_leaves(params)):
      np.testing.assert_array_equal(a, b)
    ids = jax.random.randint(jax.random.key(1), (2, 16), 0, CFG.vocab_size)
    for cfg in (CFG, replace(CFG, n_kv_heads=CFG.n_heads)):
      np.testing.assert_allclose(_forward(old, ids, cfg),
                                 jax.jit(_p1_forward, static_argnums=2)(old, ids, CFG),
                                 atol=1e-6)

  def test_parameter_names_and_shapes(self):
    params = llm.init_params(jax.random.key(0), MODERN)
    self.assertEqual({'wte', 'blocks', 'ln_f_g'}, set(params))
    blocks = params['blocks']
    self.assertEqual(
        {'wq', 'wk', 'wv', 'wo', 'w_gate', 'w_up', 'w_down', 'ln1_g', 'ln2_g',
         'q_norm_g', 'k_norm_g'}, set(blocks))
    self.assertEqual((2, 32, 16), blocks['wk'].shape)
    self.assertEqual((2, 32, 43), blocks['w_gate'].shape)
    self.assertEqual((2, 8), blocks['q_norm_g'].shape)

  def test_no_setting_sees_the_future(self):
    ids = jnp.arange(12)[None] + 97
    changed = ids.at[0, 7].set(3)
    for name, cfg in SETTINGS.items():
      with self.subTest(name):
        params = llm.init_params(jax.random.key(0), cfg)
        a, b = (_forward(params, i, cfg) for i in (ids, changed))
        self.assertEqual((1, 12, cfg.vocab_size), a.shape)
        np.testing.assert_allclose(a[:, :7], b[:, :7], atol=1e-6)
        self.assertGreater(float(jnp.abs(a[:, 7:] - b[:, 7:]).max()), 1e-5)

  def test_rope_tells_the_model_the_order(self):
    # One layer: with two, a token already depends on the order before it.
    ids = jnp.array([[11, 22, 33, 44]])
    swapped = jnp.array([[22, 11, 33, 44]])

    def moved(cfg):
      cfg = replace(cfg, n_layers=1)
      params = llm.init_params(jax.random.key(0), cfg)
      a, b = (_forward(params, i, cfg) for i in (ids, swapped))
      return float(jnp.abs(a[0, -1] - b[0, -1]).max())

    self.assertLess(moved(SETTINGS['none']), 1e-6)
    self.assertLess(moved(replace(CFG, positions='rope', use_positions=False)),
                    1e-6)
    self.assertGreater(moved(SETTINGS['rope']), 1e-5)

  def test_qk_norm_ignores_the_size_of_q_and_k(self):
    ids = jnp.arange(8)[None] + 97

    def change(cfg):
      params = llm.init_params(jax.random.key(0), cfg)
      loud = {**params, 'blocks': {**params['blocks']}}
      for name in ('wq', 'wk'):
        loud['blocks'][name] = 100.0 * params['blocks'][name]
      return float(jnp.abs(_forward(loud, ids, cfg)
                           - _forward(params, ids, cfg)).max())

    self.assertLess(change(SETTINGS['qk_norm']), 1e-3)
    self.assertGreater(change(CFG), 1e-2)

  def test_modern_model_beats_the_bigram_baseline(self):
    corpus = llm.prepare_corpus(STORY, 280)
    cfg = replace(MODERN, vocab_size=corpus.vocab_size)
    _, history = llm.fit(corpus, cfg, RUN)
    self.assertLess(history[-1]['val_bpb'],
                    0.8 * llm.ngram_baselines(corpus)['bigram'])


class CostTest(unittest.TestCase):

  def test_matches_the_real_state_for_every_setting(self):
    for name, cfg in SETTINGS.items():
      for optimizer in ('adamw', 'muon'):
        if optimizer == 'muon' and name not in ('baseline', 'modern'):
          continue
        with self.subTest(setting=name, optimizer=optimizer):
          run = replace(RUN, optimizer=optimizer)
          cost = llm.predict_cost(cfg, run)
          state = jax.eval_shape(lambda c=cfg, r=run: llm.init_state(c, r))
          size = lambda tree: sum(
              x.size for x in jax.tree_util.tree_leaves(tree)
              if jnp.issubdtype(x.dtype, jnp.floating))
          self.assertEqual(size(state.params), cost['params'])
          self.assertEqual(4 * size((state.params, state.opt_state)),
                           cost['state_bytes'])

  def test_flops_by_hand(self):
    cfg = llm.modern_config(10, max_seq_len=3, n_layers=1, d_model=4,
                            n_heads=2, d_ff=8)
    run = llm.RunConfig(batch_size=2, seq_len=3)
    # q and o 384, k and v 192, attention 288, SwiGLU 1152, unembedding 480.
    self.assertEqual(3 * 2496, llm.predict_cost(cfg, run)['step_flops'])

  def test_swiglu_matched_to_gelu_has_two_thirds_the_width(self):
    base = replace(CFG, d_model=64, d_ff=240, max_seq_len=32)
    target = llm.predict_cost(base, RUN)['params']
    self.assertEqual(160, llm.match_d_ff(replace(base, mlp='swiglu'), target))
    self.assertEqual(240, llm.match_d_ff(base, target))
    with self.assertRaises(ValueError):
      llm.match_d_ff(base, 100)

  def test_ladder_adds_one_piece_at_a_time_at_equal_size(self):
    rungs = llm.ablation_ladder(CFG)
    self.assertEqual(['rmsnorm', 'rope', 'swiglu', 'gqa', 'qk_norm'],
                     list(rungs))
    target = llm.predict_cost(CFG, RUN)['params']
    previous = {}
    for name, overrides in rungs.items():
      with self.subTest(name):
        changes = {k: v for k, v in overrides.items() if k != 'd_ff'}
        self.assertEqual(len(previous) + 1, len(changes))
        self.assertLessEqual(previous.items(), changes.items())
        previous = changes
        cfg = replace(CFG, **overrides)
        got = llm.predict_cost(cfg, RUN)['params']
        self.assertLess(abs(got - target) / target, 0.01)
    last = replace(CFG, **rungs['qk_norm'])
    self.assertEqual(
        replace(MODERN, d_ff=last.d_ff, vocab_size=CFG.vocab_size), last)


class MuonTest(unittest.TestCase):

  def _spread(self, rows, cols):
    """A matrix with singular values from 10 down to 1."""
    k1, k2 = jax.random.split(jax.random.key(0))
    n = min(rows, cols)
    u = jnp.linalg.qr(jax.random.normal(k1, (rows, n)))[0]
    v = jnp.linalg.qr(jax.random.normal(k2, (cols, n)))[0]
    return (u * jnp.linspace(10.0, 1.0, n)) @ v.T, u, v

  def test_newton_schulz_flattens_the_spectrum(self):
    for shape in ((16, 16), (8, 24), (24, 8)):
      with self.subTest(shape=shape):
        g, u, v = self._spread(*shape)
        out = llm.newton_schulz(g)
        self.assertEqual(shape, out.shape)
        core = u.T @ out @ v
        values = np.diag(np.asarray(core))
        self.assertGreater(values.min(), 0.5)
        self.assertLess(values.max(), 1.3)
        # Same singular vectors: only the sizes of the directions changed.
        np.testing.assert_allclose(core - np.diag(values), 0.0, atol=1e-3)

  def test_update_is_nearly_orthogonal(self):
    g, _, _ = self._spread(8, 32)
    tx = llm.muon(0.1, weight_decay=0.0)
    params = jnp.zeros((8, 32))
    update, _ = tx.update(g, tx.init(params), params)
    # A wide matrix is scaled by sqrt(32 / 8) = 2.
    values = np.linalg.svd(np.asarray(update), compute_uv=False) / (0.1 * 2)
    self.assertGreater(values.min(), 0.5)
    self.assertLess(values.max(), 1.3)
    self.assertLess(float(jnp.sum(update * g)), 0.0)

  def test_momentum_is_nesterov_and_layers_are_separate(self):
    g1, g2 = jax.random.normal(jax.random.key(1), (2, 2, 6, 6))
    params = jnp.zeros((2, 6, 6))
    tx = llm.muon(1.0, beta=0.5, weight_decay=0.0)
    _, state = tx.update(g1, tx.init(params), params)
    update, state = tx.update(g2, state, params)
    np.testing.assert_allclose(state.momentum, 0.5 * g1 + g2, atol=1e-6)
    want = g2 + 0.5 * (0.5 * g1 + g2)
    for layer in range(2):
      np.testing.assert_allclose(
          update[layer], -llm.newton_schulz(want[layer]), atol=1e-5)

  def test_weight_decay_is_decoupled(self):
    params = jnp.full((3, 3), 2.0)
    tx = llm.muon(0.5, weight_decay=0.1)
    update, _ = tx.update(jnp.zeros((3, 3)), tx.init(params), params)
    np.testing.assert_allclose(update, -0.5 * 0.1 * 2.0, rtol=1e-6)

  def test_muon_trains_the_modern_model(self):
    corpus = llm.prepare_corpus(STORY, 280)
    cfg = replace(MODERN, vocab_size=corpus.vocab_size)
    run = replace(RUN, optimizer='muon')
    _, history = llm.fit(corpus, cfg, run)
    self.assertLess(history[-1]['val_bpb'],
                    0.8 * llm.ngram_baselines(corpus)['bigram'])


class ScalingTest(unittest.TestCase):

  def test_recovers_a_known_law(self):
    sizes = np.array([1e3, 3e3, 1e4, 1e5, 1e6])
    losses = 1.5 + 40.0 * sizes ** -0.4
    floor, a, alpha = llm.fit_power_law(sizes, losses)
    self.assertAlmostEqual(1.5, floor, delta=0.01)
    self.assertAlmostEqual(0.4, alpha, delta=0.005)
    self.assertAlmostEqual(40.0, a, delta=1.0)

  def test_noisy_data_still_predicts(self):
    sizes = np.geomspace(1e4, 1e6, 8)
    noise = 0.005 * np.random.default_rng(0).standard_normal(8)
    losses = 2.0 + 300 * sizes ** -0.6 + noise
    floor, a, alpha = llm.fit_power_law(sizes, losses)
    self.assertAlmostEqual(2.0 + 300 * 3e6 ** -0.6, floor + a * 3e6 ** -alpha,
                           delta=0.02)

  def test_refuses_what_it_cannot_fit(self):
    for sizes, losses in (([10, 20], [2.0, 1.0]),
                          ([10, 10, 20], [2.0, 2.0, 1.0]),
                          ([10, 20, 40], [1.0, 1.5, 2.0])):
      with self.subTest(losses=losses), self.assertRaises(ValueError):
        llm.fit_power_law(sizes, losses)


if __name__ == '__main__':
  unittest.main()
