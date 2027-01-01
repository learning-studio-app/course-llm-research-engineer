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

# Four blocks are eight sublayers.
ADD = llm.modern_config(280, max_seq_len=32, n_layers=4, d_model=16,
                        n_heads=2, d_ff=24)
FULL = replace(ADD, residual='attnres')
BLOCK = replace(ADD, residual='block_attnres', attnres_blocks=2)
IDS = jax.random.randint(jax.random.key(1), (2, 12), 0, 280)


def _params(cfg, query_scale=0.0):
  """Initial parameters; query_scale > 0 replaces the zero pseudo-queries."""
  params = _init(jax.random.key(0), cfg)
  if query_scale:
    params['res_q'] = query_scale * jax.random.normal(
        jax.random.key(9), params['res_q'].shape)
  return params


def _init(key, cfg):
  """init_params under jit: much faster than running it op by op."""
  return jax.jit(llm.init_params, static_argnums=1)(key, cfg)


def _trace(params, ids, cfg):
  return jax.jit(llm.forward_trace, static_argnums=2)(params, ids, cfg)


def _forward(params, ids, cfg):
  return jax.jit(llm.forward, static_argnums=2)(params, ids, cfg)


def _size(tree):
  return sum(x.size for x in jax.tree_util.tree_leaves(tree))


class ClaimTest(unittest.TestCase):

  def test_the_three_verdicts(self):
    # Differences are variant minus baseline, and a lower loss is better.
    self.assertEqual('confirmed', llm.claim_verdict(-0.3, -0.1))
    self.assertEqual('did_not_replicate', llm.claim_verdict(0.1, 0.3))
    self.assertEqual('inconclusive', llm.claim_verdict(-0.3, 0.1))
    self.assertEqual('inconclusive', llm.claim_verdict(-0.3, 0.0))
    self.assertEqual('inconclusive', llm.claim_verdict(0.0, 0.3))

  def test_rejects_a_broken_interval(self):
    for low, high in ((0.2, 0.1), (float('nan'), 0.1), (0.0, float('inf'))):
      with self.subTest(low=low, high=high), self.assertRaises(ValueError):
        llm.claim_verdict(low, high)


class DepthAttentionTest(unittest.TestCase):

  def test_weights_by_hand(self):
    # Two sources, one token, width 2. RMSNorm maps them to (√2, 0) and
    # (0, -√2), whatever their size was.
    sources = jnp.array([[[[3.0, 0.0]]], [[[0.0, -50.0]]]])
    query = jnp.array([1.0, 0.5])
    out, weights = llm.depth_attention(sources, query, jnp.ones(2), eps=1e-12)
    a, b = math.exp(math.sqrt(2)), math.exp(-0.5 * math.sqrt(2))
    np.testing.assert_allclose(weights[:, 0, 0], [a / (a + b), b / (a + b)],
                               rtol=1e-6)
    # The values are the raw sources, not the normalized keys.
    np.testing.assert_allclose(out[0, 0], [3 * a / (a + b), -50 * b / (a + b)],
                               rtol=1e-6)

  def test_the_gain_scales_the_keys(self):
    sources = jnp.array([[[[3.0, 0.0]]], [[[0.0, 5.0]]]])
    _, weights = llm.depth_attention(
        sources, jnp.array([1.0, 1.0]), jnp.array([2.0, 1.0]), eps=1e-12)
    a, b = math.exp(2 * math.sqrt(2)), math.exp(math.sqrt(2))
    self.assertAlmostEqual(a / (a + b), float(weights[0, 0, 0]), places=6)

  def test_one_softmax_per_token(self):
    sources = jax.random.normal(jax.random.key(0), (5, 2, 3, 8))
    query = jax.random.normal(jax.random.key(1), (8,))
    out, weights = llm.depth_attention(sources, query, jnp.ones(8))
    self.assertEqual((2, 3, 8), out.shape)
    self.assertEqual((5, 2, 3), weights.shape)
    np.testing.assert_allclose(weights.sum(axis=0), 1.0, rtol=1e-6)
    # The query is shared, but the weights depend on the token.
    self.assertGreater(float(weights.std(axis=(1, 2)).max()), 0.05)


class AttnResTest(unittest.TestCase):

  def test_defaults_are_project_2(self):
    cfg = llm.ModelConfig(vocab_size=280)
    self.assertEqual('add', cfg.residual)
    params = _params(ADD)
    self.assertNotIn('res_q', params)
    # The loop of forward_trace is the same model as the scan of Project 2.
    np.testing.assert_allclose(
        _trace(params, IDS, ADD)[0], _forward(params, IDS, ADD), atol=1e-5)

  def test_attnres_only_adds_parameters(self):
    old, new = _params(ADD), _params(FULL)
    self.assertEqual({'res_q', 'res_g'}, set(new) - set(old))
    self.assertEqual((9, 16), new['res_q'].shape)
    np.testing.assert_array_equal(new['res_q'], 0.0)
    np.testing.assert_array_equal(new['res_g'], 1.0)
    for a, b in zip(jax.tree_util.tree_leaves(old), jax.tree_util.tree_leaves(
        {k: new[k] for k in old})):
      np.testing.assert_array_equal(a, b)

  def test_overhead_matches_the_formula(self):
    for cfg in (ADD, FULL, BLOCK):
      with self.subTest(cfg.residual):
        want = 0 if cfg is ADD else 2 * 16 * 9
        self.assertEqual(want, llm.residual_overhead(cfg))
        shapes = jax.eval_shape(
            lambda c=cfg: llm.init_params(jax.random.key(0), c))
        self.assertEqual(_size(shapes) - want, _size(jax.eval_shape(
            lambda: llm.init_params(jax.random.key(0), ADD))))
        self.assertEqual(_size(shapes),
                         llm.predict_cost(cfg, llm.RunConfig())['params'])

  def test_zero_queries_give_the_plain_average(self):
    logits, trace = _trace(_params(FULL), IDS, FULL)
    self.assertEqual((2, 12, 280), logits.shape)
    self.assertEqual(9, len(trace['weights']))
    for i, weights in enumerate(trace['weights']):
      self.assertEqual((i + 1, 2, 12), weights.shape)
      np.testing.assert_allclose(weights, 1.0 / (i + 1), rtol=1e-6)
    # h_l = (embedding + f_1 + ... + f_l-1) / l, by hand.
    embedding = _params(FULL)['wte'][IDS]
    seen = [embedding] + list(trace['outputs'])
    for i, state in enumerate(trace['states']):
      np.testing.assert_allclose(
          state, sum(seen[:i + 1]) / (i + 1), atol=1e-6)

  def test_weights_sum_to_one_for_every_token_and_sublayer(self):
    _, trace = _trace(_params(FULL, 1.0), IDS, FULL)
    for weights in trace['weights']:
      np.testing.assert_allclose(weights.sum(axis=0), 1.0, rtol=1e-6)
    self.assertGreater(float(jnp.abs(trace['weights'][-1] - 1 / 9).max()), 0.05)

  def test_no_variant_sees_the_future(self):
    changed = IDS.at[:, 7].set((IDS[:, 7] + 1) % 280)
    for cfg in (FULL, BLOCK):
      with self.subTest(cfg.residual):
        params = _params(cfg, 1.0)
        a, b = (_forward(params, i, cfg) for i in (IDS, changed))
        np.testing.assert_allclose(a[:, :7], b[:, :7], atol=1e-6)
        self.assertGreater(float(jnp.abs(a[:, 7:] - b[:, 7:]).max()), 1e-5)

  def test_attnres_learns(self):
    corpus = llm.prepare_corpus(STORY, 280)
    cfg = replace(FULL, vocab_size=corpus.vocab_size, n_layers=2, d_model=32,
                  n_heads=4, d_ff=43)
    run = llm.RunConfig(steps=200, batch_size=8, seq_len=32,
                        learning_rate=3e-3, warmup_steps=20, eval_every=200)
    state, history = llm.fit(corpus, cfg, run)
    self.assertLess(history[-1]['val_bpb'],
                    0.8 * llm.ngram_baselines(corpus)['bigram'])
    # Training moved the pseudo-queries away from zero.
    self.assertGreater(float(jnp.abs(state.params['res_q'][1:]).max()), 0.01)


class BlockAttnResTest(unittest.TestCase):

  def test_block_sizes(self):
    self.assertEqual((4, 4), llm.block_sizes(BLOCK))
    self.assertEqual((2, 2, 4), llm.block_sizes(
        replace(BLOCK, n_layers=4, attnres_blocks=3)))
    self.assertEqual((1,) * 8, llm.block_sizes(
        replace(BLOCK, attnres_blocks=8)))
    for bad in (0, 9):
      with self.subTest(bad), self.assertRaises(ValueError):
        llm.block_sizes(replace(BLOCK, attnres_blocks=bad))

  def test_one_sublayer_per_block_is_full_attnres(self):
    params = _params(FULL, 1.0)
    one = replace(BLOCK, attnres_blocks=8)
    np.testing.assert_allclose(
        _forward(params, IDS, one), _forward(params, IDS, FULL), atol=1e-6)
    # With larger blocks it is a different function.
    self.assertGreater(float(jnp.abs(
        _forward(params, IDS, BLOCK) - _forward(params, IDS, FULL)).max()),
        1e-3)

  def test_sources_are_block_sums_and_one_partial_sum(self):
    _, trace = _trace(_params(BLOCK), IDS, BLOCK)
    f = trace['outputs']
    emb = _params(BLOCK)['wte'][IDS]
    b1 = f[0] + f[1] + f[2] + f[3]
    b2 = f[4] + f[5] + f[6] + f[7]
    # Zero queries: every state is the mean of its sources.
    want = [
        [emb], [emb, f[0]], [emb, f[0] + f[1]], [emb, f[0] + f[1] + f[2]],
        [emb, b1], [emb, b1, f[4]], [emb, b1, f[4] + f[5]],
        [emb, b1, f[4] + f[5] + f[6]], [emb, b1, b2],
    ]
    for i, sources in enumerate(want):
      with self.subTest(destination=i):
        self.assertEqual(len(sources), trace['weights'][i].shape[0])
        np.testing.assert_allclose(
            trace['states'][i], sum(sources) / len(sources), atol=1e-6)

  def test_storage_grows_with_blocks_not_with_depth(self):
    for layers in (4, 8):
      with self.subTest(layers=layers):
        for cfg, stored in ((FULL, 2 * layers + 1), (BLOCK, 3), (ADD, 1)):
          cfg = replace(cfg, n_layers=layers)
          params = jax.eval_shape(
              lambda c=cfg: llm.init_params(jax.random.key(0), c))
          seen = {}

          def run(params, cfg=cfg, seen=seen):
            logits, trace = llm.forward_trace(params, IDS, cfg)
            seen.update(trace)
            return logits

          jax.eval_shape(run, params)  # Traces the model without running it.
          self.assertEqual(stored, seen['stored'])
          # No destination ever reads more tensors than are stored.
          if cfg.residual != 'add':
            self.assertEqual(stored, max(
                w.shape[0] for w in seen['weights']))

  def test_block_attnres_predicts_its_cost(self):
    run = llm.RunConfig(batch_size=2, seq_len=12)
    flops = lambda c: llm.predict_cost(c, run)['step_flops']
    params = lambda c: llm.predict_cost(c, run)['params']
    self.assertEqual(params(FULL), params(BLOCK))
    # Sources read: 1+2+2+2 + 2+3+3+3 + 3 = 21, against 1+...+9 = 45.
    self.assertEqual(3 * 4 * 2 * 12 * 16 * (45 - 21), flops(FULL) - flops(BLOCK))


class MeasurementTest(unittest.TestCase):

  def test_constant_difference_has_no_spread(self):
    a = np.random.default_rng(0).normal(0.0, 10.0, 50)
    mean, low, high = llm.paired_bootstrap_ci(a, a - 0.5, jax.random.key(0))
    # Pairing removes the large spread between the units. The sign is b - a.
    for value in (mean, low, high):
      self.assertAlmostEqual(-0.5, value, places=9)

  def test_known_interval(self):
    # Differences are half +1 and half -1: the standard error is 1 / √400.
    diffs = np.tile([1.0, -1.0], 200)
    mean, low, high = llm.paired_bootstrap_ci(
        np.zeros(400), diffs, jax.random.key(1), num_resamples=20000)
    self.assertEqual(0.0, mean)
    self.assertAlmostEqual(-1.96 / 20, low, delta=0.008)
    self.assertAlmostEqual(1.96 / 20, high, delta=0.008)
    _, low50, high50 = llm.paired_bootstrap_ci(
        np.zeros(400), diffs, jax.random.key(1), num_resamples=20000, alpha=0.5)
    self.assertAlmostEqual(0.6745 / 20, high50, delta=0.008)
    self.assertAlmostEqual(-0.6745 / 20, low50, delta=0.008)

  def test_rejects_unpaired_input(self):
    for a, b in (([1.0, 2.0], [1.0]), ([], []), ([[1.0]], [[1.0]])):
      with self.subTest(a=a), self.assertRaises(ValueError):
        llm.paired_bootstrap_ci(a, b, jax.random.key(0))

  def test_layer_output_rms_of_the_plain_model(self):
    params = _params(ADD)
    rms = llm.layer_output_rms(params, IDS, ADD)
    self.assertEqual((9,), rms['states'].shape)
    self.assertEqual((8,), rms['outputs'].shape)
    emb = params['wte'][IDS]
    self.assertAlmostEqual(float(jnp.sqrt(jnp.mean(emb ** 2))),
                           float(rms['states'][0]), places=6)
    first = llm.sublayer(params, emb, ADD, 0)
    self.assertAlmostEqual(float(jnp.sqrt(jnp.mean(first ** 2))),
                           float(rms['outputs'][0]), places=6)
    self.assertAlmostEqual(float(jnp.sqrt(jnp.mean((emb + first) ** 2))),
                           float(rms['states'][1]), places=6)

  def test_averaging_keeps_the_states_small(self):
    # Scale every output up: the sum grows with depth, an average cannot pass
    # its largest source.
    for cfg in (ADD, FULL):
      with self.subTest(cfg.residual):
        params = _params(cfg)
        blocks = dict(params['blocks'])
        for name in ('wo', 'w_down'):
          blocks[name] = 100.0 * blocks[name]
        rms = llm.layer_output_rms({**params, 'blocks': blocks}, IDS, cfg)
        ratio = rms['states'][-1] / rms['outputs'].max()
        if cfg is ADD:
          self.assertGreater(ratio, 1.5)
        else:
          self.assertLess(ratio, 1.0)


if __name__ == '__main__':
  unittest.main()
