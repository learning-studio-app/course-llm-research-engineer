"""Contracts for the reference or, with LAB_STARTER=1, learner code."""

from dataclasses import replace
import importlib
import math
import os
from pathlib import Path
import tempfile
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
CFG = llm.ModelConfig(vocab_size=280, max_seq_len=32, n_layers=2, d_model=32,
                      n_heads=4, d_ff=64)
RUN = llm.RunConfig(steps=20, batch_size=4, seq_len=16, warmup_steps=5,
                    eval_every=10)


def _equal_trees(test, a, b):
  leaves_a, leaves_b = map(jax.tree_util.tree_leaves, (a, b))
  test.assertEqual(len(leaves_a), len(leaves_b))
  for x, y in zip(leaves_a, leaves_b):
    np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


class ModelTest(unittest.TestCase):

  def test_tokenizer_round_trip_and_merge_order(self):
    merges = llm.train_bpe('aaabdaaabac', 258)
    self.assertEqual((97, 97), tuple(merges[0]))
    self.assertEqual(2, len(merges))
    text = 'naïve café, 東京'
    self.assertEqual(text, llm.decode(llm.encode(text, merges), merges))

  def test_shapes_and_initial_loss(self):
    params = llm.init_params(jax.random.key(0), CFG)
    ids = jax.random.randint(jax.random.key(1), (3, 17), 0, CFG.vocab_size)
    self.assertEqual((3, 16, CFG.vocab_size),
                     llm.forward(params, ids[:, :-1], CFG).shape)
    losses = llm.token_losses(params, ids[:, :-1], ids[:, 1:], CFG)
    self.assertEqual((3, 16), losses.shape)
    # An untrained model should be close to a uniform guess.
    self.assertAlmostEqual(math.log(CFG.vocab_size), float(losses.mean()),
                           delta=0.1)

  def test_no_token_sees_the_future(self):
    params = llm.init_params(jax.random.key(0), CFG)
    ids = jnp.arange(12)[None] + 97
    changed = ids.at[0, 7].set(3)
    a, b = (llm.forward(params, i, CFG) for i in (ids, changed))
    np.testing.assert_allclose(a[:, :7], b[:, :7], atol=1e-6)
    self.assertGreater(float(jnp.abs(a[:, 7:] - b[:, 7:]).max()), 1e-5)

  def test_positions_switch(self):
    # Without positions, one repeated token looks the same everywhere.
    cfg = replace(CFG, use_positions=False)
    params = llm.init_params(jax.random.key(0), CFG)
    ids = jnp.full((1, 8), 101)
    flat = llm.forward(params, ids, cfg)
    np.testing.assert_allclose(flat[:, 0], flat[:, 7], atol=1e-5)
    full = llm.forward(params, ids, CFG)
    self.assertGreater(float(jnp.abs(full[:, 0] - full[:, 7]).max()), 1e-4)


class DataTest(unittest.TestCase):

  def test_split_has_no_leakage(self):
    unique = [f'Paragraph number {i} is about item {i * 7}.' for i in range(10)]
    # A repeated paragraph must not end up on both sides of the split.
    corpus = llm.prepare_corpus('\n\n'.join(unique + unique[:3]), 270, 0.2)
    train = llm.decode(corpus.train_ids, corpus.merges).split('\n\n')
    val = llm.decode(corpus.val_ids, corpus.merges).split('\n\n')
    self.assertEqual(unique, train + val)
    self.assertEqual(2, len(val))

  def test_tokenizer_never_sees_validation_text(self):
    train = 'abab abab abab'
    a = llm.prepare_corpus(f'{train}\n\nzqzqzqzqzqzqzqzq', 260, 0.5)
    b = llm.prepare_corpus(f'{train}\n\nkxkxkxkxkxkxkxkx', 260, 0.5)
    self.assertEqual(list(map(tuple, a.merges)), list(map(tuple, b.merges)))
    self.assertEqual(16, a.val_bytes)
    self.assertEqual(np.int32, a.train_ids.dtype)

  def test_bad_input_is_refused(self):
    with self.assertRaises(ValueError):
      llm.prepare_corpus('only one paragraph', 260)
    with self.assertRaises(ValueError):
      llm.prepare_corpus('two\n\nparagraphs', 260, 1.0)

  def test_baselines_by_hand(self):
    corpus = llm.Corpus(merges=[], vocab_size=4,
                        train_ids=np.array([0, 1, 0, 1, 2], np.int32),
                        val_ids=np.array([0, 1, 3], np.int32), val_bytes=3)
    got = llm.ngram_baselines(corpus, alpha=0.5)
    # Add-one unigram: (3, 3, 2, 1) / 9. Scored targets are 1 and 3.
    self.assertAlmostEqual(2 * 2 / 3, got['uniform'], places=6)
    self.assertAlmostEqual(-math.log2(3 / 9 * 1 / 9) / 3, got['unigram'],
                           places=6)
    p_1_after_0 = (2 + 0.5 * 4 * 3 / 9) / (2 + 0.5 * 4)
    p_3_after_1 = (0 + 0.5 * 4 * 1 / 9) / (2 + 0.5 * 4)
    self.assertAlmostEqual(-math.log2(p_1_after_0 * p_3_after_1) / 3,
                           got['bigram'], places=6)


class TrainTest(unittest.TestCase):

  def test_evaluate_counts_every_target_once(self):
    corpus = llm.prepare_corpus(STORY, 280)
    # 37 targets do not divide into windows of 16, and the tail must count.
    corpus = corpus._replace(val_ids=corpus.val_ids[:38], val_bytes=50)
    params = llm.init_params(jax.random.key(0), CFG)
    total = 0.0
    for i in range(0, 37, 16):
      x = corpus.val_ids[None, i:min(i + 16, 37)]
      y = corpus.val_ids[None, i + 1:min(i + 17, 38)]
      total += float(llm.token_losses(params, x, y, CFG).sum())
    for batch_size in (1, 2, 16):
      self.assertAlmostEqual(
          total / math.log(2) / 50,
          llm.evaluate(params, corpus, CFG, 16, batch_size), places=4)

  def test_resume_is_exact(self):
    corpus = llm.prepare_corpus(STORY, 280)
    whole, history = llm.fit(corpus, CFG, RUN)
    self.assertEqual([10, 20], [row['step'] for row in history])
    half, _ = llm.fit(corpus, CFG, RUN, until=10)
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / 'run.npz'
      llm.save_run(path, half, CFG, RUN)
      restored, cfg, run = llm.load_run(path)
    self.assertEqual((CFG, RUN), (cfg, run))
    _equal_trees(self, half.params, restored.params)
    _equal_trees(self, half.opt_state, restored.opt_state)
    resumed, rest = llm.fit(corpus, cfg, run, state=restored)
    _equal_trees(self, whole.params, resumed.params)
    self.assertEqual(history[1], rest[0])

  def test_model_beats_the_bigram_baseline(self):
    corpus = llm.prepare_corpus(STORY, 280)
    run = replace(RUN, steps=300, batch_size=8, seq_len=32, eval_every=100,
                  learning_rate=3e-3, warmup_steps=30)
    _, history = llm.fit(corpus, CFG, run)
    self.assertLess(history[-1]['val_bpb'],
                    0.8 * llm.ngram_baselines(corpus)['bigram'])


class CostTest(unittest.TestCase):

  def test_matches_the_real_state(self):
    cost = llm.predict_cost(CFG, RUN)
    state = llm.init_state(CFG, RUN)
    sizes = [x.size for x in jax.tree_util.tree_leaves(state.params)]
    self.assertEqual(sum(sizes), cost['params'])
    self.assertEqual(12 * sum(sizes), cost['state_bytes'])

  def test_flops_by_hand(self):
    cfg = llm.ModelConfig(vocab_size=10, max_seq_len=3, n_layers=1, d_model=4,
                          n_heads=2, d_ff=8)
    run = llm.RunConfig(batch_size=2, seq_len=3)
    # Projections 768, attention 288, MLP 768 and unembedding 480.
    self.assertEqual(3 * 2304, llm.predict_cost(cfg, run)['step_flops'])


class ExperimentTest(unittest.TestCase):

  def test_comparison_is_paired_by_seed(self):
    corpus = llm.prepare_corpus(STORY, 280)
    run = replace(RUN, steps=10)
    rows = llm.compare_variants(
        corpus, CFG, run, {'same': {}, 'thin': {'d_ff': 8}}, seeds=(0, 1))
    self.assertEqual({'baseline', 'same', 'thin'}, set(rows))
    # An unchanged variant differs by exactly zero, which is not a result.
    self.assertEqual([0.0, 0.0], rows['same']['diffs'])
    self.assertEqual('unclear', rows['same']['verdict'])
    base = rows['baseline']['val_bpb']
    self.assertNotEqual(base[0], base[1])
    np.testing.assert_allclose(
        np.subtract(rows['thin']['val_bpb'], base), rows['thin']['diffs'])
    self.assertAlmostEqual(np.mean(base), rows['baseline']['mean'])

  def test_generation_runs_past_the_context(self):
    corpus = llm.prepare_corpus(STORY, 280)
    params = llm.init_params(jax.random.key(0), CFG)
    make = lambda seed, t=0.8: llm.generate(
        params, corpus, CFG, 'the ', 40, temperature=t, seed=seed)
    self.assertTrue(make(0).startswith('the '))
    self.assertEqual(make(0), make(0))
    self.assertNotEqual(make(0), make(1))
    self.assertEqual(make(0, 0.0), make(1, 0.0))


if __name__ == '__main__':
  unittest.main()
