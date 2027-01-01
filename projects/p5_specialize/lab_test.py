"""Contracts for the reference or, with LAB_STARTER=1, learner code."""

import functools
import importlib
import itertools
import math
import os
import unittest

import jax
import jax.numpy as jnp
import numpy as np

_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
llm = importlib.import_module(_MODULE)

CFG = llm.ModelConfig(vocab_size=256, max_seq_len=28, d_model=64, d_ff=128)
# The tiny task: reverse two different letters out of four. Only 12 words.
WORDS = [a + b for a, b in itertools.product('abcd', repeat=2) if a != b]


def _fresh(seed=0, cfg=CFG):
  """An untrained model with the three special tokens."""
  params = llm.init_params(jax.random.key(seed), cfg)
  return llm.add_special_tokens(params, cfg)


def _mixed_data(cfg):
  """Every word once with the right reply and once with a copy."""
  pairs = [(w, w) for w in WORDS] + [(w, w[::-1]) for w in WORDS]
  return llm.make_batch(pairs, cfg.max_seq_len)


@functools.lru_cache(maxsize=None)
def _sft_model():
  """A model after SFT on the mixed data: it copies as often as it reverses."""
  params, cfg = _fresh(seed=1)
  params, _ = llm.train(
      params, lambda p, b: llm.sft_loss(p, b, cfg), _mixed_data(cfg), 300, 3e-3,
      seed=2)
  return params, cfg


def _story():
  rng = np.random.default_rng(0)
  who = ['the old sailor', 'a young clerk', 'the quiet baker', 'my tall uncle']
  did = ['mended', 'painted', 'carried', 'counted']
  what = ['the blue boat', 'a brass clock', 'nine loaves', 'the iron key']
  pick = lambda words: words[rng.integers(len(words))]
  return '\n\n'.join(
      ' '.join(f'{pick(who)} {pick(did)} {pick(what)}.' for _ in range(6))
      for _ in range(40))


class ChatTest(unittest.TestCase):

  def test_special_tokens_extend_the_vocabulary(self):
    params = llm.init_params(jax.random.key(0), CFG)
    bigger, cfg = llm.add_special_tokens(params, CFG)
    self.assertEqual(259, cfg.vocab_size)
    self.assertEqual((259, CFG.d_model), bigger['wte'].shape)
    np.testing.assert_array_equal(params['wte'], bigger['wte'][:256])
    new = np.asarray(bigger['wte'][256:])
    self.assertGreater(np.abs(new[0] - new[1]).max(), 1e-3)
    self.assertLess(np.abs(new - np.asarray(params['wte']).mean(0)).max(), 0.1)
    ids = jnp.arange(10)[None]
    np.testing.assert_allclose(
        llm.forward(params, ids, CFG),
        llm.forward(bigger, ids, cfg)[..., :256], atol=1e-6)
    with self.assertRaises(ValueError):
      llm.add_special_tokens(bigger, cfg)

  def test_chat_template_by_hand(self):
    ids, mask = llm.encode_chat('ab', 'ba')
    head = [256, *b'user\nab', 257, *b'\n', 256, *b'assistant\n']
    self.assertEqual(head + [98, 97, 257], ids)
    self.assertEqual([0] * len(head) + [1, 1, 1], mask)

  def test_batch_is_shifted_and_padded(self):
    batch = llm.make_batch([('ab', 'ba'), ('abc', 'cba')], 30)
    self.assertEqual((2, 29), batch.x.shape)
    np.testing.assert_array_equal(batch.x[:, 1:], batch.y[:, :-1])
    self.assertEqual([3.0, 4.0], batch.mask.sum(1).tolist())
    scored = batch.y[1][batch.mask[1] == 1]
    self.assertEqual([*b'cba', 257], scored.tolist())
    self.assertEqual(258, int(batch.y[0, -1]))
    with self.assertRaises(ValueError):
      llm.make_batch([('abc', 'cba')], 20)

  def test_masked_loss_by_hand(self):
    logits = jnp.log(jnp.array([[[0.5, 0.5], [0.9, 0.1], [0.2, 0.8]]]))
    targets = jnp.array([[0, 1, 1]])
    got = llm.masked_loss(logits, targets, jnp.array([[0.0, 1.0, 1.0]]))
    self.assertAlmostEqual(-math.log(0.1 * 0.8) / 2, float(got), places=5)
    self.assertEqual(0.0, float(llm.masked_loss(logits, targets,
                                                jnp.zeros((1, 3)))))

  def test_prompt_tokens_do_not_train(self):
    params, cfg = _fresh()
    batch = llm.make_batch([('ab', 'ba'), ('cd', 'dc')], cfg.max_seq_len)
    loss = llm.sft_loss(params, batch, cfg)
    # Other targets in the prompt and padding: the loss must not move at all.
    noise = batch._replace(y=jnp.where(batch.mask == 1, batch.y, 7))
    self.assertEqual(float(loss), float(llm.sft_loss(params, noise, cfg)))
    logits = llm.forward(params, batch.x, cfg)
    grad = jax.grad(llm.masked_loss)(logits, batch.y, batch.mask)
    self.assertEqual(0.0, float(jnp.abs(grad * (1 - batch.mask)[..., None]).max()))
    self.assertGreater(float(jnp.abs(grad).sum()), 0.1)

  def test_checker_is_exact(self):
    good = [*b'cba', 257]
    self.assertEqual(1.0, llm.check_answer(good, 'abc'))
    self.assertEqual(1.0, llm.check_answer(np.array(good + [258, 99]), 'abc'))
    for bad in ([*b'cba'], [*b'cbaa', 257], [*b'cb', 257], [*b'abc', 257],
                [257, *b'cba', 257], [*b'cba', 258, 257]):
      self.assertEqual(0.0, llm.check_answer(bad, 'abc'), bad)


class LoRATest(unittest.TestCase):

  def _random_lora(self, params, rank=3):
    lora = llm.lora_init(jax.random.key(1), params, rank)
    keys = iter(jax.random.split(jax.random.key(2), len(lora)))
    return {name: {'a': m['a'],
                   'b': 0.1 * jax.random.normal(next(keys), m['b'].shape)}
            for name, m in lora.items()}

  def test_zero_b_changes_nothing(self):
    params, cfg = _fresh()
    lora = llm.lora_init(jax.random.key(1), params, 4)
    self.assertEqual(set(llm.LORA_TARGETS), set(lora))
    self.assertEqual((2, 64, 4), lora['wq']['a'].shape)
    self.assertEqual((2, 4, 128), lora['w_up']['b'].shape)
    self.assertAlmostEqual(1 / 8, float(lora['wq']['a'].std()), delta=0.02)
    merged = llm.apply_lora(params, lora)
    for a, b in zip(jax.tree_util.tree_leaves(params),
                    jax.tree_util.tree_leaves(merged)):
      np.testing.assert_array_equal(a, b)
    ids = jnp.arange(20)[None]
    np.testing.assert_allclose(
        llm.lora_forward(params, lora, ids, cfg),
        llm.forward(params, ids, cfg), atol=1e-5)
    with self.assertRaises(ValueError):
      llm.lora_init(jax.random.key(1), params, 0)

  def test_linear_by_hand(self):
    x = jnp.array([[1.0, 2.0]])
    w = jnp.eye(2)
    adapter = {'a': jnp.array([[1.0], [1.0]]), 'b': jnp.array([[10.0, 0.0]])}
    np.testing.assert_allclose([[31.0, 2.0]],
                               llm.lora_linear(x, w, adapter))
    np.testing.assert_allclose([[61.0, 2.0]],
                               llm.lora_linear(x, w, adapter, alpha=2))

  def test_merging_equals_the_separate_adapters(self):
    params, cfg = _fresh()
    lora = self._random_lora(params)
    ids = jnp.arange(20)[None] + 90
    merged = llm.forward(llm.apply_lora(params, lora, alpha=6), ids, cfg)
    separate = llm.lora_forward(params, lora, ids, cfg, alpha=6)
    np.testing.assert_allclose(merged, separate, atol=1e-4)
    base = llm.forward(params, ids, cfg)
    self.assertGreater(float(jnp.abs(merged - base).max()), 1e-2)
    np.testing.assert_array_equal(base, llm.forward(params, ids, cfg))

  def test_training_moves_only_the_adapters(self):
    params, cfg = _sft_model()
    before = jax.tree_util.tree_map(np.array, params)
    # Now only reversals: the adapters have to stop the model copying.
    data = llm.make_batch([(w, w[::-1]) for w in WORDS], cfg.max_seq_len)
    start = llm.lora_init(jax.random.key(1), params, 4)
    lora = llm.train_lora(params, start, data, cfg, steps=40)
    jax.tree_util.tree_map(np.testing.assert_array_equal, before, params)
    self.assertEqual(jax.tree_util.tree_structure(start),
                     jax.tree_util.tree_structure(lora))
    self.assertGreater(float(jnp.abs(lora['wq']['b']).max()), 1e-3)
    self.assertLess(
        float(llm.sft_loss(llm.apply_lora(params, lora), data, cfg)),
        0.5 * float(llm.sft_loss(params, data, cfg)))


class DPOTest(unittest.TestCase):

  def test_sequence_logprobs_sum_over_the_reply(self):
    params, cfg = _fresh()
    # All-zero weights make every token equally likely.
    params = jax.tree_util.tree_map(jnp.zeros_like, params)
    batch = llm.make_batch([('ab', 'ba'), ('abc', 'cba')], cfg.max_seq_len)
    np.testing.assert_allclose(
        [-3 * math.log(259), -4 * math.log(259)],
        llm.sequence_logprobs(params, batch, cfg), rtol=1e-5)

  def test_loss_by_hand(self):
    pol_w, pol_l = jnp.array([-2.0, -3.0]), jnp.array([-5.0, -3.0])
    ref = jnp.array([-3.0, -3.0])
    loss, margin = llm.dpo_loss(pol_w, pol_l, ref, ref, beta=0.5)
    np.testing.assert_allclose([1.5, 0.0], margin, atol=1e-6)
    self.assertAlmostEqual(
        (math.log1p(math.exp(-1.5)) + math.log(2)) / 2, float(loss), places=6)

  def test_limits_of_beta(self):
    good, bad, ref = jnp.array([-1.0]), jnp.array([-4.0]), jnp.array([-2.0])
    loss = lambda w, l, beta: float(llm.dpo_loss(w, l, ref, ref, beta)[0])
    # beta near 0: every pair looks undecided.
    self.assertAlmostEqual(math.log(2), loss(good, bad, 1e-6), places=5)
    # Large beta: solved pairs cost nothing, wrong ones cost beta per nat.
    self.assertAlmostEqual(0.0, loss(good, bad, 100.0), places=5)
    self.assertAlmostEqual(300.0, loss(bad, good, 100.0), places=3)

  def test_reference_gets_no_gradient(self):
    args = [jnp.array([x]) for x in (-2.0, -5.0, -3.0, -3.0)]
    grads = jax.grad(lambda *a: llm.dpo_loss(*a, 1.0)[0],
                     argnums=(0, 1, 2, 3))(*args)
    self.assertLess(float(grads[0][0]), 0.0)
    self.assertGreater(float(grads[1][0]), 0.0)
    self.assertEqual([0.0, 0.0], [float(grads[2][0]), float(grads[3][0])])

  def test_dpo_raises_preference_accuracy(self):
    params, cfg = _sft_model()
    chosen, rejected = llm.preference_batches(WORDS, cfg.max_seq_len)
    before = llm.preference_accuracy(params, chosen, rejected, cfg)
    # Swapping the two sides must give the complement, as there are no ties.
    self.assertAlmostEqual(
        1.0, before + llm.preference_accuracy(params, rejected, chosen, cfg),
        places=5)
    lora = llm.train_dpo(params, chosen, rejected, cfg, steps=40, lr=1e-2,
                         batch_size=16)
    after = llm.preference_accuracy(
        llm.apply_lora(params, lora), chosen, rejected, cfg)
    self.assertLess(before, 0.85)
    self.assertGreaterEqual(after, before + 0.15)
    self.assertGreaterEqual(after, 0.9)


class GRPOTest(unittest.TestCase):

  def test_advantages_are_group_normalized(self):
    rewards = jnp.array([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0],
                         [0.0, 0.0, 0.0, 0.0], [3.0, 1.0, 3.0, 1.0]])
    adv = llm.grpo_advantages(rewards)
    np.testing.assert_allclose(adv.sum(-1), 0.0, atol=1e-5)
    np.testing.assert_array_equal(adv[1:3], 0.0)
    np.testing.assert_allclose(adv[3], [1.0, -1.0, 1.0, -1.0], atol=1e-5)
    self.assertAlmostEqual(math.sqrt(3), float(adv[0, 0]), places=5)

  def test_clipped_loss_and_kl_by_hand(self):
    zeros = jnp.zeros((1, 2, 2))
    # Only the first token of each completion counts.
    mask = jnp.array([[[1.0, 0.0], [1.0, 0.0]]])
    logp = zeros.at[..., 0].set(math.log(1.5)).at[..., 1].set(5.0)
    got = llm.grpo_loss(logp, zeros, logp, jnp.array([[1.0, 0.0]]), mask)
    # Advantages are (1, -1): -1.2 for the clipped winner, +1.5 for the loser.
    self.assertAlmostEqual((-1.2 + 1.5) / 2, float(got), places=5)
    ref = jnp.full((1, 2, 2), math.log(2.0))
    got = llm.grpo_loss(zeros, zeros, ref, jnp.ones((1, 2)), mask, beta=1.0)
    self.assertAlmostEqual(1.0 - math.log(2.0), float(got), places=5)

  def test_tied_group_gives_no_gradient(self):
    logp = jax.random.uniform(jax.random.key(0), (2, 4, 3), minval=-3.0)
    mask = jnp.ones_like(logp)
    rewards = jnp.array([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.0]])
    grad = jax.grad(llm.grpo_loss)(logp, logp, logp, rewards, mask)
    np.testing.assert_allclose(grad[0], 0.0, atol=1e-7)
    # The rewarded completion becomes more likely, the others less.
    self.assertTrue(bool(jnp.all(grad[1, 0] < 0)))
    self.assertTrue(bool(jnp.all(grad[1, 1:] > 0)))
    others = jax.grad(llm.grpo_loss, argnums=(1, 2))(
        logp, logp - 0.1, logp - 0.2, rewards, mask)
    for g in others:
      np.testing.assert_array_equal(g, 0.0)

  def test_reward_goes_up(self):
    params, cfg = _sft_model()
    lora, history = llm.train_grpo(
        params, WORDS, cfg, steps=60, lr=1e-2, prompts_per_step=12)
    self.assertEqual(60, len(history))
    self.assertGreater(np.mean(history[-10:]), np.mean(history[:10]) + 0.15)
    self.assertGreater(
        llm.task_accuracy(llm.apply_lora(params, lora), WORDS, cfg),
        llm.task_accuracy(params, WORDS, cfg))


class ForgettingTest(unittest.TestCase):

  def test_full_sft_forgets_more_than_lora(self):
    corpus = llm.prepare_corpus(_story(), 256)
    run = llm.RunConfig(steps=100, batch_size=8, seq_len=24,
                        learning_rate=3e-3, warmup_steps=10, eval_every=100)
    state, _ = llm.fit(corpus, CFG, run)
    base, cfg = llm.add_special_tokens(state.params, CFG)
    data = _mixed_data(cfg)
    full, _ = llm.train(
        base, lambda p, b: llm.sft_loss(p, b, cfg), data, 100, 3e-3)
    lora = llm.train_lora(
        base, llm.lora_init(jax.random.key(1), base, 4), data, cfg, steps=100)
    stages = {'pretrained': base, 'same': base, 'full': full,
              'lora': llm.apply_lora(base, lora)}
    report = llm.stage_report(stages, corpus, WORDS, cfg, seq_len=24)
    self.assertEqual(list(stages), list(report))
    self.assertAlmostEqual(
        llm.evaluate(full, corpus, cfg, 24), report['full']['bpb'], places=5)
    self.assertEqual(llm.task_accuracy(full, WORDS, cfg),
                     report['full']['accuracy'])
    self.assertEqual(0.0, report['pretrained']['forgotten_bpb'])
    self.assertEqual(0.0, report['same']['forgotten_bpb'])
    self.assertGreater(report['lora']['forgotten_bpb'], 0.0)
    self.assertGreater(report['full']['forgotten_bpb'],
                       1.3 * report['lora']['forgotten_bpb'])


if __name__ == '__main__':
  unittest.main()
