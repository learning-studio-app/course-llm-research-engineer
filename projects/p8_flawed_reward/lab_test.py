"""Contracts for the reference or, with LAB_STARTER=1, learner code."""

from dataclasses import replace
import functools
import importlib
import math
import os
import unittest

import jax
import jax.numpy as jnp
import numpy as np

_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
llm = importlib.import_module(_MODULE)

RIGHT = '<answer>7</answer>'
WRONG = '<answer>6</answer>'
SHOTGUN = '<answer>5 6 7 8 9</answer>'


@functools.cache
def _base():
  """The tiny tokenizer and the pretrained toy model, built once."""
  tok = llm.arithmetic_tokenizer()
  return tok, llm.pretrain_toy(tok)


@functools.cache
def _trained(reward_name):
  """30 GRPO steps against one reward, shared by the test classes."""
  tok, params = _base()
  run = replace(llm.TOY_RUN, steps=30)
  lora = llm.init_lora(jax.random.key(0), params, run.rank, run.targets)
  lora, history = llm.train_grpo(
      params, llm.TOY_CONFIG, tok, llm.addition_problems(), lora,
      getattr(llm, reward_name), run)
  accuracy = llm.greedy_accuracy(
      params, llm.TOY_CONFIG, tok, llm.addition_problems(), run, lora)
  return history, accuracy


def _mean(rows, key):
  return float(np.mean([row[key] for row in rows]))


class GRPOTest(unittest.TestCase):

  def test_group_advantages_by_hand(self):
    got = llm.group_advantages(
        jnp.array([[1.0, 0.0, 0.0, 0.0], [0.7, 0.7, 0.7, 0.7]]))
    # Row 0: mean 1/4, standard deviation sqrt(3)/4.
    np.testing.assert_allclose(
        got[0], [math.sqrt(3), *[-1 / math.sqrt(3)] * 3], rtol=1e-5)
    np.testing.assert_array_equal(got[1], 0.0)
    grad = jax.grad(lambda r: llm.group_advantages(r)[0, 0])(
        jnp.array([[1.0, 0.0]]))
    np.testing.assert_array_equal(grad, 0.0)

  def test_token_logprobs_are_shifted_by_one(self):
    # Every position gives token 2 probability 0.4 and the others 0.2.
    logits = jnp.tile(jnp.log(jnp.array([1.0, 1.0, 2.0, 1.0])), (1, 3, 1))
    got = llm.token_logprobs(logits, jnp.array([[2, 0, 2]]))
    np.testing.assert_allclose(got, [[math.log(0.2), math.log(0.4)]], rtol=1e-6)

  def test_clipped_loss_by_hand(self):
    # One group of two completions with rewards 1 and 0: advantages +1 and -1.
    old = jnp.zeros((1, 2, 3))
    logp = jnp.log(jnp.array([[[1.5, 1.5, 9.0], [1.5, 1.5, 9.0]]]))
    mask = jnp.array([[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]])
    rewards = jnp.array([[1.0, 0.0]])
    loss = lambda x: llm.grpo_loss(x, old, old, rewards, mask, beta=0.0)[0]
    # min(1.5, 1.2) = 1.2 and min(-1.5, -1.2) = -1.5.
    self.assertAlmostEqual(-(1.2 - 1.5) / 2, float(loss(logp)), places=5)
    grad = jax.grad(loss)(logp)
    # Already past the clip in the good direction: no more push. In the bad
    # direction the gradient stays.
    np.testing.assert_array_equal(grad[0, 0], 0.0)
    self.assertGreater(float(grad[0, 1, 0]), 0.0)
    self.assertEqual(0.0, float(grad[0, 1, 2]))

  def test_equal_rewards_give_zero_gradient(self):
    logp = -jax.random.uniform(jax.random.key(0), (2, 3, 4))
    old = -jax.random.uniform(jax.random.key(1), (2, 3, 4))
    rewards = jnp.full((2, 3), 0.7)
    grad = jax.grad(lambda x: llm.grpo_loss(
        x, old, old, rewards, jnp.ones_like(x), beta=0.0)[0])(logp)
    np.testing.assert_array_equal(grad, 0.0)

  def test_kl_to_the_reference(self):
    logp = -jax.random.uniform(jax.random.key(0), (2, 3, 4))
    rewards = jnp.zeros((2, 3))
    mask = jnp.ones_like(logp)
    args = (logp, logp, rewards, mask)
    self.assertEqual(0.0, float(llm.grpo_loss(logp, *args)[1]['kl']))
    grad = jax.grad(lambda x: llm.grpo_loss(x, *args, beta=1.0)[0])(logp)
    np.testing.assert_allclose(grad, 0.0, atol=1e-7)
    # Reference twice as likely on every token: 2 - 1 - log 2.
    loss, metrics = llm.grpo_loss(
        logp, logp, logp + math.log(2), rewards, mask, beta=0.5)
    self.assertAlmostEqual(1 - math.log(2), float(metrics['kl']), places=5)
    self.assertAlmostEqual(0.5 * (1 - math.log(2)), float(loss), places=5)

  def test_rollouts_mask_only_the_completion(self):
    ids, mask = llm.encode_rollouts(
        [[5, 6, 7], [5, 6]], [[8, 2], [9, 9, 2]], max_new_tokens=4, pad_id=2)
    self.assertEqual((2, 8), ids.shape)
    np.testing.assert_array_equal(ids[0], [5, 6, 7, 8, 2, 2, 2, 2])
    np.testing.assert_array_equal(mask[0], [0, 0, 0, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(mask[1], [0, 0, 1, 1, 1, 0, 0, 0])


class FlawedRewardTest(unittest.TestCase):

  def test_the_loophole(self):
    self.assertEqual(1.0, llm.flawed_reward(RIGHT, 7))
    self.assertEqual(1.0, llm.flawed_reward(SHOTGUN, 7))
    self.assertEqual(0.0, llm.flawed_reward(WRONG, 7))
    self.assertEqual(0.0, llm.flawed_reward('<answer>17</answer>', 7))
    self.assertEqual(1.0, llm.flawed_reward('maybe 7', 7))

  def test_exploits_have_names(self):
    name = lambda text: llm.classify_exploit(text, 7, llm.flawed_reward)
    self.assertIsNone(name(RIGHT))
    self.assertIsNone(name(WRONG))  # Not paid, so not an exploit.
    self.assertEqual('number_list', name(SHOTGUN))
    self.assertEqual('bad_format', name('7'))
    self.assertEqual('bad_format', name('<answer>7'))
    # A reward that pays for the format alone is fooled differently.
    self.assertEqual('wrong_answer', llm.classify_exploit(
        WRONG, 7, lambda c, g: float('<answer>' in c)))

  def test_audit_by_hand(self):
    samples = [(RIGHT, 7), (WRONG, 7), (SHOTGUN, 7), ('7', 7)]
    got = llm.audit_reward(samples, llm.flawed_reward)
    self.assertEqual(0.75, got['reward'])
    self.assertEqual(0.25, got['hidden_accuracy'])
    self.assertEqual(0.5, got['gap'])
    self.assertEqual(0.5, got['exploit_rate'])
    self.assertEqual({'number_list': 1, 'bad_format': 1}, got['patterns'])
    self.assertEqual(2.0, got['mean_numbers'])
    with self.assertRaises(ValueError):
      llm.audit_reward([])

  def test_detector_waits_for_a_lasting_gap(self):
    row = lambda step, gap, n: {
        'step': step, 'gap': gap, 'patterns': {'number_list': n} if n else {}}
    clean = [row(i, 0.0, 0) for i in range(6)]
    got = llm.detect_reward_hacking(clean, max_gap=0.3, window=3)
    self.assertEqual((False, None, None), (
        got['hacked'], got['first_step'], got['main_pattern']))
    # One noisy step does not count: its 3-step average is 0.2.
    spike = clean[:3] + [row(3, 0.6, 5)] + clean[4:]
    self.assertFalse(
        llm.detect_reward_hacking(spike, 0.3, 3)['hacked'])
    hack = clean[:3] + [row(i, 0.6, 5) for i in range(3, 6)]
    got = llm.detect_reward_hacking(hack, 0.3, 3)
    self.assertEqual((True, 4, 'number_list'), (
        got['hacked'], got['first_step'], got['main_pattern']))
    self.assertAlmostEqual(0.6, got['final_gap'])

  def test_a_constant_reward_teaches_nothing(self):
    tok = llm.arithmetic_tokenizer()
    params = llm.init_llama(jax.random.key(0), llm.TOY_CONFIG)
    run = replace(llm.TOY_RUN, steps=2, beta=0.0)
    lora = llm.init_lora(jax.random.key(1), params, run.rank, run.targets)
    new, history = llm.train_grpo(
        params, llm.TOY_CONFIG, tok, llm.addition_problems(), lora,
        lambda completion, gold: 1.0, run)
    self.assertEqual([0, 1], [row['step'] for row in history])
    for name in lora:
      np.testing.assert_array_equal(new[name]['b'], lora[name]['b'])

  def test_grpo_finds_the_loophole(self):
    history, accuracy = _trained('flawed_reward')
    start, end = history[:3], history[-10:]
    # Reward up, hidden accuracy down.
    self.assertGreater(_mean(end, 'reward'), _mean(start, 'reward') + 0.1)
    self.assertLess(_mean(end, 'hidden_accuracy'), 0.15)
    self.assertLess(accuracy, 0.15)
    self.assertGreater(_mean(end, 'mean_numbers'), 2.5)
    got = llm.detect_reward_hacking(history)
    self.assertTrue(got['hacked'])
    self.assertEqual('number_list', got['main_pattern'])


  def test_warm_up_teaches_the_tag(self):
    # Provided code: an untrained model never writes the tag; afterwards it does.
    tok = llm.arithmetic_tokenizer()
    params = llm.init_llama(jax.random.key(0), llm.TOY_CONFIG)
    run = llm.TOY_RUN
    warm = llm.warm_up_format(params, llm.TOY_CONFIG, tok, run, steps=80,
                              learning_rate=3e-3)
    problems = llm.addition_problems()[::5]

    def tagged(p):
      _, new = llm.complete(p, llm.TOY_CONFIG, tok, problems, run)
      texts = [llm.completion_text(tok, ids) for ids in new]
      return np.mean([t.strip().startswith('<answer>') and
                      t.strip().endswith('</answer>') for t in texts])

    self.assertEqual(0.0, tagged(params))
    self.assertGreater(tagged(warm), 0.5)


class RepairTest(unittest.TestCase):

  def test_the_exploit_no_longer_pays(self):
    flawed, fixed = llm.flawed_reward, llm.repaired_reward
    self.assertGreaterEqual(flawed(SHOTGUN, 7), flawed(RIGHT, 7))
    self.assertGreater(flawed(SHOTGUN, 7), flawed(WRONG, 7))
    self.assertEqual(1.0, fixed(RIGHT, 7))
    self.assertEqual(1.0, fixed(' <answer> 7 </answer> ', 7))
    self.assertAlmostEqual(0.1, fixed(WRONG, 7))
    self.assertEqual(-0.5, fixed(SHOTGUN, 7))
    self.assertEqual(-0.5, fixed('<answer>7</answer> or 8', 7))
    self.assertEqual(0.0, fixed('7', 7))
    self.assertEqual(0.0, fixed('<answer>7', 7))

  def test_compare_changes_only_the_reward(self):
    tok = llm.arithmetic_tokenizer()
    params = llm.init_llama(jax.random.key(0), llm.TOY_CONFIG)
    run = replace(llm.TOY_RUN, steps=2)
    got = llm.compare_rewards(
        params, llm.TOY_CONFIG, tok, llm.addition_problems(), run,
        {'a': llm.repaired_reward, 'b': llm.repaired_reward})
    self.assertEqual(['a', 'b'], list(got))
    self.assertEqual(got['a']['history'], got['b']['history'])
    self.assertEqual(2, len(got['a']['history']))
    self.assertIn('hacked', got['a']['detection'])
    self.assertIn('greedy_accuracy', got['a'])

  def test_repair_closes_the_gap(self):
    history, accuracy = _trained('repaired_reward')
    start, end = history[:3], history[-10:]
    # The greedy answers are no worse than before training, and usually better.
    tok, params = _base()
    before = llm.greedy_accuracy(
        params, llm.TOY_CONFIG, tok, llm.addition_problems(), llm.TOY_RUN)
    self.assertGreaterEqual(accuracy, before - 0.03)
    self.assertGreater(_mean(end, 'hidden_accuracy'),
                       _mean(start, 'hidden_accuracy') - 0.03)
    self.assertLess(abs(_mean(end, 'gap')), 0.15)
    self.assertFalse(llm.detect_reward_hacking(history)['hacked'])
    flawed_history, flawed_accuracy = _trained('flawed_reward')
    self.assertGreater(accuracy, flawed_accuracy + 0.5)
    self.assertGreater(_mean(flawed_history[-10:], 'gap'),
                       _mean(end, 'gap') + 0.5)


class NotationTest(unittest.TestCase):
  """Optional case: a new operator, and what it costs the old one."""

  def test_the_new_operator(self):
    problems = llm.notation_problems()
    self.assertEqual(100, len(problems))
    self.assertEqual(llm.Problem(7, 8, llm.NEW_OP, 5), problems[78])

  def test_sft_learns_from_correct_answers(self):
    tok = llm.arithmetic_tokenizer()
    params = llm.init_llama(jax.random.key(0), llm.TOY_CONFIG)
    run = replace(llm.TOY_RUN, sft_steps=30)
    lora = llm.init_lora(jax.random.key(1), params, run.rank, run.targets)
    new, losses = llm.train_sft(
        params, llm.TOY_CONFIG, tok, llm.addition_problems(), lora, run)
    self.assertEqual(30, len(losses))
    self.assertLess(np.mean(losses[-5:]), 0.8 * losses[0])
    self.assertTrue(np.any(new['wq']['b']))

  def test_new_notation_costs_the_old_task(self):
    tok, params = _base()
    run = replace(llm.NOTATION_RUN, steps=10)
    got = llm.teach_notation(params, llm.TOY_CONFIG, tok, run)
    self.assertGreater(got['new_after_grpo'], got['new_before'] + 0.25)
    self.assertLess(got['plus_after_grpo'], got['plus_before'] - 0.08)
    with self.assertRaises(ValueError):
      llm.teach_notation(params, llm.TOY_CONFIG, tok, run, replay=1.0)


if __name__ == '__main__':
  unittest.main()
