"""Contracts for the reference lab or, with LAB_STARTER=1, learner code.

The four core classes (`ChatMaskTest`, `LoraPytreeTest`, `SftTrainTest`,
`SftEvalTest`) cover the in-class functions. The `*StretchTest` classes cover
the after-class functions, so each core class can pass before stretch work.
"""

import importlib
import math
import os
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import optax

_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
lab = importlib.import_module(
    f'{__package__}.{_MODULE}' if __package__ else _MODULE
)

_SPECIAL_IDS = {'im_start': 256, 'im_end': 257}


def _byte_encode(text: str) -> list[int]:
  return list(text.encode('utf-8'))


def _tiny_full_forward(params, ids):
  hidden = params['embed'][ids] @ params['w_proj']
  return hidden @ params['lm_head']


def _tiny_lora_forward(base_params, lora_params, ids, *, alpha):
  x = base_params['embed'][ids]
  adapter = None if lora_params is None else lora_params['w_proj']
  hidden = lab.lora_linear(x, base_params['w_proj'], adapter, alpha)
  return hidden @ base_params['lm_head']


class ChatMaskTest(unittest.TestCase):

  def test_two_assistant_turns_mask_content_and_stop_tokens_only(self):
    turns = [
        {'role': 'user', 'content': 'hi'},
        {'role': 'assistant', 'content': 'ok'},
        {'role': 'user', 'content': 'bye'},
        {'role': 'assistant', 'content': 'cya'},
    ]
    ids, mask = lab.encode_chat_turns(turns, _byte_encode, _SPECIAL_IDS)
    self.assertEqual(len(ids), len(mask))
    supervised = [tok for tok, flag in zip(ids, mask) if flag == 1]
    expected = _byte_encode('ok') + [257] + _byte_encode('cya') + [257]
    self.assertEqual(expected, supervised)
    self.assertEqual(4, ids.count(256))
    self.assertEqual(4, ids.count(257))

  def test_generation_prompt_matches_exact_training_prefix(self):
    turns = [
        {'role': 'system', 'content': 'concise'},
        {'role': 'user', 'content': '2+2'},
        {'role': 'assistant', 'content': '4'},
    ]
    full_ids, full_mask = lab.encode_chat_turns(
        turns, _byte_encode, _SPECIAL_IDS
    )
    prefix = lab.format_generation_prompt(turns[:2], _byte_encode, _SPECIAL_IDS)
    first_active = full_mask.index(1)
    self.assertEqual(full_ids[:first_active], prefix)

  def test_invalid_role_or_duplicate_special_ids_rejected(self):
    with self.assertRaises(ValueError):
      lab.encode_chat_turns(
          [{'role': 'tool', 'content': 'x'}], _byte_encode, _SPECIAL_IDS
      )
    with self.assertRaises(ValueError):
      lab.encode_chat_turns(
          [{'role': 'user', 'content': 'x'}],
          _byte_encode,
          {'im_start': 5, 'im_end': 5},
      )

  def test_pad_and_truncate_batch(self):
    examples = [([1, 2], [0, 1]), ([3, 4, 5, 6], [0, 1, 1, 0])]
    ids, mask = lab.pad_sft_batch(examples, max_len=3, pad_id=0)
    self.assertEqual((2, 3), ids.shape)
    self.assertEqual((2, 3), mask.shape)
    np.testing.assert_array_equal([[1, 2, 0], [3, 4, 5]], ids)
    np.testing.assert_array_equal([[0, 1, 0], [0, 1, 1]], mask)

  def test_masked_sft_loss_exact_ln2_and_zero_masked_gradients(self):
    # Two-class uniform logits give probability 0.5 for every target.
    logits = jnp.zeros((1, 4, 2), dtype=jnp.float32)
    ids = jnp.array([[0, 1, 0, 1]], dtype=jnp.int32)
    mask = jnp.array([[1, 1, 0, 1]], dtype=jnp.int32)
    loss = lab.masked_sft_loss(logits, ids, mask)
    self.assertAlmostEqual(math.log(2.0), float(loss), places=6)

    grads = jax.grad(lab.masked_sft_loss)(logits, ids, mask)
    # Position 1 predicts token 2 (masked); position 3 has no target.
    np.testing.assert_allclose(grads[0, 1], [0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(grads[0, 3], [0.0, 0.0], atol=1e-7)
    # Positions 0 and 2 predict active tokens 1 and 3.
    self.assertGreater(float(jnp.linalg.norm(grads[0, 0])), 0.0)
    self.assertGreater(float(jnp.linalg.norm(grads[0, 2])), 0.0)

  def test_all_masked_batch_returns_zero_without_nan(self):
    logits = jnp.ones((2, 3, 4), dtype=jnp.float32)
    ids = jnp.zeros((2, 3), dtype=jnp.int32)
    mask = jnp.zeros((2, 3), dtype=jnp.int32)
    self.assertEqual(0.0, float(lab.masked_sft_loss(logits, ids, mask)))

  def test_masked_sft_loss_shift_invariance_and_large_offset(self):
    # Equal 1e8 logits must yield ln(V), not 0 from float32 cancellation.
    vocab_size = 5
    large_uniform = jnp.full((1, 4, vocab_size), 1e8, dtype=jnp.float32)
    ids = jnp.array([[0, 1, 2, 3]], dtype=jnp.int32)
    mask = jnp.array([[0, 1, 1, 1]], dtype=jnp.int32)
    loss_uniform = lab.masked_sft_loss(large_uniform, ids, mask)
    self.assertAlmostEqual(
        math.log(vocab_size), float(loss_uniform), places=5
    )

    # Shifting non-uniform logits by a large exact constant leaves loss & grad invariant.
    base_logits = jnp.array(
        [[[0.0, 1.0, 2.0, -1.0, 0.0],
          [2.0, 0.0, 1.0, 0.0, -1.0],
          [-1.0, 2.0, 0.0, 1.0, 0.0],
          [0.0, 0.0, 0.0, 0.0, 0.0]]],
        dtype=jnp.float32,
    )
    shifted_logits = base_logits + 1e5
    loss_base = lab.masked_sft_loss(base_logits, ids, mask)
    loss_shifted = lab.masked_sft_loss(shifted_logits, ids, mask)
    self.assertAlmostEqual(float(loss_base), float(loss_shifted), places=5)
    grad_base = jax.grad(lab.masked_sft_loss)(base_logits, ids, mask)
    grad_shifted = jax.grad(lab.masked_sft_loss)(shifted_logits, ids, mask)
    np.testing.assert_allclose(grad_base, grad_shifted, atol=1e-5)


class ChatMaskStretchTest(unittest.TestCase):
  """After-class stretch: `packed_causal_and_loss_mask`."""

  def test_blocks_cross_document_attention_and_boundary_target(self):
    seg = jnp.array([0, 0, 0, 1, 1], dtype=jnp.int32)
    tok_mask = jnp.array([0, 1, 1, 1, 1], dtype=jnp.int32)
    attn, loss_mask = lab.packed_causal_and_loss_mask(seg, tok_mask)
    self.assertEqual((5, 5), attn.shape)
    self.assertFalse(bool(attn[3, 2]))
    self.assertTrue(bool(attn[4, 3]))
    self.assertFalse(bool(attn[0, 1]))
    # Target 3 crosses from segment 0 to 1, so loss_mask[2] must be 0.
    np.testing.assert_array_equal([1.0, 1.0, 0.0, 1.0], loss_mask)


class LoraPytreeTest(unittest.TestCase):

  def test_init_identity_and_distinct_keys_for_2d_and_stacked_3d(self):
    base = {
        'q': jnp.ones((8, 8), dtype=jnp.float32),
        'blocks': {'up': jnp.ones((2, 6, 4), dtype=jnp.float32)},
        'norm': jnp.ones((8,), dtype=jnp.float32),
        'embed': jnp.ones((10, 8), dtype=jnp.float32),
    }
    lora = lab.init_lora_tree(jax.random.key(0), base, {'q', 'up'}, rank=2)
    self.assertIsNone(lora['norm'])
    self.assertIsNone(lora['embed'])
    self.assertEqual((8, 2), lora['q']['a'].shape)
    self.assertEqual((2, 8), lora['q']['b'].shape)
    self.assertEqual((2, 6, 2), lora['blocks']['up']['a'].shape)
    self.assertEqual((2, 2, 4), lora['blocks']['up']['b'].shape)
    self.assertFalse(
        bool(jnp.allclose(lora['blocks']['up']['a'][0], lora['blocks']['up']['a'][1]))
    )
    x = jax.random.normal(jax.random.key(1), (3, 8))
    np.testing.assert_array_equal(
        x @ base['q'], lab.lora_linear(x, base['q'], lora['q'], alpha=4.0)
    )

  def test_nonzero_b_gradient_and_merge_parity(self):
    w = jax.random.normal(jax.random.key(2), (6, 5))
    x = jax.random.normal(jax.random.key(3), (4, 6))
    lora = lab.init_lora_tree(jax.random.key(4), {'w': w}, {'w'}, rank=2)
    grads = jax.grad(
        lambda ad: jnp.sum(lab.lora_linear(x, w, ad, alpha=4.0) ** 2)
    )(lora['w'])
    self.assertGreater(float(jnp.linalg.norm(grads['b'])), 0.0)

    trained = {
        'w': {
            'a': lora['w']['a'],
            'b': jax.random.normal(jax.random.key(5), (2, 5)),
        }
    }
    merged = lab.merge_lora_tree({'w': w}, trained, alpha=4.0)
    np.testing.assert_allclose(
        lab.lora_linear(x, w, trained['w'], alpha=4.0),
        x @ merged['w'],
        atol=1e-5,
    )

  def test_bf16_compute_preserves_fp32_adapter(self):
    w = jnp.ones((4, 4), dtype=jnp.bfloat16)
    x = jnp.ones((2, 4), dtype=jnp.bfloat16)
    ad = {
        'a': jnp.ones((4, 2), dtype=jnp.float32),
        'b': jnp.ones((2, 4), dtype=jnp.float32),
    }
    out = lab.lora_linear(x, w, ad, alpha=2.0)
    self.assertEqual(jnp.bfloat16, out.dtype)
    self.assertEqual(jnp.float32, ad['a'].dtype)
    self.assertEqual(jnp.float32, ad['b'].dtype)

  def test_param_count_and_memory_budget_on_abstract_shapes(self):
    base = {'w': jax.ShapeDtypeStruct((4096, 4096), jnp.bfloat16)}
    lora = {
        'w': {
            'a': jax.ShapeDtypeStruct((4096, 8), jnp.float32),
            'b': jax.ShapeDtypeStruct((8, 4096), jnp.float32),
        }
    }
    trainable, total_base, frac = lab.count_lora_params(base, lora)
    self.assertEqual(65536, trainable)
    self.assertEqual(16777216, total_base)
    self.assertAlmostEqual(65536 / 16777216, frac)
    budget = lab.lora_memory_budget(base, lora)
    self.assertEqual(
        (2 * 16777216 + 16 * 65536, 16 * 16777216), tuple(budget)
    )


class LoraPytreeStretchTest(unittest.TestCase):
  """After-class stretch: `unmerge_lora_tree`."""

  def test_unmerge_recovers_fp32_and_shows_tiny_bf16_drift(self):
    w_f32 = jax.random.normal(jax.random.key(6), (8, 8), dtype=jnp.float32)
    ad = {
        'w': {
            'a': jax.random.normal(jax.random.key(7), (8, 2)) * 0.1,
            'b': jax.random.normal(jax.random.key(8), (2, 8)) * 0.1,
        }
    }
    merged = lab.merge_lora_tree({'w': w_f32}, ad, alpha=2.0)
    restored = lab.unmerge_lora_tree(merged, ad, alpha=2.0)
    np.testing.assert_allclose(w_f32, restored['w'], atol=1e-6)

    w_bf16 = w_f32.astype(jnp.bfloat16)
    restored_bf16 = lab.unmerge_lora_tree(
        lab.merge_lora_tree({'w': w_bf16}, ad, alpha=2.0), ad, alpha=2.0
    )
    self.assertEqual(jnp.bfloat16, restored_bf16['w'].dtype)
    drift = float(
        jnp.max(
            jnp.abs(
                w_bf16.astype(jnp.float32)
                - restored_bf16['w'].astype(jnp.float32)
            )
        )
    )
    self.assertLess(drift, 0.1)


class SftTrainTest(unittest.TestCase):

  def _make_setup(self):
    k1, k2, k3 = jax.random.split(jax.random.key(10), 3)
    base = {
        'embed': jax.random.normal(k1, (6, 4)) * 0.2,
        'w_proj': jax.random.normal(k2, (4, 4)) * 0.2,
        'lm_head': jax.random.normal(k3, (4, 6)) * 0.2,
    }
    batch = {
        'ids': jnp.array([[0, 1, 2, 3], [1, 2, 4, 5]], dtype=jnp.int32),
        'mask': jnp.array([[0, 0, 1, 1], [0, 1, 1, 0]], dtype=jnp.int32),
    }
    return base, batch

  def test_lora_step_freezes_base_and_matches_merged_delta_norm(self):
    base, batch = self._make_setup()
    base_snapshot = jax.tree_util.tree_map(np.array, base)
    lora = lab.init_lora_tree(jax.random.key(11), base, {'w_proj'}, rank=2)
    tx = optax.adamw(1e-2)
    opt_state = tx.init(lora)

    new_lora, _, metrics = lab.lora_train_step(
        lora, opt_state, base, batch, _tiny_lora_forward, tx, alpha=4.0
    )
    self.assertGreater(float(metrics['grad_norm']), 0.0)
    self.assertTrue(np.isfinite(float(metrics['loss'])))
    for name in base:
      np.testing.assert_array_equal(base_snapshot[name], base[name])

    # Run a second step so both A and B have moved (A gets zero grad on step 0).
    new_lora, _, _ = lab.lora_train_step(
        new_lora, tx.init(new_lora), base, batch, _tiny_lora_forward, tx, 4.0
    )
    merged = lab.merge_lora_tree(base, new_lora, alpha=4.0)
    norm_lora = lab.effective_delta_norm(base, new_lora, alpha=4.0)
    norm_full = lab.effective_delta_norm(base, merged)
    self.assertGreater(float(norm_lora), 0.0)
    self.assertAlmostEqual(float(norm_full), float(norm_lora), places=5)

  def test_full_step_with_sft_optimizer_reduces_loss(self):
    base, batch = self._make_setup()
    tx = lab.make_sft_optimizer(peak_lr=2e-2, total_steps=12, warmup_frac=0.1)
    opt_state = tx.init(base)
    params = base
    losses = []
    for _ in range(8):
      params, opt_state, metrics = lab.full_train_step(
          params, opt_state, batch, _tiny_full_forward, tx
      )
      losses.append(float(metrics['loss']))
    self.assertLess(losses[-1], losses[0])
    self.assertGreater(float(lab.effective_delta_norm(base, params)), 0.0)

  def test_invalid_optimizer_args_rejected(self):
    with self.assertRaises(ValueError):
      lab.make_sft_optimizer(peak_lr=0.0, total_steps=10)
    with self.assertRaises(ValueError):
      lab.make_sft_optimizer(peak_lr=1e-3, total_steps=0)


class SftTrainStretchTest(unittest.TestCase):
  """After-class stretch: `partitioned_optax_train_step`."""

  def test_freezes_base_while_updating_lora_and_new_embedding_rows(self):
    k1, k2, k3, k4 = jax.random.split(jax.random.key(20), 4)
    params = {
        'embed_old': jax.random.normal(k1, (4, 3), dtype=jnp.float32) * 0.2,
        'embed_new': jax.random.normal(k2, (2, 3), dtype=jnp.float32) * 0.2,
        'w_base': jnp.eye(3, dtype=jnp.float32),
        'lora_a': jax.random.normal(k3, (3, 1), dtype=jnp.float32) * 0.3,
        'lora_b': jnp.zeros((1, 3), dtype=jnp.float32),
        'head': jax.random.normal(k4, (3, 6), dtype=jnp.float32) * 0.2,
    }
    batch = {
        'ids': jnp.array([[4, 1, 5, 2]], dtype=jnp.int32),
        'mask': jnp.array([[0, 1, 1, 1]], dtype=jnp.int32),
    }

    def forward(p, ids):
      emb = jnp.concatenate([p['embed_old'], p['embed_new']], axis=0)
      x = emb[ids]
      h = x @ p['w_base'] + (x @ p['lora_a']) @ p['lora_b']
      return h @ p['head']

    def labels(p):
      return {
          k: 'train' if k in {'embed_new', 'lora_a', 'lora_b'} else 'freeze'
          for k in p
      }

    tx = optax.adamw(1e-2)
    new_params, opt_state, _ = lab.partitioned_optax_train_step(
        params, None, batch, forward, tx, labels
    )
    new_params, _, _ = lab.partitioned_optax_train_step(
        new_params, opt_state, batch, forward, tx, labels
    )
    np.testing.assert_array_equal(params['embed_old'], new_params['embed_old'])
    np.testing.assert_array_equal(params['w_base'], new_params['w_base'])
    np.testing.assert_array_equal(params['head'], new_params['head'])
    self.assertFalse(
        bool(jnp.allclose(params['lora_b'], new_params['lora_b']))
    )
    self.assertFalse(
        bool(jnp.allclose(params['embed_new'], new_params['embed_new']))
    )


class SftEvalTest(unittest.TestCase):

  def test_normalize_and_leakage_detection(self):
    self.assertEqual('hello world', lab.normalize_answer('  Hello   World.. '))
    train = ['Solve the following math equation carefully now.']
    eval_prompts = [
        'Please solve the following math equation quickly.',
        'What is the capital of France?',
    ]
    self.assertEqual({0}, lab.detect_ngram_leakage(train, eval_prompts, n=5))
    self.assertEqual(
        {0}, lab.detect_ngram_leakage(['short prompt'], ['SHORT PROMPT.'], n=5)
    )

  def test_summarize_eval_tracks_exact_match_and_eos_separately(self):
    summary = lab.summarize_eval(
        ['42.', '10', 'yes'], ['42', '12', 'YES'], [True, False, True]
    )
    self.assertAlmostEqual(2.0 / 3.0, summary['exact_match'])
    self.assertAlmostEqual(2.0 / 3.0, summary['eos_rate'])
    self.assertAlmostEqual(1.0 / 3.0, summary['truncation_rate'])
    self.assertEqual([1.0, 0.0, 1.0], summary['per_example'])

  def test_paired_bootstrap_ci_boundaries_and_determinism(self):
    zeros = [0.0, 0.0, 0.0, 0.0]
    ones = [1.0, 1.0, 1.0, 1.0]
    key = jax.random.key(0)
    self.assertEqual((0.0, 0.0, 0.0), lab.paired_bootstrap_ci(ones, ones, key))
    self.assertEqual((1.0, 1.0, 1.0), lab.paired_bootstrap_ci(zeros, ones, key))

    a = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    b = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    ci_ab = lab.paired_bootstrap_ci(a, b, key, num_resamples=500)
    ci_ba = lab.paired_bootstrap_ci(b, a, key, num_resamples=500)
    self.assertAlmostEqual(ci_ab[0], -ci_ba[0], places=6)
    self.assertAlmostEqual(ci_ab[1], -ci_ba[2], places=5)
    self.assertAlmostEqual(ci_ab[2], -ci_ba[1], places=5)


class SftEvalStretchTest(unittest.TestCase):
  """After-class stretch: `retention_perplexity`."""

  def test_uniform_logits_give_vocab_size_perplexity(self):
    logits = jnp.zeros((2, 4, 8), dtype=jnp.float32)
    ids = jnp.zeros((2, 4), dtype=jnp.int32)
    mask = jnp.ones((2, 4), dtype=jnp.int32)
    self.assertAlmostEqual(
        8.0, float(lab.retention_perplexity(logits, ids, mask)), places=5
    )


if __name__ == '__main__':
  unittest.main()
