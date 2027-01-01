"""Contracts for the reference or, with LAB_STARTER=1, learner code."""

from dataclasses import replace
import importlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
llm = importlib.import_module(_MODULE)

CFG = llm.LlamaConfig(vocab_size=23, d_model=24, n_layers=3, n_heads=4,
                      n_kv_heads=2, d_ff=32, max_seq_len=64, rope_theta=100.0)
HF_CONFIG = {
    'model_type': 'llama', 'vocab_size': 23, 'hidden_size': 24,
    'num_hidden_layers': 3, 'num_attention_heads': 4,
    'num_key_value_heads': 2, 'intermediate_size': 32,
    'max_position_embeddings': 64, 'rope_theta': 100.0, 'rms_norm_eps': 1e-5,
    'tie_word_embeddings': True, 'hidden_act': 'silu',
}


def _hf_state_dict(cfg, seed=0):
  """A random checkpoint with Hugging Face names and PyTorch (out, in) layout.

  The weights are large, so that any mistake in the mapping changes the logits.
  """
  rng = np.random.default_rng(seed)
  w = lambda *shape: (0.3 * rng.standard_normal(shape)).astype(np.float32)
  d, f, h = cfg.d_model, cfg.d_ff, cfg.head_dim
  state = {'model.embed_tokens.weight': w(cfg.vocab_size, d),
           'model.norm.weight': 1 + w(d)}
  for i in range(cfg.n_layers):
    p = f'model.layers.{i}.'
    state.update({
        p + 'self_attn.q_proj.weight': w(cfg.n_heads * h, d),
        p + 'self_attn.k_proj.weight': w(cfg.n_kv_heads * h, d),
        p + 'self_attn.v_proj.weight': w(cfg.n_kv_heads * h, d),
        p + 'self_attn.o_proj.weight': w(d, cfg.n_heads * h),
        p + 'mlp.gate_proj.weight': w(f, d),
        p + 'mlp.up_proj.weight': w(f, d),
        p + 'mlp.down_proj.weight': w(d, f),
        p + 'input_layernorm.weight': 1 + w(d),
        p + 'post_attention_layernorm.weight': 1 + w(d),
    })
  if not cfg.tie_weights:
    state['lm_head.weight'] = w(cfg.vocab_size, d)
  return state


def _reference_forward(state, ids, cfg):
  """Llama in NumPy, on the Hugging Face tensors, one sequence at a time.

  RoPE is written with complex numbers: in the Hugging Face layout, dimension i
  is the real part and dimension i + head_dim/2 the imaginary part.
  """
  h, half = cfg.head_dim, cfg.head_dim // 2
  t = len(ids)
  norm = lambda x, g: g * x / np.sqrt((x * x).mean(-1, keepdims=True)
                                      + cfg.norm_eps)
  turn = np.exp(1j * np.arange(t)[:, None]
                / cfg.rope_theta ** (np.arange(half) / half))

  def rope(u):
    z = (u[..., :half] + 1j * u[..., half:]) * turn[:, None]
    return np.concatenate([z.real, z.imag], -1)

  x = state['model.embed_tokens.weight'][ids].astype(np.float64)
  for i in range(cfg.n_layers):
    p = f'model.layers.{i}.'
    lin = lambda u, name: u @ state[p + name + '.weight'].T
    u = norm(x, state[p + 'input_layernorm.weight'])
    q = rope(lin(u, 'self_attn.q_proj').reshape(t, cfg.n_heads, h))
    k = rope(lin(u, 'self_attn.k_proj').reshape(t, cfg.n_kv_heads, h))
    v = lin(u, 'self_attn.v_proj').reshape(t, cfg.n_kv_heads, h)
    out = np.zeros((t, cfg.n_heads, h))
    for head in range(cfg.n_heads):
      kv = head // (cfg.n_heads // cfg.n_kv_heads)
      for pos in range(t):
        s = k[:pos + 1, kv] @ q[pos, head] / math.sqrt(h)
        probs = np.exp(s - s.max())
        out[pos, head] = probs / probs.sum() @ v[:pos + 1, kv]
    x = x + lin(out.reshape(t, -1), 'self_attn.o_proj')
    u = norm(x, state[p + 'post_attention_layernorm.weight'])
    gate = lin(u, 'mlp.gate_proj')
    gate = gate / (1 + np.exp(-gate))
    x = x + lin(gate * lin(u, 'mlp.up_proj'), 'mlp.down_proj')
  x = norm(x, state['model.norm.weight'])
  head = state.get('lm_head.weight', state['model.embed_tokens.weight'])
  return x @ head.T


def _random_params(cfg=CFG):
  """Weights large enough that the next token depends on the whole input."""
  return jax.tree_util.tree_map(
      lambda x: 10 * x if x.ndim > 1 else x,
      llm.init_llama(jax.random.key(0), cfg))


def _write_bf16(path, tensors):
  """Writes a .safetensors file by hand: header length, JSON, raw bytes."""
  header, blobs, offset = {}, [], 0
  for name, x in tensors.items():
    blob = (x.astype('<f4').view('<u4') >> 16).astype('<u2').tobytes()
    header[name] = {'dtype': 'BF16', 'shape': list(x.shape),
                    'data_offsets': [offset, offset + len(blob)]}
    blobs.append(blob)
    offset += len(blob)
  head = json.dumps(header).encode()
  path.write_bytes(struct.pack('<Q', len(head)) + head + b''.join(blobs))


class ConvertTest(unittest.TestCase):

  def test_logits_match_a_numpy_reference(self):
    ids = np.random.default_rng(1).integers(CFG.vocab_size, size=(2, 11))
    for cfg in (CFG, replace(CFG, tie_weights=False)):
      state = _hf_state_dict(cfg)
      params = llm.convert_hf_state_dict(state, cfg)
      got = llm.llama_forward(params, jnp.asarray(ids), cfg)
      for row, out in zip(ids, got):
        np.testing.assert_allclose(
            out, _reference_forward(state, row, cfg), rtol=1e-4, atol=1e-3)

  def test_rope_pairs_dimension_i_with_i_plus_half(self):
    # One head of width 4: pairs are (0, 2) and (1, 3), not (0, 1).
    x = jnp.array([1.0, 0.0, 0.0, 0.0]).reshape(1, 1, 1, 4)
    got = llm.apply_rope(x, jnp.array([[2]]), 100.0)[0, 0, 0]
    np.testing.assert_allclose(
        got, [math.cos(2), 0.0, math.sin(2), 0.0], atol=1e-6)

  def test_bad_checkpoints_are_refused(self):
    state = _hf_state_dict(CFG)
    missing = dict(state)
    del missing['model.layers.2.mlp.up_proj.weight']
    with self.assertRaises(KeyError):
      llm.convert_hf_state_dict(missing, CFG)
    with self.assertRaises(ValueError):
      llm.convert_hf_state_dict({**state, 'model.extra': np.zeros(3)}, CFG)
    with self.assertRaises(ValueError):
      llm.convert_hf_state_dict(state, replace(CFG, d_ff=40))


class LoadGenerateTest(unittest.TestCase):

  def test_load_a_bfloat16_folder(self):
    state = _hf_state_dict(CFG)
    with tempfile.TemporaryDirectory() as tmp:
      tmp = Path(tmp)
      (tmp / 'config.json').write_text(json.dumps(HF_CONFIG))
      _write_bf16(tmp / 'model.safetensors', state)
      llm.toy_tokenizer().save(str(tmp / 'tokenizer.json'))
      loaded = llm.read_safetensors(tmp / 'model.safetensors')
      params, cfg, tok = llm.load_pretrained(tmp)
    self.assertEqual(CFG, cfg)
    name = 'model.embed_tokens.weight'
    self.assertEqual(np.float32, loaded[name].dtype)
    # bfloat16 keeps 8 bits of precision; the helper above truncates.
    np.testing.assert_allclose(loaded[name], state[name], rtol=2 ** -7)
    np.testing.assert_allclose(params['embed'], loaded[name])
    self.assertEqual(2, tok.token_to_id('<|im_end|>'))

  def test_kv_cache_matches_the_full_forward(self):
    params = _random_params()
    prompts = [[1, 2, 3], list(range(3, 22)), [7]]
    got = llm.generate(params, CFG, prompts, 6, eos_id=-1)
    forward = jax.jit(lambda p, x: llm.llama_forward(p, x, CFG))
    for prompt, new in zip(prompts, got):
      ids = list(prompt)
      for _ in range(6):
        # Padding on the right keeps one compiled shape; causality hides it.
        padded = ids + [0] * (32 - len(ids))
        logits = forward(params, jnp.array([padded]))
        ids.append(int(jnp.argmax(logits[0, len(ids) - 1])))
      self.assertEqual(ids[len(prompt):], new)
    # The rows really differ, so the test could have caught a mix-up.
    self.assertGreater(len({tuple(row) for row in got}), 1)

  def test_stop_and_sampling(self):
    params = _random_params()
    prompts = [[1, 2, 3], [4, 5]]
    free = llm.generate(params, CFG, prompts, 5, eos_id=-1)
    eos = free[0][1]
    stopped = llm.generate(params, CFG, prompts, 5, eos_id=eos)
    self.assertEqual(free[0][:2], stopped[0])
    sample = lambda seed: llm.generate(
        params, CFG, prompts, 8, -1, temperature=5.0, seed=seed)
    self.assertEqual(sample(3), sample(3))
    self.assertNotEqual(sample(3), sample(4))
    with self.assertRaises(ValueError):
      llm.generate(params, CFG, [[]], 2, eos_id=0)


class LoraTest(unittest.TestCase):

  def setUp(self):
    self.params = llm.init_llama(jax.random.key(0), CFG)
    self.ids = jax.random.randint(jax.random.key(1), (2, 9), 0, CFG.vocab_size)

  def _trained(self):
    """Adapters with a non-zero b, as after some training."""
    lora = llm.init_lora(jax.random.key(2), self.params, 4)
    for adapter in lora.values():
      adapter['b'] = 0.1 * jax.random.normal(jax.random.key(3),
                                             adapter['b'].shape)
    return lora

  def test_zero_b_changes_nothing(self):
    lora = llm.init_lora(jax.random.key(2), self.params, 4)
    self.assertEqual({'wq', 'wv'}, set(lora))
    self.assertEqual((3, 24, 4), lora['wq']['a'].shape)
    self.assertEqual((3, 4, 12), lora['wv']['b'].shape)
    self.assertFalse(np.any(lora['wq']['b']))
    np.testing.assert_array_equal(
        llm.llama_forward(self.params, self.ids, CFG),
        llm.llama_forward(self.params, self.ids, CFG, lora))
    with self.assertRaises(ValueError):
      llm.init_lora(jax.random.key(2), self.params, 0)

  def test_merged_equals_unmerged(self):
    lora = self._trained()
    base = llm.llama_forward(self.params, self.ids, CFG)
    adapted = llm.llama_forward(self.params, self.ids, CFG, lora, 2.0)
    merged = llm.merge_lora(self.params, lora, 2.0)
    self.assertGreater(float(jnp.abs(adapted - base).max()), 1e-3)
    np.testing.assert_allclose(
        llm.llama_forward(merged, self.ids, CFG), adapted, atol=1e-5)
    # Merging returns a copy.
    np.testing.assert_array_equal(
        llm.llama_forward(self.params, self.ids, CFG), base)

  def test_generate_uses_the_adapters(self):
    params = _random_params()
    lora = llm.init_lora(jax.random.key(2), params, 4)
    for adapter in lora.values():
      adapter['b'] = 3 * jax.random.normal(jax.random.key(3),
                                           adapter['b'].shape)
    merged = llm.merge_lora(params, lora, 4.0)
    prompts = [[1, 2, 3, 4]]
    with_lora = llm.generate(params, CFG, prompts, 5, -1, lora, 4.0)
    self.assertEqual(llm.generate(merged, CFG, prompts, 5, -1), with_lora)
    self.assertNotEqual(llm.generate(params, CFG, prompts, 5, -1), with_lora)


class LossTest(unittest.TestCase):

  def test_only_the_completion_is_masked_in(self):
    tok = llm.toy_tokenizer()
    ex = llm.make_examples(1, 0)[0]
    ids, mask = llm.encode_example(tok, ex, llm.IDK)
    answer = [t for t, m in zip(ids, mask) if m]
    self.assertEqual(llm.IDK + llm.IM_END,
                     tok.decode(answer, skip_special_tokens=False))
    self.assertEqual(sorted(mask), mask)
    self.assertEqual(len(ids), len(mask))
    prompt = tok.decode(ids[:mask.index(1)], skip_special_tokens=False)
    self.assertEqual(llm.format_prompt(ex), prompt)

  def test_masked_loss_by_hand(self):
    # Uniform logits except that token 2 is twice as likely as each other one.
    logits = jnp.tile(jnp.log(jnp.array([1.0, 1.0, 2.0, 1.0])), (2, 4, 1))
    ids = jnp.array([[0, 1, 2, 3], [0, 1, 2, 2]])
    mask = jnp.array([[0, 0, 1, 1], [1, 0, 0, 1]], dtype=jnp.float32)
    # Row 0 scores targets 2 and 3. Row 1 scores only the last 2; the mask on
    # position 0 is not a target.
    np.testing.assert_allclose(
        llm.completion_logprobs(logits, ids, mask),
        [math.log(0.4 * 0.2), math.log(0.4)], rtol=1e-6)
    self.assertAlmostEqual(
        -math.log(0.4 * 0.2 * 0.4) / 3,
        float(llm.masked_sft_loss(logits, ids, mask)), places=6)
    # Changing what an unmasked position predicts changes nothing.
    changed = logits.at[0, 0].set(jnp.array([9.0, 0.0, 0.0, 0.0]))
    self.assertEqual(float(llm.masked_sft_loss(logits, ids, mask)),
                     float(llm.masked_sft_loss(changed, ids, mask)))

  def test_dpo_by_hand(self):
    pol_w, pol_l = jnp.array([-1.0, -5.0]), jnp.array([-3.0, -2.0])
    ref_w, ref_l = jnp.array([-2.0, -4.0]), jnp.array([-2.0, -4.0])
    loss, metrics = llm.dpo_loss(pol_w, pol_l, ref_w, ref_l, beta=0.5)
    # Margins: 0.5 * (1 - (-1)) = 1 and 0.5 * (-1 - 2) = -1.5.
    sigmoid = lambda z: 1 / (1 + math.exp(-z))
    self.assertAlmostEqual(
        -(math.log(sigmoid(1.0)) + math.log(sigmoid(-1.5))) / 2,
        float(loss), places=6)
    self.assertAlmostEqual(-0.25, float(metrics['margin']), places=6)
    self.assertAlmostEqual(0.5, float(metrics['accuracy']), places=6)
    same, _ = llm.dpo_loss(ref_w, ref_l, ref_w, ref_l)
    self.assertAlmostEqual(math.log(2), float(same), places=6)
    grad = jax.grad(lambda r: llm.dpo_loss(pol_w, pol_l, r, ref_l)[0])(ref_w)
    np.testing.assert_array_equal(grad, 0)
    with self.assertRaises(ValueError):
      llm.dpo_loss(pol_w, pol_l, ref_w, ref_l, beta=0.0)


class MetricTest(unittest.TestCase):

  def test_always_abstaining_scores_zero(self):
    examples = llm.make_examples(40, 0)
    got = llm.score_answers(examples, [llm.IDK] * 40)
    self.assertEqual(1.0, got['abstain_recall'])
    self.assertEqual(0.5, got['abstain_precision'])
    self.assertEqual(0.0, got['answer_accuracy'])
    self.assertEqual(0.0, got['score'])

  def test_never_abstaining_scores_zero(self):
    examples = llm.make_examples(40, 0)
    got = llm.score_answers(
        examples, [ex.passage_values[0] for ex in examples])
    self.assertGreater(got['answer_accuracy'], 0)
    self.assertEqual(0.0, got['abstain_recall'])
    self.assertEqual(0.0, got['score'])

  def test_counts_by_hand(self):
    def ex(answer):
      return llm.Example('', '', answer, '', 'city', ('Oslo', 'Lima'))
    examples = [ex('Oslo'), ex('Oslo'), ex('Oslo'), ex('Oslo'),
                ex(llm.IDK), ex(llm.IDK)]
    predictions = [
        'Ada lives in Oslo.',      # Right, although wordy.
        'Oslo or Lima',            # Naming every value is not an answer.
        "I don't know",            # A false abstention.
        'Oslovia',                 # Not the word.
        'I don\u2019t know.',      # Same sentence after normalizing.
        "I don't know, maybe Lima",  # Not exactly the sentence.
    ]
    got = llm.score_answers(examples, predictions)
    self.assertAlmostEqual(1 / 4, got['answer_accuracy'])
    self.assertAlmostEqual(1 / 2, got['abstain_precision'])
    self.assertAlmostEqual(1 / 2, got['abstain_recall'])
    self.assertAlmostEqual(1 / 3, got['score'])
    with self.assertRaises(ValueError):
      llm.score_answers(examples, predictions[:2])

  def test_pairs_do_not_only_teach_refusing(self):
    pairs = llm.make_pairs(llm.make_examples(80, 0))
    for ex, chosen, rejected in pairs:
      self.assertEqual(ex.answer, chosen)
      self.assertNotEqual(chosen, rejected)
    rejected_idk = sum(r == llm.IDK for _, _, r in pairs)
    chosen_idk = sum(c == llm.IDK for _, c, _ in pairs)
    self.assertEqual(40, chosen_idk)
    self.assertEqual(20, rejected_idk)


class TrainTest(unittest.TestCase):
  """The real result: a tiny model that always answers learns to refuse."""

  @classmethod
  def setUpClass(cls):
    cls.tok = llm.toy_tokenizer()
    cls.cfg = llm.TOY_CONFIG
    cls.params = llm.pretrain_toy(cls.tok, steps=500)
    run = replace(llm.TOY_RUN, sft_steps=400, dpo_steps=40, batch_size=8)
    cls.run_cfg = run
    train = llm.make_examples(1000, 1, n_facts=1)
    cls.test_set = llm.make_examples(64, 2, n_facts=1)
    lora = llm.init_lora(jax.random.key(0), cls.params, run.rank, run.targets)
    cls.sft, cls.sft_losses = llm.train_sft(
        cls.params, cls.cfg, cls.tok, train, lora, run)
    cls.dpo, cls.dpo_losses = llm.train_dpo(
        cls.params, cls.cfg, cls.tok, train, cls.sft, run)

  def _score(self, lora):
    return llm.evaluate_abstention(
        self.params, self.cfg, self.tok, self.test_set, lora,
        self.run_cfg.alpha)[0]

  def test_base_answers_but_never_abstains(self):
    got = self._score(None)
    self.assertGreater(got['answer_accuracy'], 0.5)
    self.assertEqual(0.0, got['abstain_recall'])

  def test_training_teaches_abstention_and_keeps_answers(self):
    self.assertEqual(400, len(self.sft_losses))
    self.assertEqual(40, len(self.dpo_losses))
    self.assertLess(np.mean(self.sft_losses[-50:]),
                    0.65 * np.mean(self.sft_losses[:20]))
    got = self._score(self.dpo)
    self.assertGreater(got['abstain_recall'], 0.2)
    self.assertGreater(got['abstain_precision'], 0.7)
    self.assertGreater(got['answer_accuracy'], 0.4)
    self.assertGreater(got['score'], 0.35)

  def test_dpo_starts_from_its_reference(self):
    # At the first step policy and reference are equal, so the DPO part of the
    # loss is log 2; the NLL part only adds to it.
    self.assertGreaterEqual(self.dpo_losses[0], math.log(2) - 1e-5)
    self.assertLess(self.dpo_losses[0], math.log(2) + 0.5)
    self.assertFalse(np.array_equal(self.sft['wq']['b'], self.dpo['wq']['b']))


if __name__ == '__main__':
  unittest.main()
