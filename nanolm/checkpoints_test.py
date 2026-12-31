"""End-to-end phase checkpoint tests for the integrated NanoLM codebase.

Verifies the full progression across the course:
  1. Real public-domain text BPE tokenization, compression, and disjoint splits.
  2. Modern Transformer forward pass (RMSNorm, RoPE, QK-Norm, SwiGLU, GQA),
     causality, and shift-invariant CE + z-loss numerics.
  3. Multi-seed training on real text with strictly held-out validation loss
     dropping on every seed.
  4. KV-cached vs uncached autoregressive decoding parity (greedy & sampled).
  5. Disk checkpoint serialize/restore bitwise parity and NaN rejection.
"""

from __future__ import annotations

import importlib
import os
import pathlib
import sys
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

_PKG = os.environ.get('NANOLM_PACKAGE') or __package__
if _PKG:
  nanolm_model = importlib.import_module(f'{_PKG}.model')
  nanolm_serve = importlib.import_module(f'{_PKG}.serve')
  nanolm_tokenizer = importlib.import_module(f'{_PKG}.tokenizer')
  nanolm_train = importlib.import_module(f'{_PKG}.train')
else:
  _repo_root = str(pathlib.Path(__file__).resolve().parent.parent)
  if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)
  nanolm_model = importlib.import_module('nanolm.model')
  nanolm_serve = importlib.import_module('nanolm.serve')
  nanolm_tokenizer = importlib.import_module('nanolm.tokenizer')
  nanolm_train = importlib.import_module('nanolm.train')


class NanoLMCheckpointsTest(unittest.TestCase):

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    cls.corpus = nanolm_tokenizer.load_corpus()
    cls.train_text, cls.val_text = nanolm_tokenizer.split_corpus(
        cls.corpus, val_fraction=0.2
    )
    cls.tok = nanolm_tokenizer.train_bpe(cls.train_text, vocab_size=360)
    cls.train_ids = np.asarray(cls.tok.encode(cls.train_text), dtype=np.int32)
    cls.val_ids = np.asarray(cls.tok.encode(cls.val_text), dtype=np.int32)

  def test_phase1_real_text_bpe_roundtrip_and_compression(self):
    # Bundled corpus is ~10 KB of prose with strictly disjoint train/val text.
    self.assertGreaterEqual(len(self.corpus.encode('utf-8')), 8000)
    train_paras = set(self.train_text.split('\n\n'))
    val_paras = set(self.val_text.split('\n\n'))
    self.assertTrue(train_paras.isdisjoint(val_paras))

    # BPE must compress real text and reconstruct held-out text losslessly.
    self.assertGreater(self.tok.vocab_size, 300)
    raw_val_bytes = len(self.val_text.encode('utf-8'))
    self.assertLess(len(self.val_ids), int(0.8 * raw_val_bytes))
    self.assertEqual(self.tok.decode(self.val_ids.tolist()), self.val_text)

    # Tokenizer round-trips through dict serialization.
    restored = nanolm_tokenizer.BPETokenizer.from_dict(self.tok.to_dict())
    self.assertEqual(restored.encode(self.val_text), self.val_ids.tolist())

  def test_phase2_modern_transformer_causality_and_shifted_ce(self):
    cfg = nanolm_model.NanoLMConfig(
        vocab_size=self.tok.vocab_size,
        d_model=32,
        n_layers=2,
        n_q_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=64,
    )
    params = nanolm_model.init_params(jax.random.key(0), cfg)
    self.assertGreater(nanolm_model.count_params(params), 0)

    tokens = jnp.asarray([self.train_ids[:16]], dtype=jnp.int32)
    logits = nanolm_model.forward(params, tokens, cfg)
    self.assertEqual(logits.shape, (1, 16, cfg.vocab_size))
    self.assertTrue(bool(jnp.all(jnp.isfinite(logits))))

    # Causality: mutating token 10 must not alter logits at positions 0..9.
    mutated = tokens.at[0, 10].set((tokens[0, 10] + 1) % cfg.vocab_size)
    logits_mut = nanolm_model.forward(params, mutated, cfg)
    np.testing.assert_allclose(logits[:, :10, :], logits_mut[:, :10, :], atol=1e-6)
    self.assertGreater(
        float(jnp.max(jnp.abs(logits[:, 10:, :] - logits_mut[:, 10:, :]))), 1e-4
    )

    # Shifted CE invariance under large constant offsets (z-loss tracks raw LSE).
    # Compare against the same fp32-rounded values (removing input quantization
    # error from adding 1e6 in fp32) AND verify uniform 1e8 logits -> log(V).
    targets = jnp.asarray([self.train_ids[1:17]], dtype=jnp.int32)
    shifted_logits = logits + 1e6
    centered_logits = shifted_logits - jnp.max(
        shifted_logits, axis=-1, keepdims=True
    )
    _, ce_base, z_base = nanolm_train.shifted_ce_and_z_loss(
        centered_logits, targets, z_loss_weight=1e-4
    )
    _, ce_shift, z_shift = nanolm_train.shifted_ce_and_z_loss(
        shifted_logits, targets, z_loss_weight=1e-4
    )
    self.assertAlmostEqual(float(ce_base), float(ce_shift), places=5)
    self.assertGreater(float(z_shift), float(z_base) + 1e6)

    huge_uniform = jnp.full((1, 4, cfg.vocab_size), 1e8, dtype=jnp.float32)
    _, ce_uniform, _ = nanolm_train.shifted_ce_and_z_loss(
        huge_uniform, jnp.zeros((1, 4), dtype=jnp.int32), z_loss_weight=0.0
    )
    self.assertAlmostEqual(
        float(ce_uniform), float(np.log(cfg.vocab_size)), places=5
    )

  def test_phase3_to_5_multiseed_training_decode_and_checkpoint_parity(self):
    model_cfg = nanolm_model.NanoLMConfig(
        vocab_size=self.tok.vocab_size,
        d_model=48,
        n_layers=2,
        n_q_heads=4,
        n_kv_heads=2,
        d_ff=96,
        max_seq_len=64,
    )
    train_cfg = nanolm_train.TrainConfig(
        learning_rate=6e-3,
        weight_decay=0.01,
        warmup_steps=10,
        total_steps=90,
        batch_size=8,
        seq_len=24,
        z_loss_weight=1e-4,
    )

    # Phase 3: Held-out validation loss drops reliably across 2 independent seeds.
    runs = nanolm_train.multi_seed_train(
        self.train_ids, self.val_ids, model_cfg, train_cfg, seeds=(0, 1)
    )
    self.assertEqual(len(runs), 2)
    for state, hist in runs:
      self.assertEqual(int(state.step), train_cfg.total_steps)
      self.assertLess(hist['final_train_loss'], hist['init_train_loss'] - 0.5)
      self.assertLess(hist['final_val_loss'], hist['init_val_loss'] - 0.25)

    trained_state = runs[0][0]

    # Phase 4: Cached vs uncached decode parity (greedy and temperature-sampled).
    prompt = self.val_ids[:10].tolist()
    greedy_parity = nanolm_serve.verify_decode_parity(
        trained_state.params,
        prompt,
        model_cfg,
        max_new_tokens=10,
        temperature=0.0,
    )
    self.assertTrue(greedy_parity.tokens_match)
    self.assertLess(greedy_parity.max_logit_diff, 1e-4)

    sampled_parity = nanolm_serve.verify_decode_parity(
        trained_state.params,
        prompt,
        model_cfg,
        max_new_tokens=10,
        temperature=0.8,
        key=jax.random.key(42),
    )
    self.assertTrue(sampled_parity.tokens_match)
    self.assertLess(sampled_parity.max_logit_diff, 1e-4)

    # Phase 5: Real disk serialize/restore bitwise parity + NaN rejection.
    with tempfile.TemporaryDirectory() as tmpdir:
      ckpt_path = nanolm_train.save_checkpoint(
          pathlib.Path(tmpdir) / 'nanolm_step90.npz',
          trained_state,
          model_cfg,
          tokenizer=self.tok,
      )
      self.assertTrue(ckpt_path.exists())
      restored_state, restored_cfg, restored_tok = nanolm_train.load_checkpoint(
          ckpt_path
      )
      self.assertEqual(restored_cfg, model_cfg)
      self.assertIsNotNone(restored_tok)
      assert restored_tok is not None
      self.assertEqual(restored_tok.merges, self.tok.merges)
      self.assertEqual(int(restored_state.step), int(trained_state.step))

      orig_leaves = jax.tree_util.tree_leaves(trained_state)
      rest_leaves = jax.tree_util.tree_leaves(restored_state)
      self.assertEqual(len(orig_leaves), len(rest_leaves))
      for a, b in zip(orig_leaves, rest_leaves):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

      # Identical logits and identical next training step after restore.
      batch_x = jnp.asarray([self.val_ids[:16]], dtype=jnp.int32)
      batch_y = jnp.asarray([self.val_ids[1:17]], dtype=jnp.int32)
      logits_a = nanolm_model.forward(trained_state.params, batch_x, model_cfg)
      logits_b = nanolm_model.forward(
          restored_state.params, batch_x, restored_cfg
      )
      np.testing.assert_array_equal(np.asarray(logits_a), np.asarray(logits_b))

      step_fn = nanolm_train.make_train_step(model_cfg, train_cfg)
      next_a, _ = step_fn(trained_state, batch_x, batch_y)
      next_b, _ = step_fn(restored_state, batch_x, batch_y)
      for a, b in zip(
          jax.tree_util.tree_leaves(next_a), jax.tree_util.tree_leaves(next_b)
      ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

      # Saving or loading a checkpoint with a NaN leaf must fail loudly.
      corrupt_params = dict(trained_state.params)
      corrupt_params['final_norm_g'] = trained_state.params['final_norm_g'].at[
          0
      ].set(jnp.nan)
      corrupt_state = trained_state._replace(params=corrupt_params)
      with self.assertRaises(ValueError):
        nanolm_train.save_checkpoint(
            pathlib.Path(tmpdir) / 'corrupt.npz', corrupt_state, model_cfg
        )

      # Corrupt the saved archive directly to ensure load_checkpoint also rejects NaN.
      with np.load(ckpt_path, allow_pickle=False) as archive:
        corrupted_arrays = {k: archive[k] for k in archive.files}
      corrupted_arrays['params.final_norm_g'] = corrupted_arrays[
          'params.final_norm_g'
      ].copy()
      corrupted_arrays['params.final_norm_g'][0] = np.nan
      corrupt_disk_path = pathlib.Path(tmpdir) / 'corrupt_disk.npz'
      np.savez(corrupt_disk_path, allow_pickle=False, **corrupted_arrays)
      with self.assertRaises(ValueError):
        nanolm_train.load_checkpoint(corrupt_disk_path)


if __name__ == '__main__':
  try:
    from absl.testing import absltest  # pylint: disable=g-import-not-at-top

    absltest.main()
  except ImportError:
    unittest.main()
