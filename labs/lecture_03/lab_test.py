"""Contracts for the reference lab or, with LAB_STARTER=1, learner code.

The four core classes (`LossTest`, `DataPipelineTest`, `TrainLoopTest`,
`EvalAndSampleTest`) cover the in-class functions. The `*StretchTest` classes
cover the after-class functions, so a core class can pass before the stretch
work is done.
"""

import functools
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


def _tiny_cfg(vocab_size: int = 24, n_layers: int = 2) -> object:
  return lab.TransformerConfig(
      vocab_size=vocab_size,
      max_seq_len=16,
      n_layers=n_layers,
      d_model=32,
      n_heads=2,
      d_ff=64,
      tie_weights=True,
      eps=1e-5,
  )


class LossTest(unittest.TestCase):

  def test_cross_entropy_matches_optax_and_is_shift_invariant(self):
    k_z, k_y = jax.random.split(jax.random.key(0))
    logits = jax.random.normal(k_z, (3, 5, 17))
    targets = jax.random.randint(k_y, (3, 5), 0, 17, dtype=jnp.int32)
    actual = lab.cross_entropy_loss(logits, targets)
    ref = jnp.mean(
        optax.softmax_cross_entropy_with_integer_labels(logits, targets)
    )
    self.assertEqual(jnp.float32, actual.dtype)
    np.testing.assert_allclose(actual, ref, atol=1e-6)

    z_shifted = logits + 1e5
    shifted = lab.cross_entropy_loss(z_shifted, targets)
    # optax computes unshifted logsumexp(z) - z_y, which loses float32 precision
    # at 1e5 (~1/128 ULP); pass max-shifted logits for the reference value.
    z_centered = z_shifted - jnp.max(z_shifted, axis=-1, keepdims=True)
    shifted_ref = jnp.mean(
        optax.softmax_cross_entropy_with_integer_labels(z_centered, targets)
    )
    self.assertTrue(bool(jnp.isfinite(shifted)))
    np.testing.assert_allclose(shifted, shifted_ref, atol=1e-5)
    # Adding 1e5 in float32 rounds logits to ~1/128, so allow rounding slack.
    np.testing.assert_allclose(shifted, ref, atol=2e-2)

  def test_bfloat16_returns_finite_float32(self):
    logits = jax.random.normal(jax.random.key(1), (2, 4, 32), jnp.bfloat16)
    targets = jnp.zeros((2, 4), dtype=jnp.int32)
    value = lab.cross_entropy_loss(logits, targets)
    self.assertEqual(jnp.float32, value.dtype)
    self.assertTrue(bool(jnp.isfinite(value)))

  def test_masking_and_all_zero_mask(self):
    logits = jnp.array([[[2.0, 0.0, -1.0], [0.0, 0.0, 0.0]]])
    targets = jnp.array([[0, 1]], dtype=jnp.int32)
    mask = jnp.array([[False, True]])
    # Only the second token (uniform over 3) is active -> ln(3).
    np.testing.assert_allclose(
        lab.cross_entropy_loss(logits, targets, mask), math.log(3.0), atol=1e-6
    )
    zero = lab.cross_entropy_loss(logits, targets, jnp.zeros_like(targets))
    self.assertEqual(0.0, float(zero))

  def test_uniform_perplexity_and_bits_per_byte(self):
    vocab = 19
    logits = jnp.full((2, 4, vocab), 3.0)
    targets = jnp.zeros((2, 4), dtype=jnp.int32)
    ce = lab.cross_entropy_loss(logits, targets)
    np.testing.assert_allclose(ce, math.log(vocab), atol=1e-6)
    np.testing.assert_allclose(lab.perplexity(ce), float(vocab), atol=1e-5)
    self.assertAlmostEqual(
        0.75, float(lab.bits_per_byte(3.0 * math.log(2.0), 1, 4)), places=6
    )
    with self.assertRaises(ValueError):
      lab.bits_per_byte(1.0, 1, 0)


class LossStretchTest(unittest.TestCase):
  """After-class stretch: `label_smoothed_cross_entropy`."""

  def test_smoothing_zero_matches_ce_and_positive_increases_on_confident(self):
    logits = jax.random.normal(jax.random.key(2), (2, 4, 10))
    targets = jax.random.randint(jax.random.key(3), (2, 4), 0, 10)
    ce = lab.cross_entropy_loss(logits, targets)
    np.testing.assert_allclose(
        lab.label_smoothed_cross_entropy(logits, targets, smoothing=0.0),
        ce,
        atol=1e-6,
    )
    ref = jnp.mean(
        optax.softmax_cross_entropy(
            logits, optax.smooth_labels(jax.nn.one_hot(targets, 10), 0.1)
        )
    )
    np.testing.assert_allclose(
        lab.label_smoothed_cross_entropy(logits, targets, smoothing=0.1),
        ref,
        atol=1e-6,
    )
    with self.assertRaises(ValueError):
      lab.label_smoothed_cross_entropy(logits, targets, smoothing=1.2)


class DataPipelineTest(unittest.TestCase):

  def test_split_corpus_is_contiguous_and_disjoint(self):
    tokens = jnp.arange(100, dtype=jnp.int32)
    train, val = lab.split_corpus(tokens, val_fraction=0.1)
    self.assertEqual((90,), train.shape)
    self.assertEqual((10,), val.shape)
    self.assertEqual(set(), set(np.asarray(train)) & set(np.asarray(val)))
    np.testing.assert_array_equal(
        np.concatenate([np.asarray(train), np.asarray(val)]), np.arange(100)
    )

  def test_sample_batch_shift_boundary_determinism_and_jit(self):
    tokens = jnp.arange(50, dtype=jnp.int32)
    key = jax.random.key(10)
    x1, y1 = lab.sample_batch(tokens, key, batch_size=4, seq_len=8)
    self.assertEqual((4, 8), x1.shape)
    self.assertEqual((4, 8), y1.shape)
    np.testing.assert_array_equal(np.asarray(x1[:, 1:]), np.asarray(y1[:, :-1]))
    np.testing.assert_array_equal(np.asarray(x1 + 1), np.asarray(y1))

    # Same key -> identical batch; fold_in -> distinct batch; jit matches eager.
    x2, y2 = jax.jit(lab.sample_batch, static_argnums=(2, 3))(tokens, key, 4, 8)
    np.testing.assert_array_equal(np.asarray(x1), np.asarray(x2))
    np.testing.assert_array_equal(np.asarray(y1), np.asarray(y2))
    x3, _ = lab.sample_batch(tokens, jax.random.fold_in(key, 1), 4, 8)
    self.assertFalse(bool(jnp.array_equal(x1, x3)))

    # Tightest valid length: seq_len + 1 -> only start index 0.
    short = jnp.array([10, 20, 30, 40], dtype=jnp.int32)
    sx, sy = lab.sample_batch(short, key, batch_size=3, seq_len=3)
    np.testing.assert_array_equal(
        np.asarray(sx), np.tile([10, 20, 30], (3, 1))
    )
    np.testing.assert_array_equal(
        np.asarray(sy), np.tile([20, 30, 40], (3, 1))
    )
    with self.assertRaises(ValueError):
      lab.sample_batch(short, key, batch_size=1, seq_len=4)

  def test_iter_eval_batches_non_overlapping(self):
    tokens = jnp.arange(20, dtype=jnp.int32)
    x, y = lab.iter_eval_batches(tokens, batch_size=2, seq_len=4)
    # 19 prediction targets -> 4 full seqs of 4 -> 2 batches of 2.
    self.assertEqual((2, 2, 4), x.shape)
    self.assertEqual((2, 2, 4), y.shape)
    np.testing.assert_array_equal(np.asarray(x).ravel(), np.arange(16))
    np.testing.assert_array_equal(np.asarray(y).ravel(), np.arange(1, 17))


class DataPipelineStretchTest(unittest.TestCase):
  """After-class stretch: `pack_documents`."""

  def test_pack_documents_inserts_eod_after_each(self):
    packed = lab.pack_documents([[1, 2], [], [3, 4, 5]], eod_id=256)
    self.assertEqual(jnp.int32, packed.dtype)
    np.testing.assert_array_equal(
        np.asarray(packed), np.array([1, 2, 256, 256, 3, 4, 5, 256], np.int32)
    )


class TrainLoopTest(unittest.TestCase):

  def test_train_n_steps_matches_sequential_steps(self):
    cfg = _tiny_cfg(vocab_size=16, n_layers=1)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-3))
    tokens = jax.random.randint(
        jax.random.key(99), (64,), 0, cfg.vocab_size, dtype=jnp.int32
    )
    step_fn = lab.make_train_step(tx, cfg)
    n_steps = 5
    train_n = lab.make_train_n_steps(step_fn, 2, 8, n_steps)

    st_scan = lab.init_train_state(jax.random.key(5), cfg, tx)
    init_key_data = np.asarray(jax.random.key_data(st_scan.key)).copy()
    st_scan, scan_metrics = train_n(st_scan, tokens)

    st_seq = lab.init_train_state(jax.random.key(5), cfg, tx)
    seq_losses = []
    for _ in range(n_steps):
      bk = jax.random.fold_in(st_seq.key, st_seq.step)
      bx, by = lab.sample_batch(tokens, bk, 2, 8)
      st_seq, m = step_fn(st_seq, bx, by)
      seq_losses.append(m['loss'])

    self.assertEqual(n_steps, int(st_scan.step))
    np.testing.assert_array_equal(
        init_key_data, np.asarray(jax.random.key_data(st_scan.key))
    )
    self.assertEqual((n_steps,), scan_metrics['loss'].shape)
    self.assertEqual((n_steps,), scan_metrics['grad_norm'].shape)
    np.testing.assert_allclose(
        scan_metrics['loss'], jnp.stack(seq_losses), atol=1e-5
    )
    for a, b in zip(
        jax.tree_util.tree_leaves(st_scan.params),
        jax.tree_util.tree_leaves(st_seq.params),
    ):
      np.testing.assert_allclose(a, b, atol=1e-5)

  def test_loss_drops_on_fixed_batch(self):
    cfg = _tiny_cfg(vocab_size=16, n_layers=1)
    tx = optax.adamw(1e-2, weight_decay=0.0)
    state = lab.init_train_state(jax.random.key(6), cfg, tx)
    x = jnp.array([[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]])
    y = jnp.array([[2, 3, 4, 5, 6, 7, 8, 9], [7, 6, 5, 4, 3, 2, 1, 0]])
    step_fn = lab.make_train_step(tx, cfg)
    _, metrics = jax.jit(
        lambda s: jax.lax.scan(lambda st, _: step_fn(st, x, y), s, None, 50)
    )(state)
    self.assertLess(float(metrics['loss'][-1]), float(metrics['loss'][0]))


class TrainLoopStretchTest(unittest.TestCase):
  """After-class stretch: `make_accum_train_step`."""

  def test_gradient_accumulation_matches_full_batch_step(self):
    cfg = _tiny_cfg(vocab_size=16, n_layers=1)
    tx = optax.adamw(1e-3, weight_decay=0.01)
    st_acc = lab.init_train_state(jax.random.key(21), cfg, tx)
    st_full = lab.init_train_state(jax.random.key(21), cfg, tx)
    xs = jax.random.randint(jax.random.key(22), (3, 2, 6), 0, cfg.vocab_size)
    ys = jax.random.randint(jax.random.key(23), (3, 2, 6), 0, cfg.vocab_size)

    acc_step = lab.make_accum_train_step(tx, cfg, n_micro=3)
    full_step = lab.make_train_step(tx, cfg)
    st_acc, m_acc = acc_step(st_acc, xs, ys)
    st_full, m_full = full_step(st_full, xs.reshape(6, 6), ys.reshape(6, 6))

    np.testing.assert_allclose(m_acc['loss'], m_full['loss'], atol=1e-5)
    np.testing.assert_allclose(
        m_acc['grad_norm'], m_full['grad_norm'], atol=1e-5
    )
    for a, b in zip(
        jax.tree_util.tree_leaves(st_acc.params),
        jax.tree_util.tree_leaves(st_full.params),
    ):
      np.testing.assert_allclose(a, b, atol=1e-5)


class EvalAndSampleTest(unittest.TestCase):

  def test_init_loss_near_ln_vocab_and_evaluate(self):
    cfg = _tiny_cfg(vocab_size=256, n_layers=1)
    params = lab.init_params(jax.random.key(30), cfg)
    tokens = jax.random.randint(jax.random.key(31), (100,), 0, cfg.vocab_size)
    val_x, val_y = lab.iter_eval_batches(tokens, batch_size=2, seq_len=8)
    metrics = lab.evaluate(params, val_x, val_y, cfg)
    target_loss = math.log(cfg.vocab_size)
    self.assertAlmostEqual(
        target_loss, float(metrics['loss']), delta=0.1 * target_loss
    )
    np.testing.assert_allclose(
        metrics['ppl'], math.exp(float(metrics['loss'])), rtol=1e-5
    )

  def test_sample_next_token_greedy_top_k_and_temperature(self):
    logits = jnp.array([0.0, 0.5, 1.0, 2.5, 1.5, -0.5])
    greedy = lab.sample_next_token(jax.random.key(0), logits, temperature=0.0)
    self.assertEqual(3, int(greedy))
    self.assertEqual(jnp.int32, greedy.dtype)
    for seed in range(5):
      tk1 = lab.sample_next_token(
          jax.random.key(seed), logits, temperature=1.0, top_k=1
      )
      self.assertEqual(int(greedy), int(tk1))

    keys = jax.random.split(jax.random.key(40), 1000)
    tk2 = np.asarray(
        jax.vmap(lambda k: lab.sample_next_token(k, logits, 1.0, top_k=2))(keys)
    )
    self.assertTrue(set(tk2.tolist()).issubset({3, 4}))

    def entropy(samples):
      counts = np.bincount(samples, minlength=logits.shape[0])
      probs = counts[counts > 0] / counts.sum()
      return float(-np.sum(probs * np.log(probs)))

    low_t = np.asarray(
        jax.vmap(lambda k: lab.sample_next_token(k, logits, temperature=0.2))(
            keys
        )
    )
    high_t = np.asarray(
        jax.vmap(lambda k: lab.sample_next_token(k, logits, temperature=2.5))(
            keys
        )
    )
    self.assertLess(entropy(low_t), entropy(high_t) - 0.5)

  def test_generate_fixed_buffer_and_traces_once(self):
    cfg = _tiny_cfg(vocab_size=24, n_layers=1)
    params = lab.init_params(jax.random.key(50), cfg)
    prompt = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
    traces = 0

    @functools.partial(
        jax.jit,
        static_argnames=('max_new_tokens', 'temperature', 'top_k'),
    )
    def run(p, pr, k, max_new_tokens, temperature, top_k):
      nonlocal traces
      traces += 1
      return lab.generate(
          p, pr, cfg, k, max_new_tokens, temperature=temperature, top_k=top_k
      )

    out_greedy = run(params, prompt, jax.random.key(0), 5, 0.0, 0)
    out_greedy_2 = run(params, prompt, jax.random.key(1), 5, 0.0, 0)
    self.assertEqual(1, traces)
    self.assertEqual((9,), out_greedy.shape)
    np.testing.assert_array_equal(np.asarray(prompt), np.asarray(out_greedy[:4]))
    np.testing.assert_array_equal(
        np.asarray(out_greedy), np.asarray(out_greedy_2)
    )

    out_tk1 = lab.generate(
        params, prompt, cfg, jax.random.key(2), 5, temperature=1.0, top_k=1
    )
    np.testing.assert_array_equal(np.asarray(out_greedy), np.asarray(out_tk1))
    with self.assertRaises(ValueError):
      lab.generate(params, prompt, cfg, jax.random.key(0), cfg.max_seq_len)


class EvalAndSampleStretchTest(unittest.TestCase):
  """After-class stretch: `overfit_single_batch_check`."""

  def test_tiny_model_overfits_single_batch_below_0_1(self):
    cfg = _tiny_cfg(vocab_size=24, n_layers=1)
    tx = optax.adamw(1e-2, weight_decay=0.0)
    init_loss, final_loss = lab.overfit_single_batch_check(
        jax.random.key(77), cfg, tx, n_steps=150
    )
    self.assertAlmostEqual(math.log(24), init_loss, delta=0.5)
    self.assertLess(final_loss, 0.1)


if __name__ == '__main__':
  unittest.main()
