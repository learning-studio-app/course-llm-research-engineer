"""Lecture 3: starter exercises for the LM objective and jitted training loop."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

Params = dict[str, Any]


# ---------------------------------------------------------------------------
# Provided from Lecture 2 (ready to use so this lab runs standalone).
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TransformerConfig:
  """Structural hyperparameters for a bias-free GPT-2-style decoder."""

  vocab_size: int
  max_seq_len: int
  n_layers: int
  d_model: int
  n_heads: int
  d_ff: int
  tie_weights: bool = True
  eps: float = 1e-5


def _init_block(key: jax.Array, cfg: TransformerConfig) -> dict[str, jax.Array]:
  k_q, k_k, k_v, k_o, k_up, k_dn = jax.random.split(key, 6)
  d, f = cfg.d_model, cfg.d_ff
  s_d = 0.02
  s_res = 0.02 / math.sqrt(2.0 * cfg.n_layers)
  return {
      'ln1_g': jnp.ones((d,), dtype=jnp.float32),
      'ln1_b': jnp.zeros((d,), dtype=jnp.float32),
      'wq': jax.random.normal(k_q, (d, d), dtype=jnp.float32) * s_d,
      'wk': jax.random.normal(k_k, (d, d), dtype=jnp.float32) * s_d,
      'wv': jax.random.normal(k_v, (d, d), dtype=jnp.float32) * s_d,
      'wo': jax.random.normal(k_o, (d, d), dtype=jnp.float32) * s_res,
      'ln2_g': jnp.ones((d,), dtype=jnp.float32),
      'ln2_b': jnp.zeros((d,), dtype=jnp.float32),
      'w_up': jax.random.normal(k_up, (d, f), dtype=jnp.float32) * s_d,
      'w_down': jax.random.normal(k_dn, (f, d), dtype=jnp.float32) * s_res,
  }


def init_params(key: jax.Array, cfg: TransformerConfig) -> Params:
  """Initializes Lecture 2 Transformer parameters with stacked blocks."""
  if cfg.d_model % cfg.n_heads != 0:
    raise ValueError('d_model must be divisible by n_heads')
  k_te, k_pe, k_blk, k_head = jax.random.split(key, 4)
  v, s, d, n_layers = cfg.vocab_size, cfg.max_seq_len, cfg.d_model, cfg.n_layers
  blocks = jax.vmap(lambda k: _init_block(k, cfg))(
      jax.random.split(k_blk, n_layers)
  )
  params: Params = {
      'wte': jax.random.normal(k_te, (v, d), dtype=jnp.float32) * 0.02,
      'wpe': jax.random.normal(k_pe, (s, d), dtype=jnp.float32) * 0.02,
      'blocks': blocks,
      'ln_f_g': jnp.ones((d,), dtype=jnp.float32),
      'ln_f_b': jnp.zeros((d,), dtype=jnp.float32),
  }
  if not cfg.tie_weights:
    params['lm_head'] = (
        jax.random.normal(k_head, (d, v), dtype=jnp.float32) * 0.02
    )
  return params


def _layer_norm(
    x: jax.Array, gamma: jax.Array, beta: jax.Array, eps: float
) -> jax.Array:
  mean = jnp.mean(x, axis=-1, keepdims=True)
  var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
  return gamma * (x - mean) * jax.lax.rsqrt(var + eps) + beta


def _causal_mha(
    bp: dict[str, jax.Array], x: jax.Array, n_heads: int, mask: jax.Array
) -> jax.Array:
  t, d = x.shape
  d_h = d // n_heads
  split = lambda u: u.reshape(t, n_heads, d_h).transpose(1, 0, 2)
  q, k, v = split(x @ bp['wq']), split(x @ bp['wk']), split(x @ bp['wv'])
  scores = jnp.einsum('htd,hsd->hts', q, k) / math.sqrt(d_h)
  scores = jnp.where(mask[None, :, :], scores, -jnp.inf)
  probs = jax.nn.softmax(scores, axis=-1)
  ctx = jnp.einsum('hts,hsd->htd', probs, v).transpose(1, 0, 2).reshape(t, d)
  return ctx @ bp['wo']


def forward_single(
    params: Params, ids: jax.Array, cfg: TransformerConfig
) -> jax.Array:
  """Runs one sequence ids (T,) through the stacked Transformer -> (T, V)."""
  t = ids.shape[0]
  x = params['wte'][ids] + params['wpe'][jnp.arange(t)]
  mask = jnp.tril(jnp.ones((t, t), dtype=jnp.bool_))

  def body(h: jax.Array, bp: dict[str, jax.Array]):
    h = h + _causal_mha(
        bp, _layer_norm(h, bp['ln1_g'], bp['ln1_b'], cfg.eps), cfg.n_heads, mask
    )
    m = _layer_norm(h, bp['ln2_g'], bp['ln2_b'], cfg.eps)
    h = h + jax.nn.gelu(m @ bp['w_up'], approximate=False) @ bp['w_down']
    return h, None

  x, _ = jax.lax.scan(body, x, params['blocks'])
  x = _layer_norm(x, params['ln_f_g'], params['ln_f_b'], cfg.eps)
  return x @ params['wte'].T if cfg.tie_weights else x @ params['lm_head']


def forward(
    params: Params, ids: jax.Array, cfg: TransformerConfig
) -> jax.Array:
  """Batched forward pass: ids (B, T) -> logits (B, T, V)."""
  return jax.vmap(lambda seq: forward_single(params, seq, cfg))(ids)


def loss_fn(
    params: Params, x: jax.Array, y: jax.Array, cfg: TransformerConfig
) -> jax.Array:
  """Computes next-token cross-entropy loss for a batch (x, y)."""
  return cross_entropy_loss(forward(params, x, cfg), y)


# ---------------------------------------------------------------------------
# 3.1: Stable cross-entropy loss, masking and perplexity.
# ---------------------------------------------------------------------------
def cross_entropy_loss(
    logits: jax.Array,
    targets: jax.Array,
    mask: jax.Array | None = None,
) -> jax.Array:
  """Returns mean next-token cross-entropy in nats (float32).

  Upcast logits (..., V) to float32, compute lse(z) - z_y using the max-shifted
  log-sum-exp trick and jnp.take_along_axis (no one-hot allocation). When mask
  is provided, return sum(per_token * mask) / max(sum(mask), 1.0).
  """
  raise NotImplementedError('cross_entropy_loss')


def perplexity(loss_nats: jax.Array | float) -> jax.Array:
  """Returns perplexity exp(loss_nats)."""
  raise NotImplementedError('perplexity')


def bits_per_byte(
    loss_nats: float | jax.Array, n_tokens: int, n_bytes: int
) -> float | jax.Array:
  """Returns (loss_nats / ln 2) * (n_tokens / n_bytes).

  Reject n_tokens < 0 or n_bytes <= 0 with ValueError.
  """
  raise NotImplementedError('bits_per_byte')


def label_smoothed_cross_entropy(
    logits: jax.Array, targets: jax.Array, smoothing: float = 0.1
) -> jax.Array:
  """Cross-entropy mixing one-hot target with uniform distribution in float32.

  With smoothing == 0.0, matches cross_entropy_loss. Reject smoothing outside
  [0.0, 1.0] with ValueError.
  """
  raise NotImplementedError('label_smoothed_cross_entropy')


# ---------------------------------------------------------------------------
# 3.2: Deterministic batching and splits.
# ---------------------------------------------------------------------------
def split_corpus(
    tokens: jax.Array, val_fraction: float = 0.1
) -> tuple[jax.Array, jax.Array]:
  """Splits 1D tokens contiguously at int(len(tokens) * (1 - val_fraction))."""
  raise NotImplementedError('split_corpus')


def sample_batch(
    tokens: jax.Array, key: jax.Array, batch_size: int, seq_len: int
) -> tuple[jax.Array, jax.Array]:
  """Samples batch_size random shifted (x, y) pairs of shape (B, T).

  Start indices are uniform in [0, len(tokens) - seq_len - 1]. Must work inside
  jax.jit with static_argnums=(2, 3). Reject invalid lengths with ValueError.
  """
  raise NotImplementedError('sample_batch')


def iter_eval_batches(
    tokens: jax.Array, batch_size: int, seq_len: int
) -> tuple[jax.Array, jax.Array]:
  """Returns deterministic non-overlapping (x, y) of shape (n_batches, B, T)."""
  raise NotImplementedError('iter_eval_batches')


def pack_documents(
    doc_token_lists: Sequence[Sequence[int]], eod_id: int
) -> jax.Array:
  """Concatenates token sequences into one flat int32 array with eod_id after each."""
  raise NotImplementedError('pack_documents')


# ---------------------------------------------------------------------------
# 3.3: Jitted train_step and scanned multi-step loop.
# ---------------------------------------------------------------------------
class TrainState(NamedTuple):
  """Immutable training state pytree threaded through train_step."""

  params: Params
  opt_state: optax.OptState
  step: jax.Array
  key: jax.Array


def init_train_state(
    key: jax.Array, cfg: TransformerConfig, tx: optax.GradientTransformation
) -> TrainState:
  """Initializes params, opt_state, int32 step=0, and a constant loop key."""
  raise NotImplementedError('init_train_state')


def make_train_step(
    tx: optax.GradientTransformation, cfg: TransformerConfig
) -> Callable[
    [TrainState, jax.Array, jax.Array], tuple[TrainState, dict[str, jax.Array]]
]:
  """Returns an un-jitted step_fn(state, x, y) -> (new_state, metrics).

  Use jax.value_and_grad, tx.update(grads, opt_state, params), and
  optax.apply_updates. Increment state.step by 1, keep state.key unchanged, and
  return metrics {'loss': loss, 'grad_norm': optax.global_norm(grads)}.
  """
  raise NotImplementedError('make_train_step')


def make_train_n_steps(
    step_fn: Callable[
        [TrainState, jax.Array, jax.Array],
        tuple[TrainState, dict[str, jax.Array]],
    ],
    batch_size: int,
    seq_len: int,
    n_steps: int,
) -> Callable[[TrainState, jax.Array], tuple[TrainState, dict[str, jax.Array]]]:
  """Returns a jitted function (donate_argnums=(0,)) running n_steps via scan.

  Derive each step's batch key with jax.random.fold_in(state.key, state.step)
  and return (new_state, stacked_metrics) where metrics leaves have shape
  (n_steps,). Reject n_steps <= 0 with ValueError.
  """
  raise NotImplementedError('make_train_n_steps')


def make_accum_train_step(
    tx: optax.GradientTransformation, cfg: TransformerConfig, n_micro: int
) -> Callable[
    [TrainState, jax.Array, jax.Array], tuple[TrainState, dict[str, jax.Array]]
]:
  """Returns an un-jitted step scanning over (n_micro, B, T) micro-batches.

  Average loss and gradients across micro-batches, apply one optimizer update,
  increment step by 1, and leave state.key unchanged.
  """
  raise NotImplementedError('make_accum_train_step')


# ---------------------------------------------------------------------------
# 3.4: Evaluation, overfit-one-batch and top-k sampling.
# ---------------------------------------------------------------------------
def evaluate(
    params: Params, val_x: jax.Array, val_y: jax.Array, cfg: TransformerConfig
) -> dict[str, jax.Array]:
  """Scans over (n_batches, B, T) validation batches and returns loss and ppl."""
  raise NotImplementedError('evaluate')


def sample_next_token(
    key: jax.Array,
    logits: jax.Array,
    temperature: float = 1.0,
    top_k: int = 0,
) -> jax.Array:
  """Samples one int32 token ID using greedy (temperature <= 0) or top-k."""
  raise NotImplementedError('sample_next_token')


def generate(
    params: Params,
    prompt_ids: jax.Array,
    cfg: TransformerConfig,
    key: jax.Array,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int = 0,
) -> jax.Array:
  """Autoregressively extends prompt_ids (T0,) inside a fixed-size scan buffer."""
  raise NotImplementedError('generate')


def overfit_single_batch_check(
    key: jax.Array,
    cfg: TransformerConfig,
    tx: optax.GradientTransformation,
    n_steps: int = 200,
) -> tuple[float, float]:
  """Trains a tiny model on one fixed batch and returns (initial_loss, final_loss)."""
  raise NotImplementedError('overfit_single_batch_check')
