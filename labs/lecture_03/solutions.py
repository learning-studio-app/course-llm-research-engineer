"""Lecture 3: reference solutions for the LM objective and jitted training loop."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import functools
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
  """Returns mean next-token cross-entropy in nats (float32)."""
  logits_f32 = logits.astype(jnp.float32)
  m = jnp.max(logits_f32, axis=-1, keepdims=True)
  shifted = logits_f32 - m
  lse_shifted = jnp.log(jnp.sum(jnp.exp(shifted), axis=-1))
  target_shifted = jnp.take_along_axis(
      shifted, targets[..., None], axis=-1
  )[..., 0]
  per_token = lse_shifted - target_shifted
  if mask is None:
    return jnp.mean(per_token)
  w = mask.astype(jnp.float32)
  return jnp.sum(per_token * w) / jnp.maximum(jnp.sum(w), 1.0)


def perplexity(loss_nats: jax.Array | float) -> jax.Array:
  """Returns perplexity exp(loss_nats)."""
  return jnp.exp(loss_nats)


def bits_per_byte(
    loss_nats: float | jax.Array, n_tokens: int, n_bytes: int
) -> float | jax.Array:
  """Returns (loss_nats / ln 2) * (n_tokens / n_bytes)."""
  if n_tokens < 0 or n_bytes <= 0:
    raise ValueError('Expected n_tokens >= 0 and n_bytes > 0')
  return (loss_nats / math.log(2.0)) * (n_tokens / n_bytes)


def label_smoothed_cross_entropy(
    logits: jax.Array, targets: jax.Array, smoothing: float = 0.1
) -> jax.Array:
  """Cross-entropy mixing one-hot target with uniform distribution in float32."""
  if not 0.0 <= smoothing <= 1.0:
    raise ValueError(f'smoothing must be in [0, 1], got {smoothing}')
  logits_f32 = logits.astype(jnp.float32)
  m = jnp.max(logits_f32, axis=-1, keepdims=True)
  shifted = logits_f32 - m
  lse_shifted = jnp.log(jnp.sum(jnp.exp(shifted), axis=-1, keepdims=True))
  log_probs = shifted - lse_shifted
  nll = -jnp.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
  uniform_ce = -jnp.mean(log_probs, axis=-1)
  return jnp.mean((1.0 - smoothing) * nll + smoothing * uniform_ce)


# ---------------------------------------------------------------------------
# 3.2: Deterministic batching and splits.
# ---------------------------------------------------------------------------
def split_corpus(
    tokens: jax.Array, val_fraction: float = 0.1
) -> tuple[jax.Array, jax.Array]:
  """Splits 1D tokens contiguously at int(len(tokens) * (1 - val_fraction))."""
  if not 0.0 <= val_fraction <= 1.0:
    raise ValueError(f'val_fraction must be in [0, 1], got {val_fraction}')
  cut = int(tokens.shape[0] * (1.0 - val_fraction))
  return tokens[:cut], tokens[cut:]


def sample_batch(
    tokens: jax.Array, key: jax.Array, batch_size: int, seq_len: int
) -> tuple[jax.Array, jax.Array]:
  """Samples batch_size random shifted (x, y) pairs of shape (B, T)."""
  if batch_size <= 0 or seq_len <= 0:
    raise ValueError('batch_size and seq_len must be positive')
  max_start = tokens.shape[0] - seq_len - 1
  if max_start < 0:
    raise ValueError(
        f'Need at least seq_len + 1 ({seq_len + 1}) tokens, got {tokens.shape[0]}'
    )
  starts = jax.random.randint(key, (batch_size,), 0, max_start + 1)
  offsets = jnp.arange(seq_len + 1)[None, :]
  chunks = tokens[starts[:, None] + offsets]
  return chunks[:, :-1], chunks[:, 1:]


def iter_eval_batches(
    tokens: jax.Array, batch_size: int, seq_len: int
) -> tuple[jax.Array, jax.Array]:
  """Returns deterministic non-overlapping (x, y) of shape (n_batches, B, T)."""
  if batch_size <= 0 or seq_len <= 0:
    raise ValueError('batch_size and seq_len must be positive')
  n_seqs = max(tokens.shape[0] - 1, 0) // seq_len
  n_batches = n_seqs // batch_size
  usable = n_batches * batch_size * seq_len
  x = tokens[:usable].reshape(n_batches, batch_size, seq_len)
  y = tokens[1 : usable + 1].reshape(n_batches, batch_size, seq_len)
  return x, y


def pack_documents(
    doc_token_lists: Sequence[Sequence[int]], eod_id: int
) -> jax.Array:
  """Concatenates token sequences into one flat int32 array with eod_id after each."""
  packed: list[int] = []
  for doc in doc_token_lists:
    packed.extend(int(tok) for tok in doc)
    packed.append(int(eod_id))
  return jnp.asarray(packed, dtype=jnp.int32)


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
  k_params, k_loop = jax.random.split(key)
  params = init_params(k_params, cfg)
  return TrainState(
      params=params,
      opt_state=tx.init(params),
      step=jnp.array(0, dtype=jnp.int32),
      key=k_loop,
  )


def make_train_step(
    tx: optax.GradientTransformation, cfg: TransformerConfig
) -> Callable[
    [TrainState, jax.Array, jax.Array], tuple[TrainState, dict[str, jax.Array]]
]:
  """Returns an un-jitted step_fn(state, x, y) -> (new_state, metrics)."""

  def train_step(
      state: TrainState, x: jax.Array, y: jax.Array
  ) -> tuple[TrainState, dict[str, jax.Array]]:
    loss, grads = jax.value_and_grad(loss_fn)(state.params, x, y, cfg)
    updates, opt_state = tx.update(grads, state.opt_state, state.params)
    params = optax.apply_updates(state.params, updates)
    new_state = TrainState(
        params=params,
        opt_state=opt_state,
        step=state.step + 1,
        key=state.key,
    )
    return new_state, {'loss': loss, 'grad_norm': optax.global_norm(grads)}

  return train_step


def make_train_n_steps(
    step_fn: Callable[
        [TrainState, jax.Array, jax.Array],
        tuple[TrainState, dict[str, jax.Array]],
    ],
    batch_size: int,
    seq_len: int,
    n_steps: int,
) -> Callable[[TrainState, jax.Array], tuple[TrainState, dict[str, jax.Array]]]:
  """Returns a jitted function (donate_argnums=(0,)) running n_steps via scan."""
  if n_steps <= 0:
    raise ValueError(f'n_steps must be positive, got {n_steps}')

  @functools.partial(jax.jit, donate_argnums=(0,))
  def train_n_steps(
      state: TrainState, tokens: jax.Array
  ) -> tuple[TrainState, dict[str, jax.Array]]:
    def one_step(st: TrainState, _):
      batch_key = jax.random.fold_in(st.key, st.step)
      x, y = sample_batch(tokens, batch_key, batch_size, seq_len)
      return step_fn(st, x, y)

    return jax.lax.scan(one_step, state, xs=None, length=n_steps)

  return train_n_steps


def make_accum_train_step(
    tx: optax.GradientTransformation, cfg: TransformerConfig, n_micro: int
) -> Callable[
    [TrainState, jax.Array, jax.Array], tuple[TrainState, dict[str, jax.Array]]
]:
  """Returns an un-jitted step scanning over (n_micro, B, T) micro-batches."""
  if n_micro <= 0:
    raise ValueError(f'n_micro must be positive, got {n_micro}')

  def accum_step(
      state: TrainState, xs: jax.Array, ys: jax.Array
  ) -> tuple[TrainState, dict[str, jax.Array]]:
    if xs.shape[0] != n_micro or ys.shape[0] != n_micro:
      raise ValueError(f'Expected {n_micro} micro-batches along axis 0')
    zero_grads = jax.tree_util.tree_map(jnp.zeros_like, state.params)
    init_carry = (jnp.array(0.0, dtype=jnp.float32), zero_grads)

    def body(carry, micro):
      loss_sum, grad_sum = carry
      mx, my = micro
      m_loss, m_grads = jax.value_and_grad(loss_fn)(state.params, mx, my, cfg)
      new_grads = jax.tree_util.tree_map(jnp.add, grad_sum, m_grads)
      return (loss_sum + m_loss, new_grads), None

    (loss_sum, grad_sum), _ = jax.lax.scan(body, init_carry, (xs, ys))
    mean_loss = loss_sum / n_micro
    mean_grads = jax.tree_util.tree_map(lambda g: g / n_micro, grad_sum)
    updates, opt_state = tx.update(mean_grads, state.opt_state, state.params)
    params = optax.apply_updates(state.params, updates)
    new_state = TrainState(
        params=params,
        opt_state=opt_state,
        step=state.step + 1,
        key=state.key,
    )
    return new_state, {
        'loss': mean_loss,
        'grad_norm': optax.global_norm(mean_grads),
    }

  return accum_step


# ---------------------------------------------------------------------------
# 3.4: Evaluation, overfit-one-batch and top-k sampling.
# ---------------------------------------------------------------------------
def evaluate(
    params: Params, val_x: jax.Array, val_y: jax.Array, cfg: TransformerConfig
) -> dict[str, jax.Array]:
  """Scans over (n_batches, B, T) validation batches and returns loss and ppl."""
  if val_x.shape[0] == 0:
    raise ValueError('Expected at least one validation batch')

  def body(_, batch):
    bx, by = batch
    return None, loss_fn(params, bx, by, cfg)

  _, losses = jax.lax.scan(body, None, (val_x, val_y))
  mean_loss = jnp.mean(losses)
  return {'loss': mean_loss, 'ppl': perplexity(mean_loss)}


def sample_next_token(
    key: jax.Array,
    logits: jax.Array,
    temperature: float = 1.0,
    top_k: int = 0,
) -> jax.Array:
  """Samples one int32 token ID using greedy (temperature <= 0) or top-k."""
  if temperature <= 0.0:
    return jnp.argmax(logits, axis=-1).astype(jnp.int32)
  scaled = logits / temperature
  if top_k > 0:
    k = min(top_k, scaled.shape[-1])
    top_vals, _ = jax.lax.top_k(scaled, k)
    cutoff = top_vals[..., -1:]
    scaled = jnp.where(scaled >= cutoff, scaled, -jnp.inf)
  return jax.random.categorical(key, scaled, axis=-1).astype(jnp.int32)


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
  prompt_len = prompt_ids.shape[0]
  if prompt_len <= 0:
    raise ValueError('prompt_ids must be nonempty')
  if max_new_tokens < 0:
    raise ValueError(f'max_new_tokens must be >= 0, got {max_new_tokens}')
  total_len = prompt_len + max_new_tokens
  if total_len > cfg.max_seq_len:
    raise ValueError(
        f'Total length {total_len} exceeds cfg.max_seq_len {cfg.max_seq_len}'
    )
  buf = jnp.zeros((total_len,), dtype=jnp.int32).at[:prompt_len].set(
      prompt_ids.astype(jnp.int32)
  )
  if max_new_tokens == 0:
    return buf

  def body(carry, i):
    b, k = carry
    k, subkey = jax.random.split(k)
    pos = prompt_len + i
    logits = forward_single(params, b, cfg)
    next_id = sample_next_token(subkey, logits[pos - 1], temperature, top_k)
    b = b.at[pos].set(next_id)
    return (b, k), None

  (buf, _), _ = jax.lax.scan(body, (buf, key), jnp.arange(max_new_tokens))
  return buf


def overfit_single_batch_check(
    key: jax.Array,
    cfg: TransformerConfig,
    tx: optax.GradientTransformation,
    n_steps: int = 200,
) -> tuple[float, float]:
  """Trains a tiny model on one fixed batch and returns (initial_loss, final_loss)."""
  if n_steps <= 0:
    raise ValueError(f'n_steps must be positive, got {n_steps}')
  k_state, k_data = jax.random.split(key)
  state = init_train_state(k_state, cfg, tx)
  seq_len = min(16, cfg.max_seq_len)
  batch_size = 2 if cfg.vocab_size >= 2 else 1
  chunk = jax.random.randint(
      k_data, (batch_size, seq_len + 1), 0, cfg.vocab_size, dtype=jnp.int32
  )
  # Distinct first tokens prevent irreconcilable position-0 prefix collisions.
  chunk = chunk.at[:, 0].set(jnp.arange(batch_size, dtype=jnp.int32))
  x, y = chunk[:, :-1], chunk[:, 1:]
  step_fn = make_train_step(tx, cfg)

  @functools.partial(jax.jit, donate_argnums=(0,))
  def run(st: TrainState):
    return jax.lax.scan(lambda s, _: step_fn(s, x, y), st, None, length=n_steps)

  final_state, metrics = run(state)
  initial_loss = float(metrics['loss'][0])
  final_loss = float(loss_fn(final_state.params, x, y, cfg))
  return initial_loss, final_loss
