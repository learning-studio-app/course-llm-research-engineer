"""Project 3: reference solution for attention variations on one device.

Project 2's interface is unchanged. New ModelConfig and RunConfig fields have
defaults that reproduce Project 2 exactly: the same parameters, the same logits
and the same training run. The same is then true for Project 1 configurations.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import functools
import json
import math
import pathlib
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

Params = dict[str, Any]
Merges = Sequence[tuple[int, int]]

# The hidden matrices. Muon updates these; everything else stays on AdamW.
MATRIX_KEYS = frozenset({
    'wq', 'wk', 'wv', 'wo', 'w_gate', 'w_up', 'w_down',
    'w_ag', 'w_alpha', 'w_beta'})
GATE_BIAS = 4.0  # sigmoid(4) = 0.98: the gated model starts almost ungated.
DECAY_BIAS = 3.0  # sigmoid(3) = 0.95: the linear layer starts with long memory.


# ---------------------------------------------------------------------------
# Provided: the configuration and state types.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
  """Shape of the model. Later projects add fields; they never remove one."""

  vocab_size: int
  max_seq_len: int = 64
  n_layers: int = 2
  d_model: int = 64
  n_heads: int = 4
  d_ff: int = 256
  use_positions: bool = True  # False switches positions off, whatever the kind.
  eps: float = 1e-5
  norm: str = 'layernorm'  # 'layernorm' or 'rmsnorm'.
  positions: str = 'learned'  # 'learned', 'rope' or 'none'.
  mlp: str = 'gelu'  # 'gelu' or 'swiglu'.
  n_kv_heads: int | None = None  # None means n_heads. Read kv_heads instead.
  qk_norm: bool = False
  rope_base: float = 10000.0
  attention: str = 'dense'  # 'dense', 'tiled' or 'tiled_vjp': the same maths.
  block_size: int = 16  # Tile size of the two tiled kinds.
  # Layer kinds, repeated up the stack: 'global', 'local' or 'linear'.
  layer_pattern: tuple[str, ...] = ('global',)
  window: int = 32  # A 'local' layer sees this many tokens, itself included.
  gated: bool = False  # Sigmoid output gate on the attention layers.

  def __post_init__(self):
    # JSON gives back a list, and jit needs a hashable configuration.
    object.__setattr__(self, 'layer_pattern', tuple(self.layer_pattern))

  @property
  def head_dim(self) -> int:
    """Width of one attention head."""
    return self.d_model // self.n_heads

  @property
  def kv_heads(self) -> int:
    """Number of key and value heads."""
    return self.n_heads if self.n_kv_heads is None else self.n_kv_heads


@dataclass(frozen=True)
class RunConfig:
  """Everything about a training run that is not the model."""

  steps: int = 600
  batch_size: int = 16
  seq_len: int = 64
  learning_rate: float = 1e-3
  warmup_steps: int = 50
  weight_decay: float = 0.1
  grad_clip: float = 1.0
  eval_every: int = 50
  seed: int = 0
  optimizer: str = 'adamw'  # 'adamw' or 'muon'.
  muon_lr: float = 1e-2  # Peak rate for the hidden matrices under Muon.
  remat: str = 'none'  # 'none', 'full' or 'dots'.
  compute_dtype: str = 'float32'  # Or 'bfloat16'. The master weights stay fp32.


class Corpus(NamedTuple):
  """Tokenized text. The merges are learned from the training part only."""

  merges: Merges
  vocab_size: int
  train_ids: np.ndarray
  val_ids: np.ndarray
  val_bytes: int


class TrainState(NamedTuple):
  """Everything needed to continue a run."""

  params: Params
  opt_state: optax.OptState
  step: jax.Array
  key: jax.Array


def modern_config(vocab_size: int, **kw: Any) -> ModelConfig:
  """Returns RMSNorm, RoPE, SwiGLU, half as many KV heads and QK-Norm.

  Keyword arguments override any field. n_kv_heads follows n_heads // 2 unless
  given. d_ff is not resized here; use match_d_ff for equal parameter counts.
  """
  n_heads = kw.get('n_heads', ModelConfig.n_heads)
  fields = {'norm': 'rmsnorm', 'positions': 'rope', 'mlp': 'swiglu',
            'n_kv_heads': max(1, n_heads // 2), 'qk_norm': True, **kw}
  return ModelConfig(vocab_size=vocab_size, **fields)


def make_optimizer(run: RunConfig) -> optax.GradientTransformation:
  """AdamW, or Muon on the hidden matrices and AdamW on the rest.

  Both use a linear warmup, cosine decay and global-norm clipping.
  """
  def schedule(peak):
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=peak,
        warmup_steps=run.warmup_steps,
        decay_steps=max(run.steps, run.warmup_steps + 1),
        end_value=0.1 * peak,
    )

  adamw = optax.adamw(
      schedule(run.learning_rate), b2=0.95, weight_decay=run.weight_decay)
  if run.optimizer == 'adamw':
    tx = adamw
  elif run.optimizer == 'muon':
    tx = optax.multi_transform(
        {'muon': muon(schedule(run.muon_lr), weight_decay=run.weight_decay),
         'adamw': adamw},
        lambda params: jax.tree_util.tree_map_with_path(
            lambda path, _: 'muon' if path[-1].key in MATRIX_KEYS else 'adamw',
            params))
  else:
    raise ValueError(f'Unknown optimizer {run.optimizer!r}')
  return optax.chain(optax.clip_by_global_norm(run.grad_clip), tx)


# ---------------------------------------------------------------------------
# Provided: the tokenizer from Project 1.
# ---------------------------------------------------------------------------
def _merge(ids: Sequence[int], pair: tuple[int, int], new_id: int) -> list[int]:
  out, i = [], 0
  while i < len(ids):
    if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
      out.append(new_id)
      i += 2
    else:
      out.append(ids[i])
      i += 1
  return out


def train_bpe(text: str, vocab_size: int) -> Merges:
  """Learns ordered byte-pair merges (Lab 01)."""
  if vocab_size < 256:
    raise ValueError('vocab_size must be at least 256')
  ids, merges = list(text.encode('utf-8')), []
  while len(ids) > 1 and len(merges) < vocab_size - 256:
    counts = Counter(zip(ids, ids[1:]))
    pair = min(counts, key=lambda p: (-counts[p], p))
    ids = _merge(ids, pair, 256 + len(merges))
    merges.append(pair)
  return merges


def encode(text: str, merges: Merges) -> list[int]:
  """Replays the merges in order on the UTF-8 bytes of text (Lab 01)."""
  ids = list(text.encode('utf-8'))
  for new_id, pair in enumerate(merges, start=256):
    ids = _merge(ids, tuple(pair), new_id)
  return ids


def decode(ids: Sequence[int], merges: Merges) -> str:
  """Expands ids to bytes, replacing invalid UTF-8 (samples may contain it)."""
  vocab = [bytes([b]) for b in range(256)]
  for left, right in merges:
    vocab.append(vocab[left] + vocab[right])
  return b''.join(vocab[int(i)] for i in ids).decode('utf-8', errors='replace')


# ---------------------------------------------------------------------------
# Provided: Project 2's modern pieces.
# ---------------------------------------------------------------------------
def layer_kinds(cfg: ModelConfig) -> tuple[str, ...]:
  """Returns the kind of every layer: layer_pattern repeated up the stack."""
  pattern = cfg.layer_pattern
  return tuple(pattern[i % len(pattern)] for i in range(cfg.n_layers))


def _init_delta(key, n, d, kv_heads, head_dim):
  k_alpha, k_beta = jax.random.split(key)
  return {
      'w_alpha': jax.random.normal(k_alpha, (n, d, kv_heads)) * 0.02,
      'b_alpha': jnp.full((n, kv_heads), DECAY_BIAS),
      'w_beta': jax.random.normal(k_beta, (n, d, kv_heads)) * 0.02,
      'b_beta': jnp.zeros((n, kv_heads)),
      'o_g': jnp.ones((n, head_dim)),
  }


def init_params(key: jax.Array, cfg: ModelConfig) -> Params:
  """Initializes the parameters with stacked blocks, for any configuration.

  Gates live in params['ag'] and the extra weights of linear layers in
  params['gdn']. Their first axis counts only the layers that use them.

  The tree holds only what the configuration uses: 'wpe' for learned positions,
  the '_b' biases for LayerNorm, 'w_gate' for SwiGLU, and 'q_norm_g' and
  'k_norm_g' of shape (n_layers, head_dim) for QK-Norm. With default fields the
  values are bit for bit those of Project 1.

  Raises:
    ValueError: if a field is unknown or the head counts do not divide.
  """
  if cfg.norm not in ('layernorm', 'rmsnorm'):
    raise ValueError(f'Unknown norm {cfg.norm!r}')
  if cfg.positions not in ('learned', 'rope', 'none'):
    raise ValueError(f'Unknown positions {cfg.positions!r}')
  if cfg.mlp not in ('gelu', 'swiglu'):
    raise ValueError(f'Unknown mlp {cfg.mlp!r}')
  if cfg.d_model % cfg.n_heads:
    raise ValueError('d_model must be divisible by n_heads')
  if cfg.kv_heads < 1 or cfg.n_heads % cfg.kv_heads:
    raise ValueError('n_heads must be divisible by n_kv_heads')
  if cfg.positions == 'rope' and cfg.head_dim % 2:
    raise ValueError('RoPE needs an even head dimension')
  if cfg.attention not in ('dense', 'tiled', 'tiled_vjp'):
    raise ValueError(f'Unknown attention {cfg.attention!r}')
  if not cfg.layer_pattern or set(cfg.layer_pattern) - {
      'global', 'local', 'linear'}:
    raise ValueError(f'Unknown layer_pattern {cfg.layer_pattern!r}')
  if cfg.window < 1 or cfg.block_size < 1:
    raise ValueError('window and block_size must be positive')
  d, f, n = cfg.d_model, cfg.d_ff, cfg.n_layers
  d_kv = cfg.kv_heads * cfg.head_dim
  k_tok, k_pos, k_blocks = jax.random.split(key, 3)
  small = 0.02 / math.sqrt(2 * n)
  shapes = {
      'wq': ((d, d), 0.02), 'wk': ((d, d_kv), 0.02), 'wv': ((d, d_kv), 0.02),
      'wo': ((d, d), small), 'w_up': ((d, f), 0.02), 'w_down': ((f, d), small),
  }
  blocks = {
      name: jax.random.normal(k, (n, *shape)) * std
      for k, (name, (shape, std)) in zip(
          jax.random.split(k_blocks, len(shapes)), shapes.items())
  }
  if cfg.mlp == 'swiglu':
    # A separate key, so the six matrices above do not depend on this switch.
    blocks['w_gate'] = jax.random.normal(
        jax.random.fold_in(k_blocks, 1), (n, d, f)) * 0.02
  for name in ('ln1', 'ln2'):
    blocks[f'{name}_g'] = jnp.ones((n, d))
    if cfg.norm == 'layernorm':
      blocks[f'{name}_b'] = jnp.zeros((n, d))
  if cfg.qk_norm:
    blocks['q_norm_g'] = jnp.ones((n, cfg.head_dim))
    blocks['k_norm_g'] = jnp.ones((n, cfg.head_dim))
  params = {
      'wte': jax.random.normal(k_tok, (cfg.vocab_size, d)) * 0.02,
      'blocks': blocks,
      'ln_f_g': jnp.ones(d),
  }
  if cfg.positions == 'learned':
    params['wpe'] = jax.random.normal(k_pos, (cfg.max_seq_len, d)) * 0.02
  if cfg.norm == 'layernorm':
    params['ln_f_b'] = jnp.zeros(d)
  kinds = layer_kinds(cfg)
  n_linear = kinds.count('linear')
  # Again separate keys: the switches never change the other weights.
  if cfg.gated and n_linear < n:
    params['ag'] = init_gate(jax.random.fold_in(k_blocks, 2), n - n_linear, d)
  if n_linear:
    params['gdn'] = _init_delta(jax.random.fold_in(k_blocks, 3), n_linear, d,
                                cfg.kv_heads, cfg.head_dim)
  return params


def _layer_norm(x, gain, bias, eps):
  mean = jnp.mean(x, -1, keepdims=True)
  var = jnp.mean(jnp.square(x - mean), -1, keepdims=True)
  return gain * (x - mean) * jax.lax.rsqrt(var + eps) + bias


def rms_norm(x: jax.Array, gain: jax.Array, eps: float = 1e-5) -> jax.Array:
  """Returns gain * x / sqrt(mean(x²) + eps) over the last axis (Lab 07).

  The mean is taken in float32, and the result has the dtype of x.
  """
  x32 = x.astype(jnp.float32)
  scale = jax.lax.rsqrt(jnp.mean(x32 * x32, -1, keepdims=True) + eps)
  return (x32 * scale).astype(x.dtype) * gain


def apply_rope(
    x: jax.Array, positions: jax.Array, base: float = 10000.0
) -> jax.Array:
  """Rotates x of shape (..., T, head_dim) by angles that grow with position.

  Pair i is (x[..., i], x[..., i + head_dim / 2]), as in Lab 07. It turns by
  positions[t] * base ** (-2i / head_dim).

  Args:
    x: Queries or keys. head_dim must be even.
    positions: Token positions, shape (T,).
    base: The frequency base.
  """
  half = x.shape[-1] // 2
  freq = base ** (-jnp.arange(half, dtype=jnp.float32) / half)
  angle = jnp.asarray(positions, jnp.float32)[:, None] * freq
  cos, sin = jnp.cos(angle), jnp.sin(angle)
  a, b = x[..., :half], x[..., half:]
  out = jnp.concatenate([a * cos - b * sin, a * sin + b * cos], -1)
  return out.astype(x.dtype)


def grouped_attention(
    q: jax.Array, k: jax.Array, v: jax.Array, window: int | None = None
) -> jax.Array:
  """Causal attention in which groups of query heads share keys and values.

  Args:
    q: Queries, shape (B, n_heads, T, head_dim).
    k: Keys, shape (B, n_kv_heads, T, head_dim).
    v: Values, same shape as k.
    window: If given, each token sees only this many tokens, itself included.

  Returns:
    An array shaped like q. Query head h uses key-value head
    h // (n_heads // n_kv_heads).
  """
  group = q.shape[1] // k.shape[1]
  k, v = (jnp.repeat(u, group, axis=1) for u in (k, v))
  scores = q @ k.swapaxes(-1, -2) / math.sqrt(q.shape[-1])
  t = scores.shape[-1]
  mask = (jnp.tril(jnp.ones((t, t), dtype=bool)) if window is None
          else window_mask(t, window))
  # The softmax runs in float32 also when the model computes in bfloat16.
  scores = jnp.where(mask, scores.astype(jnp.float32), -jnp.inf)
  return jax.nn.softmax(scores, axis=-1).astype(q.dtype) @ v


def swiglu(
    x: jax.Array, w_gate: jax.Array, w_up: jax.Array, w_down: jax.Array
) -> jax.Array:
  """Returns (silu(x @ w_gate) * (x @ w_up)) @ w_down (Lab 07)."""
  return (jax.nn.silu(x @ w_gate) * (x @ w_up)) @ w_down


# ---------------------------------------------------------------------------
# Part 1: tiled attention with the online softmax (Lab 10).
# ---------------------------------------------------------------------------
def online_softmax_update(
    m_prev: jax.Array, l_prev: jax.Array, acc_prev: jax.Array,
    scores: jax.Array, v: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Folds one block of keys into a running softmax (Lab 10).

  Args:
    m_prev: Largest score so far, shape (..., Q). Starts at -inf.
    l_prev: Sum of exp(score - m_prev) so far, shape (..., Q).
    acc_prev: Sum of exp(score - m_prev) * value so far, shape (..., Q, D).
    scores: Scores of this block, shape (..., Q, K). Masked entries are -inf,
      and a whole row may be masked.
    v: Values of this block, shape (..., K, D).

  Returns:
    The new (m, l, acc) in float32, free of NaN.
  """
  scores = scores.astype(jnp.float32)
  m = jnp.maximum(m_prev, jnp.max(scores, axis=-1))
  # A row that has seen no key yet has m = -inf, and -inf - -inf is NaN.
  safe = jnp.where(m == -jnp.inf, 0.0, m)
  alpha = jnp.exp(m_prev - safe)
  p = jnp.exp(scores - safe[..., None])
  l = alpha * l_prev + jnp.sum(p, axis=-1)
  acc = alpha[..., None] * acc_prev + p @ v.astype(jnp.float32)
  return m, l, acc


def _query_blocks(q, n_kv_heads, block_size, window):
  """Yields (queries, their positions, first and end key block) per q block.

  The query heads of one group are folded into the query axis, so the keys of
  their key-value head are never copied.
  """
  b, n_heads, t, d = q.shape
  q = q.reshape(b, n_kv_heads, n_heads // n_kv_heads, t, d)
  for start in range(0, t, block_size):
    end = min(start + block_size, t)
    first = 0 if window is None else max(0, start - window + 1)
    q_pos = jnp.tile(jnp.arange(start, end), n_heads // n_kv_heads)
    yield (q[..., start:end, :].reshape(b, n_kv_heads, -1, d), q_pos,
           first // block_size, -(-end // block_size))


def _key_blocks(x, block_size):
  """Splits (B, H, T, D) into (n_blocks, B, H, block_size, D), zero padded."""
  b, h, t, d = x.shape
  n = -(-t // block_size)
  x = jnp.pad(x, ((0, 0), (0, 0), (0, n * block_size - t), (0, 0)))
  return jnp.moveaxis(x.reshape(b, h, n, block_size, d), 2, 0)


def _block_mask(q_pos, start, block_size, window):
  k_pos = start + jnp.arange(block_size)
  age = q_pos[:, None] - k_pos[None, :]
  return age >= 0 if window is None else (age >= 0) & (age < window)


def _tiled_forward(q, k, v, block_size, window):
  """Returns (out shaped like q, lse of shape (B, n_heads, T))."""
  b, n_heads, t, d = q.shape
  h_kv = k.shape[1]
  k_blocks, v_blocks = (_key_blocks(u, block_size) for u in (k, v))
  starts = jnp.arange(len(k_blocks)) * block_size
  scale = 1.0 / math.sqrt(d)
  outs, lses = [], []
  for q_i, q_pos, lo, hi in _query_blocks(q, h_kv, block_size, window):
    q32 = q_i.astype(jnp.float32)

    def kv_step(carry, block):
      k_j, v_j, start = block
      s = q32 @ k_j.astype(jnp.float32).swapaxes(-1, -2) * scale
      s = jnp.where(_block_mask(q_pos, start, block_size, window), s, -jnp.inf)
      return online_softmax_update(*carry, s, v_j), None

    shape = q_i.shape[:-1]
    init = (jnp.full(shape, -jnp.inf, jnp.float32),
            jnp.zeros(shape, jnp.float32), jnp.zeros(q_i.shape, jnp.float32))
    # Key blocks after this query block, or before its window, are skipped.
    (m, l, acc), _ = jax.lax.scan(
        kv_step, init, (k_blocks[lo:hi], v_blocks[lo:hi], starts[lo:hi]))
    group = n_heads // h_kv
    outs.append((acc / l[..., None]).astype(q.dtype).reshape(
        b, n_heads, q_i.shape[2] // group, d))
    lses.append((m + jnp.log(l)).reshape(b, n_heads, q_i.shape[2] // group))
  return jnp.concatenate(outs, axis=2), jnp.concatenate(lses, axis=2)


def tiled_attention(
    q: jax.Array, k: jax.Array, v: jax.Array, block_size: int = 16,
    window: int | None = None,
) -> jax.Array:
  """grouped_attention computed in tiles, with the online softmax (Lab 10).

  Queries go in blocks of block_size. For each one, lax.scan runs over blocks
  of keys and keeps only a running maximum, sum and weighted sum. Key blocks
  that a query block cannot see are not computed. T need not be a multiple of
  block_size.

  Args:
    q: Queries, shape (B, n_heads, T, head_dim).
    k: Keys, shape (B, n_kv_heads, T, head_dim).
    v: Values, same shape as k.
    block_size: Tile size for queries and keys.
    window: If given, each token sees only this many tokens, itself included.

  Returns:
    An array shaped like q, equal to grouped_attention up to rounding.
  """
  return _tiled_forward(q, k, v, block_size, window)[0]


# ---------------------------------------------------------------------------
# Stretch: a backward pass that recomputes instead of storing (Lab 10).
# ---------------------------------------------------------------------------
@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def recompute_attention(
    q: jax.Array, k: jax.Array, v: jax.Array, block_size: int = 16,
    window: int | None = None,
) -> jax.Array:
  """tiled_attention with its own backward pass.

  The forward pass saves only q, k, v, the output and one log-sum-exp per query,
  all linear in T. The backward pass computes each tile of probabilities again.
  Pass block_size and window by position.
  """
  return tiled_attention(q, k, v, block_size, window)


def _recompute_fwd(q, k, v, block_size, window):
  out, lse = _tiled_forward(q, k, v, block_size, window)
  return out, (q, k, v, out, lse)


def _recompute_bwd(block_size, window, saved, d_out):
  q, k, v, out, lse = saved
  b, n_heads, t, d = q.shape
  h_kv = k.shape[1]
  group = n_heads // h_kv
  scale = 1.0 / math.sqrt(d)
  k_blocks, v_blocks = (_key_blocks(u.astype(jnp.float32), block_size)
                        for u in (k, v))
  starts = jnp.arange(len(k_blocks)) * block_size
  dk, dv = jnp.zeros_like(k_blocks), jnp.zeros_like(v_blocks)
  grouped = lambda u: u.astype(jnp.float32).reshape(b, h_kv, group, t, -1)
  out_g, d_out_g, lse_g = grouped(out), grouped(d_out), grouped(lse[..., None])
  d_qs = []
  blocks = _query_blocks(q, h_kv, block_size, window)
  for i, (q_i, q_pos, lo, hi) in enumerate(blocks):
    rows = slice(i * block_size, min((i + 1) * block_size, t))
    flat = lambda u: u[..., rows, :].reshape(b, h_kv, -1, u.shape[-1])
    q32, o, do, z = q_i.astype(jnp.float32), *map(flat, (out_g, d_out_g, lse_g))
    out_dot = jnp.sum(do * o, axis=-1, keepdims=True)

    def kv_step(d_q, block):
      k_j, v_j, start = block
      s = q32 @ k_j.swapaxes(-1, -2) * scale
      mask = _block_mask(q_pos, start, block_size, window)
      p = jnp.where(mask, jnp.exp(s - z), 0.0)
      d_s = p * (do @ v_j.swapaxes(-1, -2) - out_dot)
      return d_q + d_s @ k_j * scale, (
          d_s.swapaxes(-1, -2) @ q32 * scale, p.swapaxes(-1, -2) @ do)

    d_q, (d_k, d_v) = jax.lax.scan(
        kv_step, jnp.zeros_like(q32),
        (k_blocks[lo:hi], v_blocks[lo:hi], starts[lo:hi]))
    dk = dk.at[lo:hi].add(d_k)
    dv = dv.at[lo:hi].add(d_v)
    d_qs.append(d_q.reshape(b, n_heads, rows.stop - rows.start, d))
  join = lambda u: jnp.moveaxis(u, 0, 2).reshape(b, h_kv, -1, d)[:, :, :t]
  return (jnp.concatenate(d_qs, axis=2).astype(q.dtype),
          join(dk).astype(k.dtype), join(dv).astype(v.dtype))


recompute_attention.defvjp(_recompute_fwd, _recompute_bwd)


# ---------------------------------------------------------------------------
# Part 2: sliding windows and what the KV cache costs.
# ---------------------------------------------------------------------------
def window_mask(seq_len: int, window: int) -> jax.Array:
  """Returns the (seq_len, seq_len) bool mask of sliding-window attention.

  Entry (i, j) is True if query i may read key j: j is not in the future, and
  i - j < window. So each token sees `window` tokens, itself included.
  """
  age = jnp.arange(seq_len)[:, None] - jnp.arange(seq_len)[None, :]
  return (age >= 0) & (age < window)


def kv_cache_bytes(
    cfg: ModelConfig, context: int, batch: int = 1, bytes_per_value: int = 4
) -> int:
  """Returns the bytes a decoder must keep after reading `context` tokens.

  A 'global' layer keeps a key and a value per token and per key-value head. A
  'local' layer keeps at most `window` of them. A 'linear' layer keeps one
  head_dim x head_dim state per key-value head, whatever the context.
  """
  per_token = 2 * cfg.kv_heads * cfg.head_dim
  values = 0
  for kind in layer_kinds(cfg):
    if kind == 'global':
      values += per_token * context
    elif kind == 'local':
      values += per_token * min(context, cfg.window)
    else:
      values += cfg.kv_heads * cfg.head_dim ** 2
  return values * batch * bytes_per_value


# ---------------------------------------------------------------------------
# Part 3: gated attention.
# ---------------------------------------------------------------------------
def init_gate(key: jax.Array, n_layers: int, d_model: int) -> Params:
  """Returns 'w_ag' (n_layers, d, d) and 'b_ag' (n_layers, d) for the gates.

  The weights are small and every bias is GATE_BIAS, so that each gate starts
  close to 1 and the model starts close to the ungated one.
  """
  return {
      'w_ag': jax.random.normal(key, (n_layers, d_model, d_model)) * 0.02,
      'b_ag': jnp.full((n_layers, d_model), GATE_BIAS),
  }


def gated_output(
    attn: jax.Array, x: jax.Array, w_ag: jax.Array, b_ag: jax.Array
) -> jax.Array:
  """Returns attn * sigmoid(x @ w_ag + b_ag), elementwise.

  Args:
    attn: Attention output with the heads concatenated, shape (B, T, d_model).
      The gate comes before the output projection wo.
    x: Input of the attention block, after its norm, shape (B, T, d_model).
    w_ag: Gate weights, shape (d_model, d_model).
    b_ag: Gate bias, shape (d_model,).
  """
  return attn * jax.nn.sigmoid(x @ w_ag + b_ag)


# ---------------------------------------------------------------------------
# Part 4: a recurrent layer with the gated delta rule.
# ---------------------------------------------------------------------------
def delta_rule_attention(
    q: jax.Array, k: jax.Array, v: jax.Array, alpha: jax.Array,
    beta: jax.Array, state: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Runs the gated delta rule over time with lax.scan.

  For each token, per key-value head:
    S = alpha_t * S                       forget
    S = S + beta_t * (v_t - S k_t) k_tᵀ   correct what S answers for k_t
    out_t = S q_t                         read
  This is S_t = alpha_t S (I - beta_t k_t k_tᵀ) + beta_t v_t k_tᵀ.

  Args:
    q: Queries, shape (B, n_heads, T, D). Heads share states as in GQA.
    k: Keys of length 1, shape (B, n_kv_heads, T, D).
    v: Values, same shape as k.
    alpha: Decay gates in (0, 1], shape (B, n_kv_heads, T).
    beta: Write strengths in (0, 1), same shape.
    state: S of shape (B, n_kv_heads, D, D) from earlier tokens, or None.

  Returns:
    (out shaped like q, the final state).
  """
  b, n_heads, t, d = q.shape
  h_kv = k.shape[1]
  if state is None:
    state = jnp.zeros((b, h_kv, d, d), jnp.float32)
  q_t = q.astype(jnp.float32).reshape(b, h_kv, n_heads // h_kv, t, d)
  time_first = lambda u, axis: jnp.moveaxis(u.astype(jnp.float32), axis, 0)

  def step(s, inputs):
    q_i, k_i, v_i, a_i, b_i = inputs
    s = a_i[..., None, None] * s
    error = v_i - jnp.einsum('bhvk,bhk->bhv', s, k_i)
    s = s + (b_i[..., None] * error)[..., None] * k_i[..., None, :]
    return s, jnp.einsum('bhvk,bhgk->bhgv', s, q_i)

  state, out = jax.lax.scan(
      step, state,
      (time_first(q_t, 3), time_first(k, 2), time_first(v, 2),
       time_first(alpha, 2), time_first(beta, 2)))
  out = jnp.moveaxis(out, 0, 3).reshape(q.shape)
  return out.astype(q.dtype), state


def delta_rule_parallel(
    q: jax.Array, k: jax.Array, v: jax.Array, alpha: jax.Array, beta: jax.Array
) -> jax.Array:
  """The output of delta_rule_attention from an empty state, without a loop.

  The state is a sum of writes, S_t = Σ_i G[t, i] u_i k_iᵀ, where G[t, i] is
  the product alpha_(i+1) ... alpha_t. Each write u_t depends on the earlier
  ones, through a unit lower triangular system:
    (I + diag(beta) strict_lower(G * K Kᵀ)) U = diag(beta) V
    out = (G * Q Kᵀ, causal) U
  It builds T x T matrices, as attention does.
  """
  b, n_heads, t, d = q.shape
  h_kv = k.shape[1]
  q, k, v, alpha, beta = (u.astype(jnp.float32) for u in (q, k, v, alpha, beta))
  log_decay = jnp.cumsum(jnp.log(alpha), axis=-1)
  # The future is masked before exp, where it could overflow.
  causal = jnp.tril(jnp.ones((t, t), dtype=bool))
  gamma = jnp.exp(jnp.where(
      causal, log_decay[..., :, None] - log_decay[..., None, :], -jnp.inf))
  system = jnp.eye(t) + beta[..., None] * jnp.tril(
      gamma * (k @ k.swapaxes(-1, -2)), -1)
  writes = jax.scipy.linalg.solve_triangular(
      system, beta[..., None] * v, lower=True, unit_diagonal=True)
  q = q.reshape(b, h_kv, n_heads // h_kv, t, d)
  scores = (q @ k[:, :, None].swapaxes(-1, -2)) * gamma[:, :, None]
  return (scores @ writes[:, :, None]).reshape(b, n_heads, t, d)


def linear_attention_layer(
    block: Params, extra: Params, x: jax.Array, cfg: ModelConfig
) -> jax.Array:
  """One gated-delta-rule layer in place of attention, (B, T, d_model) in, out.

  Queries and keys come from wq and wk, are QK-normed if the configuration says
  so, and are then scaled to length 1, which keeps the recurrence stable.
  alpha = sigmoid(x @ w_alpha + b_alpha), and beta likewise, one per key-value
  head. Each output head goes through rms_norm with the gain o_g, and the heads
  through wo. There are no rotary positions: the recurrence knows the order.

  Args:
    block: This layer's wq, wk, wv, wo (and QK-Norm gains).
    extra: This layer's w_alpha, b_alpha, w_beta, b_beta and o_g.
    x: The normalized block input.
    cfg: The model configuration.
  """
  b, t, d = x.shape
  split = lambda u: u.reshape(b, t, -1, cfg.head_dim).transpose(0, 2, 1, 3)
  q, k, v = (split(x @ block[w]) for w in ('wq', 'wk', 'wv'))
  if cfg.qk_norm:
    q = rms_norm(q, block['q_norm_g'], cfg.eps)
    k = rms_norm(k, block['k_norm_g'], cfg.eps)
  unit = lambda u: u * jax.lax.rsqrt(
      jnp.sum(jnp.square(u.astype(jnp.float32)), -1, keepdims=True) + 1e-6
  ).astype(u.dtype)
  gate = lambda name: jax.nn.sigmoid(
      x @ extra[f'w_{name}'] + extra[f'b_{name}']).swapaxes(1, 2)
  out, _ = delta_rule_attention(
      unit(q), unit(k), v, gate('alpha'), gate('beta'))
  out = rms_norm(out, extra['o_g'], cfg.eps)
  return out.transpose(0, 2, 1, 3).reshape(b, t, d) @ block['wo']


# ---------------------------------------------------------------------------
# Part 5: rematerialization and bfloat16 (Lab 12).
# ---------------------------------------------------------------------------
def remat_layer(layer_fn, mode: str):
  """Returns layer_fn wrapped in jax.checkpoint, or unchanged for 'none'.

  'full' saves nothing inside the layer. 'dots' keeps the results of matrix
  products without batch dimensions and recomputes the rest.

  Raises:
    ValueError: for an unknown mode.
  """
  if mode == 'none':
    return layer_fn
  policies = {
      'full': jax.checkpoint_policies.nothing_saveable,
      'dots': jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
  }
  if mode not in policies:
    raise ValueError(f'Unknown remat mode {mode!r}')
  return jax.checkpoint(layer_fn, policy=policies[mode])


def cast_floating(tree: Any, dtype: jax.typing.DTypeLike) -> Any:
  """Casts the floating-point leaves of tree to dtype and leaves the rest."""
  return jax.tree_util.tree_map(
      lambda x: x.astype(dtype)
      if jnp.issubdtype(x.dtype, jnp.floating) else x, tree)


def loss_and_grad(
    params: Params, x: jax.Array, y: jax.Array, cfg: ModelConfig,
    run: RunConfig,
) -> tuple[jax.Array, Params]:
  """Mean token loss and its gradient, with run.remat and run.compute_dtype.

  The weights given are the float32 master copy. The model computes with a
  copy in compute_dtype; the loss and the gradients come back in float32.

  Raises:
    ValueError: for an unknown compute_dtype or remat mode.
  """
  if run.compute_dtype not in ('float32', 'bfloat16'):
    raise ValueError(f'Unknown compute_dtype {run.compute_dtype!r}')

  def loss(master):
    copy = cast_floating(master, jnp.dtype(run.compute_dtype))
    return jnp.mean(token_losses(copy, x, y, cfg, run.remat))

  return jax.value_and_grad(loss)(params)


def grad_temp_bytes(cfg: ModelConfig, run: RunConfig) -> int | None:
  """Temporary memory of one compiled loss_and_grad, without running it.

  Uses jax.jit(...).lower(...).compile().memory_analysis() on shapes only.

  Returns:
    temp_size_in_bytes, or None if this backend does not report it.
  """
  params = jax.eval_shape(lambda: init_params(jax.random.key(0), cfg))
  ids = jax.ShapeDtypeStruct((run.batch_size, run.seq_len), jnp.int32)
  step = jax.jit(lambda p, x, y: loss_and_grad(p, x, y, cfg, run))
  memory = step.lower(params, ids, ids).compile().memory_analysis()
  return getattr(memory, 'temp_size_in_bytes', None)


# ---------------------------------------------------------------------------
# Provided: one model that can switch all of it.
# ---------------------------------------------------------------------------
def _attention(block, extra, x, cfg, window):
  b, t, d = x.shape
  split = lambda u: u.reshape(b, t, -1, cfg.head_dim).transpose(0, 2, 1, 3)
  q, k, v = (split(x @ block[w]) for w in ('wq', 'wk', 'wv'))
  if cfg.qk_norm:
    q = rms_norm(q, block['q_norm_g'], cfg.eps)
    k = rms_norm(k, block['k_norm_g'], cfg.eps)
  if cfg.positions == 'rope' and cfg.use_positions:
    q, k = (apply_rope(u, jnp.arange(t), cfg.rope_base) for u in (q, k))
  if cfg.attention == 'dense':
    out = grouped_attention(q, k, v, window)
  elif cfg.attention == 'tiled':
    out = tiled_attention(q, k, v, cfg.block_size, window)
  else:
    out = recompute_attention(q, k, v, cfg.block_size, window)
  out = out.transpose(0, 2, 1, 3).reshape(b, t, d)
  if cfg.gated:
    out = gated_output(out, x, extra['w_ag'], extra['b_ag'])
  return out @ block['wo']


def forward(
    params: Params, ids: jax.Array, cfg: ModelConfig, remat: str = 'none'
) -> jax.Array:
  """Maps token ids (B, T) to logits (B, T, V), for any configuration.

  If every layer has the same kind, the layers run under lax.scan as before. A
  mix of kinds runs as a Python loop. remat wraps each layer (Part 5).
  """
  t = ids.shape[1]
  if t > cfg.max_seq_len:
    raise ValueError(f'{t} tokens exceed max_seq_len {cfg.max_seq_len}')
  x = params['wte'][ids]
  if cfg.positions == 'learned' and cfg.use_positions:
    x = x + params['wpe'][:t]

  def norm(x, tree, name):
    if cfg.norm == 'rmsnorm':
      return rms_norm(x, tree[f'{name}_g'], cfg.eps)
    return _layer_norm(x, tree[f'{name}_g'], tree[f'{name}_b'], cfg.eps)

  def layer(kind):
    def apply(x, block, extra):
      h = norm(x, block, 'ln1')
      if kind == 'linear':
        x = x + linear_attention_layer(block, extra, h, cfg)
      else:
        window = cfg.window if kind == 'local' else None
        x = x + _attention(block, extra, h, cfg, window)
      h = norm(x, block, 'ln2')
      if cfg.mlp == 'swiglu':
        h = swiglu(h, block['w_gate'], block['w_up'], block['w_down'])
      else:
        h = jax.nn.gelu(
            h @ block['w_up'], approximate=False) @ block['w_down']
      return x + h
    return apply if remat == 'none' else remat_layer(apply, remat)

  kinds = layer_kinds(cfg)
  extras = {'global': params.get('ag', {}), 'local': params.get('ag', {}),
            'linear': params.get('gdn', {})}
  if len(set(kinds)) == 1:
    apply = layer(kinds[0])
    x, _ = jax.lax.scan(
        lambda x, layer_params: (apply(x, *layer_params), None),
        x, (params['blocks'], extras[kinds[0]]))
  else:
    used = {'attention': 0, 'linear': 0}  # Next row of 'ag' and of 'gdn'.
    for i, kind in enumerate(kinds):
      group = 'linear' if kind == 'linear' else 'attention'
      pick = lambda tree, j: jax.tree_util.tree_map(lambda a: a[j], tree)
      x = layer(kind)(x, pick(params['blocks'], i),
                      pick(extras[kind], used[group]))
      used[group] += 1
  return norm(x, params, 'ln_f') @ params['wte'].T


# ---------------------------------------------------------------------------
# Provided: the loss.
# ---------------------------------------------------------------------------
def token_losses(
    params: Params, x: jax.Array, y: jax.Array, cfg: ModelConfig,
    remat: str = 'none',
) -> jax.Array:
  """Returns the cross-entropy of every target in nats, shape (B, T) (Lab 03)."""
  log_probs = jax.nn.log_softmax(
      forward(params, x, cfg, remat).astype(jnp.float32))
  return -jnp.take_along_axis(log_probs, y[..., None], axis=-1)[..., 0]


# ---------------------------------------------------------------------------
# Provided: data and baselines.
# ---------------------------------------------------------------------------
def prepare_corpus(
    text: str, vocab_size: int = 300, val_fraction: float = 0.2
) -> Corpus:
  """Splits by paragraph, then learns the tokenizer from the training part."""
  if not 0.0 < val_fraction < 1.0:
    raise ValueError(f'val_fraction must be in (0, 1), got {val_fraction}')
  # dict.fromkeys drops repeats, so no paragraph can be on both sides.
  paragraphs = list(dict.fromkeys(
      p.strip() for p in text.split('\n\n') if p.strip()))
  if len(paragraphs) < 2:
    raise ValueError('Need at least two distinct paragraphs')
  n_val = min(max(1, round(len(paragraphs) * val_fraction)),
              len(paragraphs) - 1)
  train = '\n\n'.join(paragraphs[:-n_val])
  val = '\n\n'.join(paragraphs[-n_val:])
  merges = train_bpe(train, vocab_size)
  return Corpus(
      merges=merges,
      vocab_size=256 + len(merges),
      train_ids=np.asarray(encode(train, merges), dtype=np.int32),
      val_ids=np.asarray(encode(val, merges), dtype=np.int32),
      val_bytes=len(val.encode('utf-8')),
  )


def to_bits_per_byte(total_nats: float, corpus: Corpus) -> float:
  """Converts the summed loss of val_ids[1:] to bits per validation byte."""
  return total_nats / math.log(2.0) / corpus.val_bytes


def ngram_baselines(corpus: Corpus, alpha: float = 0.1) -> dict[str, float]:
  """Returns validation bits per byte for 'uniform', 'unigram' and 'bigram'."""
  v = corpus.vocab_size
  train, val = corpus.train_ids, corpus.val_ids
  unigram = np.bincount(train, minlength=v) + 1.0
  unigram /= unigram.sum()
  pairs = np.zeros((v, v))
  np.add.at(pairs, (train[:-1], train[1:]), 1.0)
  prior = alpha * v
  bigram = (pairs + prior * unigram) / (
      pairs.sum(axis=1, keepdims=True) + prior)
  prev, target = val[:-1], val[1:]
  nats = {
      'uniform': len(target) * math.log(v),
      'unigram': -np.log(unigram[target]).sum(),
      'bigram': -np.log(bigram[prev, target]).sum(),
  }
  return {k: to_bits_per_byte(float(x), corpus) for k, x in nats.items()}


# ---------------------------------------------------------------------------
# Provided: train, evaluate, stop and resume.
# ---------------------------------------------------------------------------
def init_state(cfg: ModelConfig, run: RunConfig) -> TrainState:
  """Builds the step-0 state; run.seed decides everything random."""
  k_params, k_data = jax.random.split(jax.random.key(run.seed))
  params = init_params(k_params, cfg)
  return TrainState(params, make_optimizer(run).init(params),
                    jnp.zeros((), jnp.int32), k_data)


@functools.partial(jax.jit, static_argnums=(4,))
def _masked_loss_sum(params, x, y, mask, cfg):
  return jnp.sum(token_losses(params, x, y, cfg) * mask)


def evaluate(
    params: Params, corpus: Corpus, cfg: ModelConfig, seq_len: int,
    batch_size: int = 16,
) -> float:
  """Returns bits per byte over every target in val_ids[1:], exactly once."""
  x, y = corpus.val_ids[:-1], corpus.val_ids[1:]
  n = -(-len(x) // seq_len)  # Round up: the short last window counts too.
  n_padded = -(-n // batch_size) * batch_size
  shape = (n_padded, seq_len)
  pad = lambda a: np.pad(a, (0, n_padded * seq_len - len(a))).reshape(shape)
  mask = pad(np.ones(len(x), np.float32))
  x, y = pad(x), pad(y)
  total = sum(
      float(_masked_loss_sum(params, x[i:i + batch_size], y[i:i + batch_size],
                             mask[i:i + batch_size], cfg))
      for i in range(0, n_padded, batch_size))
  return to_bits_per_byte(total, corpus)


@functools.partial(jax.jit, static_argnums=(2, 3, 4))
def _train_chunk(state, tokens, cfg, run, n_steps):
  tx = make_optimizer(run)
  offsets = jnp.arange(run.seq_len + 1)

  def one_step(state, _):
    # The batch depends only on the seed and the step, so resuming is exact.
    key = jax.random.fold_in(state.key, state.step)
    starts = jax.random.randint(
        key, (run.batch_size, 1), 0, tokens.shape[0] - run.seq_len)
    chunk = tokens[starts + offsets]
    x, y = chunk[:, :-1], chunk[:, 1:]
    if run.remat == 'none' and run.compute_dtype == 'float32':
      loss, grads = jax.value_and_grad(
          lambda p: jnp.mean(token_losses(p, x, y, cfg)))(state.params)
    else:
      loss, grads = loss_and_grad(state.params, x, y, cfg, run)
    updates, opt_state = tx.update(grads, state.opt_state, state.params)
    params = optax.apply_updates(state.params, updates)
    return TrainState(params, opt_state, state.step + 1, state.key), loss

  return jax.lax.scan(one_step, state, None, length=n_steps)


def fit(
    corpus: Corpus, cfg: ModelConfig, run: RunConfig,
    state: TrainState | None = None, until: int | None = None,
) -> tuple[TrainState, list[dict[str, float]]]:
  """Trains from state (or from scratch) up to step until (default run.steps)."""
  if len(corpus.train_ids) <= run.seq_len:
    raise ValueError('The training text is shorter than one sequence')
  state = init_state(cfg, run) if state is None else state
  until = run.steps if until is None else until
  tokens = jnp.asarray(corpus.train_ids)
  history = []
  step = int(state.step)
  while step < until:
    # Stop at multiples of eval_every, wherever the run started.
    n_steps = min(run.eval_every - step % run.eval_every, until - step)
    state, losses = _train_chunk(state, tokens, cfg, run, n_steps)
    step += n_steps
    if not bool(jnp.all(jnp.isfinite(losses))):
      raise FloatingPointError(f'Loss is not finite before step {step}')
    history.append({
        'step': step,
        'train_nats': float(jnp.mean(losses)),
        'val_bpb': evaluate(state.params, corpus, cfg, run.seq_len),
    })
  return state, history


def save_run(
    path: str | pathlib.Path, state: TrainState, cfg: ModelConfig,
    run: RunConfig,
) -> None:
  """Writes the whole state and both configurations to one .npz file."""
  raw = state._replace(key=jax.random.key_data(state.key))
  arrays = {f'leaf_{i}': np.asarray(x)
            for i, x in enumerate(jax.tree_util.tree_leaves(raw))}
  meta = json.dumps({'model': asdict(cfg), 'run': asdict(run)})
  with open(path, 'wb') as f:
    np.savez(f, meta=np.asarray(meta), **arrays)


def load_run(
    path: str | pathlib.Path,
) -> tuple[TrainState, ModelConfig, RunConfig]:
  """Restores what save_run wrote, without needing any other information."""
  with np.load(path, allow_pickle=False) as data:
    meta = json.loads(str(data['meta']))
    cfg, run = ModelConfig(**meta['model']), RunConfig(**meta['run'])
    # Only the structure is needed, so nothing is initialized here.
    template = jax.eval_shape(lambda: init_state(cfg, run))
    treedef = jax.tree_util.tree_structure(template)
    leaves = [jnp.asarray(data[f'leaf_{i}'])
              for i in range(treedef.num_leaves)]
  raw = jax.tree_util.tree_unflatten(treedef, leaves)
  return raw._replace(key=jax.random.wrap_key_data(raw.key)), cfg, run


# ---------------------------------------------------------------------------
# Provided: Project 2's cost model and size matching, extended.
# ---------------------------------------------------------------------------
def predict_cost(
    cfg: ModelConfig, run: RunConfig, context: int | None = None
) -> dict[str, int]:
  """Returns 'params', 'state_bytes', 'step_flops' and 'kv_cache_bytes'.

  FLOPs count the matrix products of the forward pass, and take the backward
  pass as twice that. Norms, rotations and Muon's own products are left out. A
  local layer is counted as if it computed only its window, which the dense
  implementation does not. The cache is for one sequence of `context` tokens
  (default max_seq_len), in run.compute_dtype.
  """
  d, f, n = cfg.d_model, cfg.d_ff, cfg.n_layers
  b, t, v = run.batch_size, run.seq_len, cfg.vocab_size
  d_kv = cfg.kv_heads * cfg.head_dim
  mlp_mats = 3 if cfg.mlp == 'swiglu' else 2
  norm_vecs = 2 if cfg.norm == 'layernorm' else 1
  kinds = layer_kinds(cfg)
  n_linear = kinds.count('linear')
  n_attn = n - n_linear
  n_gated = n_attn if cfg.gated else 0
  matrices = (n * (2 * d * d + 2 * d * d_kv + mlp_mats * d * f)
              + n_gated * d * d + n_linear * 2 * d * cfg.kv_heads)
  vectors = (2 * n + 1) * norm_vecs * d
  vectors += n_gated * d + n_linear * (2 * cfg.kv_heads + cfg.head_dim)
  if cfg.qk_norm:
    vectors += n * 2 * cfg.head_dim
  positions = cfg.max_seq_len * d if cfg.positions == 'learned' else 0
  params = v * d + positions + matrices + vectors
  forward_flops = (
      n * (4 * b * t * d * (d + d_kv)  # q and o, then k and v.
           + 2 * mlp_mats * b * t * d * f)
      + 2 * b * t * d * v)
  for kind in kinds:
    if kind == 'linear':
      # Gates, then per token: two state products per KV head, one per q head.
      forward_flops += 4 * b * t * d * cfg.kv_heads
      forward_flops += 2 * b * t * cfg.head_dim ** 2 * (
          2 * cfg.kv_heads + cfg.n_heads)
    else:
      # Every query head reads all tokens, or the window.
      seen = min(cfg.window, t) if kind == 'local' else t
      forward_flops += 4 * b * t * seen * d
  forward_flops += n_gated * 2 * b * t * d * d
  context = cfg.max_seq_len if context is None else context
  width = 2 if run.compute_dtype == 'bfloat16' else 4
  # fp32 weights, plus two Adam moments, or one Muon momentum per matrix.
  floats = 3 * params - (matrices if run.optimizer == 'muon' else 0)
  return {
      'params': params,
      'state_bytes': 4 * floats,
      'step_flops': 3 * forward_flops,
      'kv_cache_bytes': kv_cache_bytes(cfg, context, bytes_per_value=width),
  }


def match_d_ff(cfg: ModelConfig, target_params: int) -> int:
  """Returns the d_ff that brings cfg closest to target_params parameters.

  Use it to compare two blocks at equal size: SwiGLU has three MLP matrices
  instead of two, and GQA and RoPE free parameters that the MLP can take.

  Raises:
    ValueError: if the target is too small even for d_ff = 1.
  """
  count = lambda f: predict_cost(replace(cfg, d_ff=f), RunConfig())['params']
  rest = count(0)
  d_ff = round((target_params - rest) / (count(1) - rest))
  if d_ff < 1:
    raise ValueError(f'No d_ff gives {target_params} parameters')
  return d_ff


# ---------------------------------------------------------------------------
# Provided: a controlled comparison, and text from the model.
# ---------------------------------------------------------------------------
def compare_variants(
    corpus: Corpus, cfg: ModelConfig, run: RunConfig,
    variants: Mapping[str, Mapping[str, Any]], seeds: Sequence[int] = (0, 1, 2),
) -> dict[str, dict[str, Any]]:
  """Trains the baseline and each variant on the same seeds.

  Each variant maps ModelConfig fields to new values. The result has a
  'baseline' row and one row per variant with 'val_bpb' (one value per seed),
  'mean', and 'diffs' (variant minus baseline, seed by seed). 'verdict' is
  'better' or 'worse' only if every seed agrees, and 'unclear' otherwise.
  """
  if 'baseline' in variants:
    raise ValueError("'baseline' is reserved for the unchanged model")

  def scores(model):
    return [fit(corpus, model, replace(run, seed=s))[1][-1]['val_bpb']
            for s in seeds]

  base = scores(cfg)
  rows = {'baseline': {
      'val_bpb': base, 'mean': float(np.mean(base)),
      'diffs': [0.0] * len(base), 'verdict': 'baseline'}}
  for name, overrides in variants.items():
    got = scores(replace(cfg, **overrides))
    diffs = [g - b for g, b in zip(got, base)]
    if all(x < 0 for x in diffs):
      verdict = 'better'
    elif all(x > 0 for x in diffs):
      verdict = 'worse'
    else:
      verdict = 'unclear'
    rows[name] = {'val_bpb': got, 'mean': float(np.mean(got)),
                  'diffs': diffs, 'verdict': verdict}
  return rows


def generate(
    params: Params, corpus: Corpus, cfg: ModelConfig, prompt: str,
    max_new_tokens: int, temperature: float = 0.8, seed: int = 0,
) -> str:
  """Continues prompt, sliding the context when max_seq_len is full."""
  ids = encode(prompt, corpus.merges)
  if not ids:
    raise ValueError('prompt must not be empty')
  next_logits = jax.jit(
      lambda p, x, last: forward(p, x, cfg)[0, last])
  key = jax.random.key(seed)
  for i in range(max_new_tokens):
    window = ids[-cfg.max_seq_len:]
    # Padding on the right keeps one compiled shape; causality hides it.
    x = np.zeros((1, cfg.max_seq_len), np.int32)
    x[0, :len(window)] = window
    logits = next_logits(params, x, len(window) - 1)
    if temperature <= 0:
      ids.append(int(jnp.argmax(logits)))
    else:
      ids.append(int(jax.random.categorical(
          jax.random.fold_in(key, i), logits / temperature)))
  return decode(ids, corpus.merges)


# ---------------------------------------------------------------------------
# Provided: Project 2's ablation and Muon.
# ---------------------------------------------------------------------------
def ablation_ladder(cfg: ModelConfig) -> dict[str, dict[str, Any]]:
  """Returns variants that add the modern pieces to cfg one at a time.

  The rungs are 'rmsnorm', 'rope', 'swiglu', 'gqa' (n_heads // 2 key-value
  heads) and 'qk_norm', in that order. Each keeps the changes of the rungs
  before it, and sets d_ff so that its parameter count is as close to cfg's as
  it can be. The result is ready for compare_variants(corpus, cfg, ...).
  """
  target = predict_cost(cfg, RunConfig())['params']
  steps = {
      'rmsnorm': {'norm': 'rmsnorm'},
      'rope': {'positions': 'rope'},
      'swiglu': {'mlp': 'swiglu'},
      'gqa': {'n_kv_heads': max(1, cfg.n_heads // 2)},
      'qk_norm': {'qk_norm': True},
  }
  rungs, changes = {}, {}
  for name, step in steps.items():
    changes = {**changes, **step}
    d_ff = match_d_ff(replace(cfg, **changes), target)
    rungs[name] = {**changes, 'd_ff': d_ff}
  return rungs


class MuonState(NamedTuple):
  """Step count and one momentum buffer per matrix."""

  count: jax.Array
  momentum: Any


def newton_schulz(g: jax.Array, steps: int = 5, eps: float = 1e-7) -> jax.Array:
  """Pushes every singular value of the matrix g towards 1 (Lab 06).

  Uses the quintic iteration with coefficients (3.4445, -4.7750, 2.0315). The
  result is only roughly orthogonal: the singular values end near 1, between
  about 0.5 and 1.2, for a moderately conditioned input.
  """
  a, b, c = 3.4445, -4.7750, 2.0315
  x = g.astype(jnp.float32)
  tall = x.shape[0] > x.shape[1]
  x = x.T if tall else x  # Keeps x @ x.T the smaller of the two products.
  x = x / (jnp.linalg.norm(x) + eps)
  for _ in range(steps):
    s = x @ x.T
    x = a * x + (b * s + c * s @ s) @ x
  return (x.T if tall else x).astype(g.dtype)


def muon(
    learning_rate: float | optax.Schedule, beta: float = 0.95,
    weight_decay: float = 0.1,
) -> optax.GradientTransformation:
  """Muon for matrices, alone (d_in, d_out) or stacked (n_layers, d_in, d_out).

  For each matrix: momentum = beta * momentum + grad, then orthogonalize
  grad + beta * momentum (Nesterov), scale it by
  sqrt(max(1, d_out / d_in)), and step by
  -learning_rate * (that + weight_decay * param). update needs params.
  """
  def init(params):
    momentum = jax.tree_util.tree_map(
        lambda p: jnp.zeros(p.shape, jnp.float32), params)
    return MuonState(jnp.zeros((), jnp.int32), momentum)

  def direction(g):
    if g.ndim == 3:
      return jax.vmap(direction)(g)
    return newton_schulz(g) * math.sqrt(max(1.0, g.shape[1] / g.shape[0]))

  def update(grads, state, params=None):
    lr = (learning_rate(state.count) if callable(learning_rate)
          else learning_rate)
    momentum = jax.tree_util.tree_map(
        lambda m, g: beta * m + g, state.momentum, grads)
    updates = jax.tree_util.tree_map(
        lambda g, m, p: -lr * (direction(g + beta * m) + weight_decay * p),
        grads, momentum, params)
    return updates, MuonState(state.count + 1, momentum)

  return optax.GradientTransformation(init, update)


# ---------------------------------------------------------------------------
# Part 7: a scaling law of your own.
# ---------------------------------------------------------------------------
def fit_power_law(
    sizes: Sequence[float], losses: Sequence[float]
) -> tuple[float, float, float]:
  """Least-squares fit of losses = E + A * sizes ** (-alpha).

  alpha is searched between 0.01 and 3. For a fixed alpha the model is linear
  in E and A. E is not allowed below 0, because a loss cannot be negative.

  Args:
    sizes: At least three distinct positive model sizes.
    losses: The loss measured at each size.

  Returns:
    (E, A, alpha).

  Raises:
    ValueError: for bad input, or if the losses do not fall as size grows.
  """
  n = np.asarray(sizes, np.float64)
  y = np.asarray(losses, np.float64)
  if (n.shape != y.shape or n.ndim != 1 or len(np.unique(n)) < 3
      or np.any(n <= 0)):
    raise ValueError('Need a loss for each of three or more distinct sizes')
  x = n / n.min()  # Keeps the powers near 1.

  def solve(alpha):
    z = x ** -alpha
    (floor, a), *_ = np.linalg.lstsq(
        np.stack([np.ones_like(z), z], 1), y, rcond=None)
    if floor < 0:
      floor, a = 0.0, z @ y / (z @ z)
    return float(np.sum((floor + a * z - y) ** 2)), float(floor), float(a)

  grid = np.geomspace(0.01, 3.0, 200)
  for _ in range(4):  # Zoom in around the best point.
    i = int(np.argmin([solve(alpha)[0] for alpha in grid]))
    alpha = float(grid[i])
    grid = np.linspace(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)],
                       100)
  _, floor, a = solve(alpha)
  if a <= 0:
    raise ValueError('The losses do not fall as the size grows')
  return floor, a * float(n.min()) ** alpha, alpha
