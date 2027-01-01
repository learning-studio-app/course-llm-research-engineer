"""Project 6: Attention Residuals (Kimi Team, arXiv 2603.15031).

Project 2's interface is unchanged. Two new ModelConfig fields, residual and
attnres_blocks, choose how a sublayer gets its input. The default 'add' is the
ordinary residual connection and gives Project 2 bit for bit.

A "sublayer" is one attention or one MLP, as in the paper: a model with
n_layers blocks has L = 2 * n_layers sublayers.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import functools
import itertools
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
MATRIX_KEYS = frozenset({'wq', 'wk', 'wv', 'wo', 'w_gate', 'w_up', 'w_down'})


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
  residual: str = 'add'  # 'add', 'attnres' or 'block_attnres'.
  attnres_blocks: int = 2  # N of Block AttnRes. Used by 'block_attnres' only.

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
# Provided (Project 2): the modern pieces, and one model that can switch them.
# ---------------------------------------------------------------------------
def init_params(key: jax.Array, cfg: ModelConfig) -> Params:
  """Initializes the parameters with stacked blocks, for any configuration.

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
  if cfg.residual not in ('add', 'attnres', 'block_attnres'):
    raise ValueError(f'Unknown residual {cfg.residual!r}')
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
  if cfg.residual != 'add':
    params.update(init_residual_params(cfg))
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


def grouped_attention(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
  """Causal attention in which groups of query heads share keys and values.

  Args:
    q: Queries, shape (B, n_heads, T, head_dim).
    k: Keys, shape (B, n_kv_heads, T, head_dim).
    v: Values, same shape as k.

  Returns:
    An array shaped like q. Query head h uses key-value head
    h // (n_heads // n_kv_heads).
  """
  group = q.shape[1] // k.shape[1]
  k, v = (jnp.repeat(u, group, axis=1) for u in (k, v))
  scores = q @ k.swapaxes(-1, -2) / math.sqrt(q.shape[-1])
  mask = jnp.tril(jnp.ones(scores.shape[-2:], dtype=bool))
  return jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1) @ v


def swiglu(
    x: jax.Array, w_gate: jax.Array, w_up: jax.Array, w_down: jax.Array
) -> jax.Array:
  """Returns (silu(x @ w_gate) * (x @ w_up)) @ w_down (Lab 07)."""
  return (jax.nn.silu(x @ w_gate) * (x @ w_up)) @ w_down


def _attention(block, x, cfg):
  b, t, d = x.shape
  split = lambda u: u.reshape(b, t, -1, cfg.head_dim).transpose(0, 2, 1, 3)
  q, k, v = (split(x @ block[w]) for w in ('wq', 'wk', 'wv'))
  if cfg.qk_norm:
    q = rms_norm(q, block['q_norm_g'], cfg.eps)
    k = rms_norm(k, block['k_norm_g'], cfg.eps)
  if cfg.positions == 'rope' and cfg.use_positions:
    q, k = (apply_rope(u, jnp.arange(t), cfg.rope_base) for u in (q, k))
  out = grouped_attention(q, k, v)
  return out.transpose(0, 2, 1, 3).reshape(b, t, d) @ block['wo']


def _norm(x, tree, name, cfg):
  if cfg.norm == 'rmsnorm':
    return rms_norm(x, tree[f'{name}_g'], cfg.eps)
  return _layer_norm(x, tree[f'{name}_g'], tree[f'{name}_b'], cfg.eps)


def _mlp(block, h, cfg):
  if cfg.mlp == 'swiglu':
    return swiglu(h, block['w_gate'], block['w_up'], block['w_down'])
  return jax.nn.gelu(h @ block['w_up'], approximate=False) @ block['w_down']


def _embed(params, ids, cfg):
  t = ids.shape[1]
  if t > cfg.max_seq_len:
    raise ValueError(f'{t} tokens exceed max_seq_len {cfg.max_seq_len}')
  x = params['wte'][ids]
  if cfg.positions == 'learned' and cfg.use_positions:
    x = x + params['wpe'][:t]
  return x


def _unembed(params, x, cfg):
  return _norm(x, params, 'ln_f', cfg) @ params['wte'].T


def sublayer(
    params: Params, h: jax.Array, cfg: ModelConfig, index: int
) -> jax.Array:
  """Returns f_index(h): PreNorm and then attention or MLP, without residual.

  Sublayers are numbered 0 to 2 * n_layers - 1. Even numbers are attention and
  odd numbers are MLPs, both of block index // 2.
  """
  block = {k: v[index // 2] for k, v in params['blocks'].items()}
  if index % 2 == 0:
    return _attention(block, _norm(h, block, 'ln1', cfg), cfg)
  return _mlp(block, _norm(h, block, 'ln2', cfg), cfg)


def forward(params: Params, ids: jax.Array, cfg: ModelConfig) -> jax.Array:
  """Maps token ids (B, T) to logits (B, T, V), for any configuration."""
  if cfg.residual != 'add':
    return forward_trace(params, ids, cfg)[0]

  def body(x, block):
    x = x + _attention(block, _norm(x, block, 'ln1', cfg), cfg)
    return x + _mlp(block, _norm(x, block, 'ln2', cfg), cfg), None

  x, _ = jax.lax.scan(body, _embed(params, ids, cfg), params['blocks'])
  return _unembed(params, x, cfg)


# ---------------------------------------------------------------------------
# Part 1: the decision rule, fixed before any run.
# ---------------------------------------------------------------------------
def claim_verdict(ci_low: float, ci_high: float) -> str:
  """Judges "the variant has a lower loss" from a CI of variant minus baseline.

  Returns:
    'confirmed' if the whole interval is below zero, 'did_not_replicate' if the
    whole interval is above zero (this result proves the claim wrong), and
    'inconclusive' if the interval contains zero, ends included (Lab 24).

  Raises:
    ValueError: if a bound is not finite or ci_low > ci_high.
  """
  if not (math.isfinite(ci_low) and math.isfinite(ci_high)) or ci_low > ci_high:
    raise ValueError('Expected finite bounds with ci_low <= ci_high')
  if ci_high < 0.0:
    return 'confirmed'
  if ci_low > 0.0:
    return 'did_not_replicate'
  return 'inconclusive'


# ---------------------------------------------------------------------------
# Part 2: attention over depth.
# ---------------------------------------------------------------------------
def depth_attention(
    sources: jax.Array, query: jax.Array, gain: jax.Array, eps: float = 1e-5
) -> tuple[jax.Array, jax.Array]:
  """Mixes earlier outputs with one softmax per token (paper, Eq. 2 and 4).

  The score of source i at a token is query · rms_norm(sources[i], gain). There
  is no division by sqrt(d). The values are the sources themselves, not their
  normalized copies.

  Args:
    sources: Earlier outputs, shape (M, B, T, d).
    query: The destination's learned pseudo-query, shape (d,).
    gain: The destination's RMSNorm gain, shape (d,).
    eps: RMSNorm epsilon.

  Returns:
    The mixture, shape (B, T, d), and the weights, shape (M, B, T), in float32.
    The weights sum to 1 over the first axis.
  """
  keys = rms_norm(sources.astype(jnp.float32), gain.astype(jnp.float32), eps)
  scores = keys @ query.astype(jnp.float32)
  weights = jax.nn.softmax(scores, axis=0)
  out = jnp.sum(weights[..., None] * sources, axis=0)
  return out.astype(sources.dtype), weights


# ---------------------------------------------------------------------------
# Part 3: full Attention Residuals.
# ---------------------------------------------------------------------------
def init_residual_params(cfg: ModelConfig) -> Params:
  """Returns the parameters that AttnRes adds.

  There is one destination for each of the L = 2 * n_layers sublayers and one
  for the output. 'res_q' holds their pseudo-queries, all zero, and 'res_g'
  their RMSNorm gains, all one. Both have shape (L + 1, d_model).
  """
  shape = (2 * cfg.n_layers + 1, cfg.d_model)
  return {'res_q': jnp.zeros(shape), 'res_g': jnp.ones(shape)}


def residual_overhead(cfg: ModelConfig) -> int:
  """Returns how many parameters cfg.residual adds, from a closed formula."""
  if cfg.residual == 'add':
    return 0
  return 2 * cfg.d_model * (2 * cfg.n_layers + 1)


def forward_trace(
    params: Params, ids: jax.Array, cfg: ModelConfig
) -> tuple[jax.Array, dict[str, Any]]:
  """Runs the model sublayer by sublayer and keeps what happened.

  With 'add', each sublayer reads the running sum. With 'attnres' it reads a
  depth_attention over the embedding and all earlier sublayer outputs. With
  'block_attnres' the sources are the embedding, the sum of the outputs of
  every completed block and, from the second sublayer of a block on, the
  partial sum of the current block. The output head reads one more mixture of
  the embedding and all block sums (with 'add', the final sum).

  Returns:
    The logits (B, T, V) and a dict with
      'states': what each sublayer reads, before its PreNorm, and then what the
        final norm reads: L + 1 arrays of shape (B, T, d);
      'outputs': the L sublayer outputs, shape (B, T, d) each;
      'weights': for AttnRes, L + 1 arrays of shape (M, B, T), one per
        destination; empty for 'add';
      'stored': how many tensors of shape (B, T, d) had to be kept for later
        destinations.
  """
  n_sub = 2 * cfg.n_layers
  x = _embed(params, ids, cfg)
  states, outputs, weights = [], [], []
  if cfg.residual == 'add':
    for i in range(n_sub):
      states.append(x)
      outputs.append(sublayer(params, x, cfg, i))
      x = x + outputs[-1]
    states.append(x)
    stored = 1
  else:
    # Full AttnRes is the case of one sublayer per block.
    sizes = (block_sizes(cfg) if cfg.residual == 'block_attnres'
             else (1,) * n_sub)
    ends = set(itertools.accumulate(sizes))

    def mix(sources, i):
      h, w = depth_attention(
          jnp.stack(sources), params['res_q'][i], params['res_g'][i], cfg.eps)
      states.append(h)
      weights.append(w)
      return h

    done, partial = [x], None
    for i in range(n_sub):
      h = mix(done if partial is None else done + [partial], i)
      outputs.append(sublayer(params, h, cfg, i))
      partial = outputs[-1] if partial is None else partial + outputs[-1]
      if i + 1 in ends:
        done.append(partial)
        partial = None
    x = mix(done, n_sub)
    stored = len(done)
  trace = {'states': states, 'outputs': outputs, 'weights': weights,
           'stored': stored}
  return _unembed(params, x, cfg), trace


# ---------------------------------------------------------------------------
# Part 4: Block Attention Residuals.
# ---------------------------------------------------------------------------
def block_sizes(cfg: ModelConfig) -> tuple[int, ...]:
  """Splits the L = 2 * n_layers sublayers into attnres_blocks blocks.

  Each block has L // N sublayers and the last one also takes the remainder.

  Raises:
    ValueError: unless 1 <= attnres_blocks <= L.
  """
  n_sub, n = 2 * cfg.n_layers, cfg.attnres_blocks
  if not 1 <= n <= n_sub:
    raise ValueError(f'attnres_blocks must be in [1, {n_sub}], got {n}')
  size = n_sub // n
  return (size,) * (n - 1) + (n_sub - size * (n - 1),)


# ---------------------------------------------------------------------------
# Part 5: the measurement.
# ---------------------------------------------------------------------------
def paired_bootstrap_ci(
    scores_a: jax.typing.ArrayLike,
    scores_b: jax.typing.ArrayLike,
    key: jax.Array,
    num_resamples: int = 2000,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
  """Returns (mean_diff, ci_low, ci_high) for b - a using shared indices.

  Lab 24. scores_a[i] and scores_b[i] belong to the same unit (a seed or a
  validation window). Resample the units with replacement, and take the alpha/2
  and 1 - alpha/2 quantiles of the resampled mean differences.

  Raises:
    ValueError: if the inputs are not matching nonempty 1-D arrays, or
      num_resamples < 1, or alpha is not in (0, 1).
  """
  a = np.asarray(scores_a, dtype=np.float64)
  b = np.asarray(scores_b, dtype=np.float64)
  if a.ndim != 1 or a.shape != b.shape or a.size < 1:
    raise ValueError('scores_a and scores_b must be matching 1-D arrays')
  if num_resamples < 1 or not 0.0 < alpha < 1.0:
    raise ValueError('num_resamples must be >= 1 and alpha in (0, 1)')
  diffs = b - a
  idx = np.asarray(
      jax.random.randint(key, (num_resamples, a.size), 0, a.size))
  means = diffs[idx].mean(axis=1)
  low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
  return float(diffs.mean()), float(low), float(high)


def layer_output_rms(
    params: Params, ids: jax.Array, cfg: ModelConfig
) -> dict[str, np.ndarray]:
  """Returns the root mean square of the activations at every depth.

  Returns:
    'states', shape (L + 1,): the RMS over batch, tokens and width of what each
    sublayer reads and of what the final norm reads. 'outputs', shape (L,): the
    same for each sublayer's output. Both follow forward_trace.
  """
  _, trace = forward_trace(params, ids, cfg)
  rms = lambda xs: np.asarray(
      [jnp.sqrt(jnp.mean(jnp.square(x.astype(jnp.float32)))) for x in xs])
  return {'states': rms(trace['states']), 'outputs': rms(trace['outputs'])}


def window_losses(
    params: Params, corpus: 'Corpus', cfg: ModelConfig, seq_len: int
) -> np.ndarray:
  """Splits evaluate() into one score per validation window (provided).

  The scores are scaled so that their mean is the model's bits per byte. Their
  paired differences can therefore go straight into paired_bootstrap_ci.
  """
  x, y = corpus.val_ids[:-1], corpus.val_ids[1:]
  n = -(-len(x) // seq_len)
  pad = lambda a: np.pad(a, (0, n * seq_len - len(a))).reshape(n, seq_len)
  mask = pad(np.ones(len(x), np.float32))
  nats = np.asarray(jax.jit(token_losses, static_argnums=3)(
      params, pad(x), pad(y), cfg), np.float64)
  return (nats * mask).sum(axis=1) * n / (math.log(2.0) * corpus.val_bytes)


# ---------------------------------------------------------------------------
# Provided: Project 1 and Project 2 from here to the end.
# ---------------------------------------------------------------------------
def token_losses(
    params: Params, x: jax.Array, y: jax.Array, cfg: ModelConfig
) -> jax.Array:
  """Returns the cross-entropy of every target in nats, shape (B, T) (Lab 03)."""
  log_probs = jax.nn.log_softmax(forward(params, x, cfg).astype(jnp.float32))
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
    loss, grads = jax.value_and_grad(
        lambda p: jnp.mean(token_losses(p, chunk[:, :-1], chunk[:, 1:], cfg))
    )(state.params)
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
# Provided (Project 2): predict the cost, and compare at equal size.
# ---------------------------------------------------------------------------
def predict_cost(cfg: ModelConfig, run: RunConfig) -> dict[str, int]:
  """Returns 'params', 'state_bytes' and 'step_flops' from closed formulas.

  FLOPs count the matrix products of the forward pass, and take the backward
  pass as twice that. Norms, rotations and Muon's own products are left out.
  """
  d, f, n = cfg.d_model, cfg.d_ff, cfg.n_layers
  b, t, v = run.batch_size, run.seq_len, cfg.vocab_size
  d_kv = cfg.kv_heads * cfg.head_dim
  mlp_mats = 3 if cfg.mlp == 'swiglu' else 2
  norm_vecs = 2 if cfg.norm == 'layernorm' else 1
  matrices = n * (2 * d * d + 2 * d * d_kv + mlp_mats * d * f)
  vectors = (2 * n + 1) * norm_vecs * d
  if cfg.qk_norm:
    vectors += n * 2 * cfg.head_dim
  positions = cfg.max_seq_len * d if cfg.positions == 'learned' else 0
  params = v * d + positions + matrices + vectors + residual_overhead(cfg)
  if cfg.residual != 'add':
    # Each destination scores and then sums its sources: 4·b·t·d per source.
    if cfg.residual == 'block_attnres':
      sizes = block_sizes(cfg)
    else:
      sizes = (1,) * (2 * n)
    sources = sum(1 + done + (i > 0) for done, size in enumerate(sizes)
                  for i in range(size)) + len(sizes) + 1
    depth_flops = 4 * b * t * d * sources
  else:
    depth_flops = 0
  forward_flops = (
      n * (4 * b * t * d * (d + d_kv)  # q and o, then k and v.
           + 4 * b * t * t * d  # Every query head still reads all tokens.
           + 2 * mlp_mats * b * t * d * f)
      + 2 * b * t * d * v
      + depth_flops)
  # fp32 weights, plus two Adam moments, or one Muon momentum per matrix.
  floats = 3 * params - (matrices if run.optimizer == 'muon' else 0)
  return {
      'params': params,
      'state_bytes': 4 * floats,
      'step_flops': 3 * forward_flops,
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
# Provided (Project 2): the ablation at equal size.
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


# ---------------------------------------------------------------------------
# Provided (Project 2): Muon for the hidden matrices.
# ---------------------------------------------------------------------------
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
# Provided (Project 2): a scaling law of your own.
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
