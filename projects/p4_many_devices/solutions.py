"""Project 4: reference solution for training on many devices.

The first part of this file is Project 2's solutions.py, unchanged: the model,
the tokenizer, the data and the one-device fit(). Project 4 starts where it
says "Project 4". It changes only how the model is trained: where each array
lives, how the devices talk, and how a run survives a crash.

To run on several CPU devices, set before jax is imported:
XLA_FLAGS=--xla_force_host_platform_device_count=8
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import functools
import json
import math
import os
import pathlib
import re
from typing import Any, NamedTuple

import jax
from jax.flatten_util import ravel_pytree
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp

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
# Parts 1 to 4: the modern pieces, and one model that can switch them.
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


def forward(params: Params, ids: jax.Array, cfg: ModelConfig) -> jax.Array:
  """Maps token ids (B, T) to logits (B, T, V), for any configuration."""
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

  def body(x, block):
    x = x + _attention(block, norm(x, block, 'ln1'), cfg)
    h = norm(x, block, 'ln2')
    if cfg.mlp == 'swiglu':
      h = swiglu(h, block['w_gate'], block['w_up'], block['w_down'])
    else:
      h = jax.nn.gelu(h @ block['w_up'], approximate=False) @ block['w_down']
    return x + h, None

  x, _ = jax.lax.scan(body, x, params['blocks'])
  return norm(x, params, 'ln_f') @ params['wte'].T


# ---------------------------------------------------------------------------
# Provided: everything from here to Part 5 is Project 1.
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
# Part 5: predict the cost, and compare at equal size.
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
  params = v * d + positions + matrices + vectors
  forward_flops = (
      n * (4 * b * t * d * (d + d_kv)  # q and o, then k and v.
           + 4 * b * t * t * d  # Every query head still reads all tokens.
           + 2 * mlp_mats * b * t * d * f)
      + 2 * b * t * d * v)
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
# Part 5, continued: the ablation at equal size.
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
# Part 6: Muon for the hidden matrices.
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


# ===========================================================================
# Project 4: many devices. Everything above is provided.
# ===========================================================================
P = jax.sharding.PartitionSpec
NamedSharding = jax.sharding.NamedSharding

STRATEGIES = ('dp', 'fsdp', 'tp', 'fsdp_tp')

# The mesh axes a strategy needs. 'data' splits the batch (and under FSDP the
# weights); 'model' splits heads and MLP width.
STRATEGY_AXES = {
    'dp': ('data',),
    'fsdp': ('data',),
    'tp': ('model',),
    'fsdp_tp': ('data', 'model'),
}

_COLLECTIVES = ('all-reduce', 'all-gather', 'reduce-scatter', 'all-to-all')


def project_config(
    vocab_size: int, d_model: int = 64, **kw: Any
) -> ModelConfig:
  """Project 2's modern model with sizes that divide on 2, 4 and 8 devices.

  Eight query heads, four key-value heads, and d_ff rounded up to a multiple of
  16 near 8/3 of d_model.
  """
  fields = {'d_model': d_model, 'n_heads': 8, 'n_kv_heads': 4,
            'd_ff': -(-8 * d_model // 3 // 16) * 16, **kw}
  return modern_config(vocab_size, **fields)


@functools.partial(jax.jit, static_argnums=(3,))
def sample_batch(
    tokens: jax.Array, key: jax.Array, step: int | jax.Array, run: RunConfig
) -> jax.Array:
  """Returns the batch fit() uses at this step, shape (B, seq_len + 1)."""
  key = jax.random.fold_in(key, step)
  starts = jax.random.randint(
      key, (run.batch_size, 1), 0, tokens.shape[0] - run.seq_len)
  return tokens[starts + jnp.arange(run.seq_len + 1)]


def local_bytes(tree: Any) -> int:
  """Bytes one device holds for the arrays of ndim >= 1 in tree."""
  return sum(
      x.addressable_shards[0].data.nbytes
      for x in jax.tree_util.tree_leaves(tree)
      if isinstance(x, jax.Array) and x.ndim)


class SimulatedCrash(RuntimeError):
  """Raised on purpose in the middle of a run."""


# ---------------------------------------------------------------------------
# Part 1: a mesh, and one table of logical axes.
# ---------------------------------------------------------------------------
def make_mesh(
    shape: Sequence[int], names: Sequence[str]
) -> jax.sharding.Mesh:
  """Builds a mesh with Auto axes on the first prod(shape) devices.

  Args:
    shape: Devices along each axis, for example (4, 2).
    names: One distinct name per axis, for example ('data', 'model').

  Raises:
    ValueError: if the lengths differ, a size is below 1, a name repeats or
      there are not enough devices.
  """
  shape, names = tuple(shape), tuple(names)
  if len(shape) != len(names) or len(set(names)) != len(names):
    raise ValueError(f'Need one distinct name per axis: {shape}, {names}')
  if any(s < 1 for s in shape) or math.prod(shape) > jax.device_count():
    raise ValueError(
        f'Mesh {shape} does not fit on {jax.device_count()} devices')
  return jax.make_mesh(
      shape, names, devices=jax.devices()[:math.prod(shape)],
      axis_types=(jax.sharding.AxisType.Auto,) * len(shape))


def logical_axes(name: str) -> tuple[str, ...]:
  """Names every dimension of the parameter called name.

  The names are: 'vocab', 'positions', 'embed' (the d_model side), 'layers'
  (the scan axis), 'heads' (query head features), 'kv_heads' (key-value head
  features), 'mlp' (the d_ff side), 'norm' and 'head_dim' (norm gains and
  biases). 'batch' has logical axes ('batch', 'time').

  Raises:
    ValueError: for an unknown name, so that no parameter is placed by chance.
  """
  table = {
      'batch': ('batch', 'time'),
      'wte': ('vocab', 'embed'),
      'wpe': ('positions', 'embed'),
      'wq': ('layers', 'embed', 'heads'),
      'wk': ('layers', 'embed', 'kv_heads'),
      'wv': ('layers', 'embed', 'kv_heads'),
      'wo': ('layers', 'heads', 'embed'),
      'w_gate': ('layers', 'embed', 'mlp'),
      'w_up': ('layers', 'embed', 'mlp'),
      'w_down': ('layers', 'mlp', 'embed'),
      'ln1_g': ('layers', 'norm'), 'ln1_b': ('layers', 'norm'),
      'ln2_g': ('layers', 'norm'), 'ln2_b': ('layers', 'norm'),
      'q_norm_g': ('layers', 'head_dim'), 'k_norm_g': ('layers', 'head_dim'),
      'ln_f_g': ('norm',), 'ln_f_b': ('norm',),
  }
  if name not in table:
    raise ValueError(f'No logical axes for {name!r}')
  return table[name]


def axis_rules(strategy: str) -> dict[str, str]:
  """Maps logical axis names to mesh axis names for one strategy.

  'dp' splits only the batch. 'fsdp' also splits the 'embed' side of the
  weights over 'data'. 'tp' splits 'heads', 'kv_heads' and 'mlp' over 'model'.
  'fsdp_tp' does both. A logical axis that is not listed stays whole.

  Raises:
    ValueError: for an unknown strategy.
  """
  data = {'batch': 'data'}
  fsdp = {**data, 'embed': 'data'}
  tp = {'heads': 'model', 'kv_heads': 'model', 'mlp': 'model'}
  rules = {'dp': data, 'fsdp': fsdp, 'tp': tp, 'fsdp_tp': {**fsdp, **tp}}
  if strategy not in rules:
    raise ValueError(f'Unknown strategy {strategy!r}')
  return rules[strategy]


def logical_to_partition_spec(
    axes: Sequence[str], rules: Mapping[str, str],
    mesh_shape: Mapping[str, int],
) -> jax.sharding.PartitionSpec:
  """Returns a PartitionSpec with one entry per logical axis (Lab 16).

  An entry is the mesh axis that rules names, or None. It is also None if that
  mesh axis is missing, has size 1, or already splits an earlier dimension.
  """
  used, out = set(), []
  for name in axes:
    axis = rules.get(name)
    if axis is None or mesh_shape.get(axis, 1) == 1 or axis in used:
      out.append(None)
    else:
      used.add(axis)
      out.append(axis)
  return P(*out)


def param_specs(
    params: Any, strategy: str, mesh_shape: Mapping[str, int]
) -> Any:
  """Returns a tree like params with a PartitionSpec at every leaf.

  Args:
    params: Arrays or jax.ShapeDtypeStructs, named as init_params names them.
    strategy: One of STRATEGIES.
    mesh_shape: Axis name to size, as dict(mesh.shape).

  Raises:
    ValueError: if a split dimension does not divide evenly.
  """
  rules = axis_rules(strategy)

  def spec_of(path, leaf):
    name = path[-1].key
    spec = logical_to_partition_spec(logical_axes(name), rules, mesh_shape)
    for size, axis in zip(leaf.shape, spec):
      if axis is not None and size % mesh_shape[axis]:
        raise ValueError(
            f'{name}: size {size} does not divide over {axis!r} '
            f'({mesh_shape[axis]} devices)')
    return spec

  return jax.tree_util.tree_map_with_path(spec_of, params)


def state_shardings(
    cfg: ModelConfig, run: RunConfig, strategy: str, mesh: jax.sharding.Mesh
) -> TrainState:
  """Returns a TrainState whose leaves are NamedShardings.

  Parameters follow param_specs. The optimizer's per-parameter arrays (Adam's
  two moments) follow their parameter. Counts, the step and the key are
  replicated. Only shapes are computed; nothing is allocated.

  Raises:
    ValueError: if the mesh lacks an axis of the strategy, or the key-value
      heads do not divide over the 'model' axis.
  """
  axis_rules(strategy)
  mesh_shape = dict(mesh.shape)
  missing = [a for a in STRATEGY_AXES[strategy] if a not in mesh_shape]
  if missing:
    raise ValueError(f'Strategy {strategy!r} needs mesh axes {missing}')
  if ('model' in STRATEGY_AXES[strategy]
      and cfg.kv_heads % mesh_shape['model']):
    # Splitting inside a head would need communication in every layer.
    raise ValueError(
        f"{cfg.kv_heads} key-value heads do not divide over "
        f"{mesh_shape['model']} 'model' devices")
  abstract = jax.eval_shape(lambda: init_state(cfg, run))
  replicated = NamedSharding(mesh, P())
  params = jax.tree_util.tree_map(
      lambda spec: NamedSharding(mesh, spec),
      param_specs(abstract.params, strategy, mesh_shape),
      is_leaf=lambda x: isinstance(x, P))
  # Adam's moments (and Muon's momentum) sit somewhere inside the optimizer
  # state under the same dict keys and with the same shape as their parameter.
  def keys(path):
    return tuple(k.key for k in path
                 if isinstance(k, jax.tree_util.DictKey))

  placed = {
      keys(path): (leaf.shape, sharding)
      for (path, leaf), sharding in zip(
          jax.tree_util.tree_leaves_with_path(abstract.params),
          jax.tree_util.tree_leaves(params))
  }

  def like_its_parameter(path, leaf):
    for name, (shape, sharding) in placed.items():
      if keys(path)[-len(name):] == name and leaf.shape == shape:
        return sharding
    return replicated

  opt_state = jax.tree_util.tree_map_with_path(
      like_its_parameter, abstract.opt_state)
  return TrainState(params, opt_state, replicated, replicated)


def state_bytes_per_device(
    cfg: ModelConfig, strategy: str, mesh_shape: Mapping[str, int]
) -> int:
  """Closed formula: bytes of fp32 parameters and Adam moments on one device.

  Write the parameter count as V + E + A: V in the norm vectors, E in the
  embedding tables, A in the attention and MLP matrices. With D 'data' devices
  and M 'model' devices the device holds 12 bytes per entry of V + E + A under
  'dp', V + (E + A) / D under 'fsdp', V + E + A / M under 'tp' and
  V + E / D + A / (D M) under 'fsdp_tp'.
  """
  vectors, tables, matrices = _param_groups(cfg)
  d, m = _degrees(strategy, mesh_shape)
  split_by_data = d if 'embed' in axis_rules(strategy) else 1
  total = (vectors + tables // split_by_data
           + matrices // (split_by_data * m))
  return 12 * total


def _degrees(strategy, mesh_shape):
  """(D, M): the size of each axis the strategy uses, else 1."""
  used = STRATEGY_AXES[strategy]
  return tuple(mesh_shape[a] if a in used else 1 for a in ('data', 'model'))


def _param_groups(cfg):
  """(norm vectors, embedding tables, attention and MLP matrices) in entries."""
  d, n = cfg.d_model, cfg.n_layers
  d_kv = cfg.kv_heads * cfg.head_dim
  mlp_mats = 3 if cfg.mlp == 'swiglu' else 2
  matrices = n * (2 * d * d + 2 * d * d_kv + mlp_mats * d * cfg.d_ff)
  positions = cfg.max_seq_len if cfg.positions == 'learned' else 0
  tables = (cfg.vocab_size + positions) * d
  total = predict_cost(cfg, RunConfig())['params']
  return total - tables - matrices, tables, matrices


# ---------------------------------------------------------------------------
# Part 2: the same training run, spread out by the compiler (GSPMD).
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def make_sharded_step(
    cfg: ModelConfig, run: RunConfig, strategy: str, mesh: jax.sharding.Mesh
) -> Any:
  """Returns a jitted step(state, chunk) -> (state, loss) with fixed shardings.

  The body is the one-device step of fit(). Only in_shardings and
  out_shardings say where arrays live; the compiler adds the collectives.
  chunk has shape (B, seq_len + 1).

  Raises:
    ValueError: if the batch does not divide over the 'data' axis, or for the
      reasons of state_shardings.
  """
  shardings = state_shardings(cfg, run, strategy, mesh)
  batch_spec = logical_to_partition_spec(
      logical_axes('batch'), axis_rules(strategy), dict(mesh.shape))
  data_devices = _degrees(strategy, dict(mesh.shape))[0]
  if run.batch_size % data_devices:
    raise ValueError(
        f'batch_size {run.batch_size} does not divide over {data_devices}')
  tx = make_optimizer(run)

  def step(state, chunk):
    loss, grads = jax.value_and_grad(
        lambda p: jnp.mean(token_losses(p, chunk[:, :-1], chunk[:, 1:], cfg))
    )(state.params)
    updates, opt_state = tx.update(grads, state.opt_state, state.params)
    params = optax.apply_updates(state.params, updates)
    return TrainState(params, opt_state, state.step + 1, state.key), loss

  return jax.jit(
      step,
      in_shardings=(shardings, NamedSharding(mesh, batch_spec)),
      out_shardings=(shardings, NamedSharding(mesh, P())))


def sharded_fit(
    corpus: Corpus, cfg: ModelConfig, run: RunConfig, strategy: str,
    mesh: jax.sharding.Mesh, state: TrainState | None = None,
    until: int | None = None,
) -> tuple[TrainState, list[dict[str, float]]]:
  """fit() on a mesh: the same batches, the same history, the same weights.

  A given state may live on any devices or mesh; it is moved to this strategy's
  layout first. History rows are the same as fit()'s.
  """
  if len(corpus.train_ids) <= run.seq_len:
    raise ValueError('The training text is shorter than one sequence')
  step_fn = make_sharded_step(cfg, run, strategy, mesh)
  state = init_state(cfg, run) if state is None else state
  state = jax.device_put(state, state_shardings(cfg, run, strategy, mesh))
  until = run.steps if until is None else until
  # The host draws the batch on one device; the step spreads it over the mesh.
  tokens = jnp.asarray(corpus.train_ids)
  key = jnp.asarray(np.asarray(jax.random.key_data(state.key)))
  key = jax.random.wrap_key_data(key)
  history = []
  step = int(state.step)
  while step < until:
    n_steps = min(run.eval_every - step % run.eval_every, until - step)
    losses = []
    for i in range(step, step + n_steps):
      chunk = np.asarray(sample_batch(tokens, key, i, run))
      state, loss = step_fn(state, chunk)
      losses.append(loss)
    step += n_steps
    losses = np.asarray([float(x) for x in losses], np.float32)
    if not np.all(np.isfinite(losses)):
      raise FloatingPointError(f'Loss is not finite before step {step}')
    history.append({
        'step': step,
        'train_nats': float(np.mean(losses)),
        'val_bpb': evaluate(state.params, corpus, cfg, run.seq_len),
    })
  return state, history


# ---------------------------------------------------------------------------
# Part 3: the collectives written by hand, and counted.
# ---------------------------------------------------------------------------
def count_collectives(fn: Any, *args: Any) -> dict[str, int]:
  """Counts collective operations in the compiled HLO of a jitted function.

  Returns counts for 'all-reduce', 'all-gather', 'reduce-scatter' and
  'all-to-all'. One operation may carry several arrays. An operation inside a
  scan body is counted once, however many layers the scan runs.
  """
  text = fn.lower(*args).compile().as_text()
  return {
      name: len(re.findall(rf'(?<=\s){name}(?:-start)?\(', text))
      for name in _COLLECTIVES
  }


def make_shard_map_swiglu(mesh: jax.sharding.Mesh) -> Any:
  """Returns a jitted tensor-parallel swiglu(x, w_gate, w_up, w_down).

  Each 'model' device gets columns of w_gate and w_up and the matching rows of
  w_down, and x whole. Its output is one term of a sum, so a single psum ends
  the function (Lab 14).
  """
  def local(x, w_gate, w_up, w_down):
    return jax.lax.psum(swiglu(x, w_gate, w_up, w_down), 'model')

  return jax.jit(jax.shard_map(
      local, mesh=mesh,
      in_specs=(P(), P(None, 'model'), P(None, 'model'), P('model')),
      out_specs=P()))


def make_shard_map_dp_grads(cfg: ModelConfig, mesh: jax.sharding.Mesh) -> Any:
  """Returns a jitted data-parallel grads(params, x, y) -> (loss, grads).

  Each 'data' device takes an equal share of x and y, computes the gradient of
  its own mean loss, and averages loss and gradients with one pmean of one flat
  vector. The result equals the one-device mean over the whole batch.
  """
  def local(params, x, y):
    # Without this cast, JAX knows params are equal everywhere and makes grad
    # add up the gradients itself (a hidden psum). The pmean would then average
    # equal sums, and the result would be D times too large.
    params = jax.tree_util.tree_map(
        lambda p: jax.lax.pcast(p, 'data', to='varying'), params)
    loss, grads = jax.value_and_grad(
        lambda p: jnp.mean(token_losses(p, x, y, cfg)))(params)
    flat, unravel = ravel_pytree((loss, grads))
    return unravel(jax.lax.pmean(flat, 'data'))

  return jax.jit(jax.shard_map(
      local, mesh=mesh, in_specs=(P(), P('data'), P('data')), out_specs=P()))


# ---------------------------------------------------------------------------
# Part 4: checkpoints that do not depend on the mesh.
# ---------------------------------------------------------------------------
def save_checkpoint(directory: str | os.PathLike, state: TrainState) -> None:
  """Saves the whole state with Orbax under directory, numbered by its step."""
  raw = state._replace(key=jax.random.key_data(state.key))
  with ocp.CheckpointManager(os.path.abspath(directory)) as manager:
    manager.save(int(state.step), args=ocp.args.StandardSave(raw))
    manager.wait_until_finished()


def restore_checkpoint(
    directory: str | os.PathLike, cfg: ModelConfig, run: RunConfig,
    strategy: str, mesh: jax.sharding.Mesh,
) -> TrainState:
  """Loads the latest checkpoint straight into the layout of strategy on mesh.

  The mesh and strategy may differ from those that saved it.

  Raises:
    FileNotFoundError: if there is no checkpoint.
  """
  with ocp.CheckpointManager(os.path.abspath(directory)) as manager:
    step = manager.latest_step()
    if step is None:
      raise FileNotFoundError(f'No checkpoint in {directory}')
    abstract = jax.eval_shape(lambda: init_state(cfg, run))
    abstract = abstract._replace(
        key=jax.eval_shape(jax.random.key_data, abstract.key))
    target = jax.tree_util.tree_map(
        lambda a, s: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=s),
        abstract, state_shardings(cfg, run, strategy, mesh))
    raw = manager.restore(step, args=ocp.args.StandardRestore(target))
  return raw._replace(key=jax.random.wrap_key_data(raw.key))


def train_with_checkpoints(
    corpus: Corpus, cfg: ModelConfig, run: RunConfig, strategy: str,
    mesh: jax.sharding.Mesh, directory: str | os.PathLike, save_every: int,
    crash_at: int | None = None,
) -> tuple[TrainState, list[dict[str, float]]]:
  """Trains to run.steps, resuming from the latest checkpoint in directory.

  Saves after every save_every steps and after the last step. If crash_at is
  given, raises SimulatedCrash once that step has finished and before anything
  is saved for it.

  Returns:
    The final state and the history rows of this call only.
  """
  if save_every < 1:
    raise ValueError('save_every must be at least 1')
  try:
    state = restore_checkpoint(directory, cfg, run, strategy, mesh)
  except FileNotFoundError:
    state = init_state(cfg, run)
  history = []
  step = int(state.step)
  while step < run.steps:
    until = min(run.steps, (step // save_every + 1) * save_every)
    if crash_at is not None and step < crash_at <= until:
      until = crash_at
    state, rows = sharded_fit(
        corpus, cfg, run, strategy, mesh, state=state, until=until)
    history += rows
    step = until
    if step == crash_at:
      raise SimulatedCrash(f'Crash after step {step}')
    if step % save_every == 0 or step == run.steps:
      save_checkpoint(directory, state)
  return state, history


# ---------------------------------------------------------------------------
# Part 5: what it costs.
# ---------------------------------------------------------------------------
def predicted_comm_bytes(
    cfg: ModelConfig, run: RunConfig, strategy: str,
    mesh_shape: Mapping[str, int],
) -> dict[str, float]:
  """Bytes one device sends per step in a hand-written, fp32 implementation.

  Ring costs (Lab 13), for a payload of B bytes over N devices: all-reduce
  2 (N-1)/N B; all-gather and reduce-scatter (N-1)/N B. With V, E, A as in
  state_bytes_per_device, D 'data' and M 'model' devices:

  * 'dp': all-reduce the gradients, B = 4 (V + E + A).
  * 'fsdp': with S = E + A the split weights, all-gather them twice (forward
    and backward) and reduce-scatter their gradients once, each B = 4 S.
    All-reduce the gradients of V.
  * 'tp': per layer, all-reduce the attention output and the MLP output in the
    forward pass and two tensors in the backward pass, each B = 4 b t d. Also
    all-reduce the gradients of the shared QK-Norm gains, 2 head_dim per layer.
    b is the batch size and t = run.seq_len.
  * 'fsdp_tp': the 'fsdp' terms with S = E + A / M, and the 'tp' terms with
    b / D.

  The compiler's own programs (make_sharded_step) may send more.

  Returns:
    'all-reduce', 'all-gather', 'reduce-scatter' and 'total'.
  """
  vectors, tables, matrices = _param_groups(cfg)
  d, m = _degrees(strategy, mesh_shape)
  ring = lambda n, entries: (n - 1) / n * 4 * entries
  out = {'all-reduce': 0.0, 'all-gather': 0.0, 'reduce-scatter': 0.0}
  if strategy == 'dp':
    out['all-reduce'] = 2 * ring(d, vectors + tables + matrices)
  if strategy in ('fsdp', 'fsdp_tp'):
    split = tables + matrices / m
    out['all-gather'] = 2 * ring(d, split)
    out['reduce-scatter'] = ring(d, split)
    out['all-reduce'] = 2 * ring(d, vectors)
  if strategy in ('tp', 'fsdp_tp'):
    activation = run.batch_size // d * run.seq_len * cfg.d_model
    gains = 2 * cfg.head_dim if cfg.qk_norm else 0
    out['all-reduce'] += 2 * ring(m, cfg.n_layers * (4 * activation + gains))
  out['total'] = sum(out.values())
  return out


def mfu_report(
    cfg: ModelConfig, run: RunConfig, n_devices: int, peak_flops: float,
    step_time_s: float, useful_steps: int, wall_s: float,
) -> dict[str, float]:
  """Says how much of the hardware the run turned into training.

  Args:
    cfg: The model.
    run: The run; only batch_size and seq_len matter.
    n_devices: Devices used.
    peak_flops: Peak FLOP/s of ONE device.
    step_time_s: Seconds of a normal training step.
    useful_steps: Steps that are part of the final model.
    wall_s: Total seconds, with compiling, evaluation, saving and redone steps.

  Returns:
    'step_flops'; 'mfu', model FLOPs over peak FLOPs during a normal step;
    'goodput', the share of wall_s spent on useful normal steps; and
    'effective_mfu', their product.
  """
  if min(n_devices, peak_flops, step_time_s, wall_s) <= 0 or useful_steps < 0:
    raise ValueError('Devices, peak, times must be positive and steps >= 0')
  flops = predict_cost(cfg, run)['step_flops']
  mfu = flops / (step_time_s * n_devices * peak_flops)
  goodput = useful_steps * step_time_s / wall_s
  return {'step_flops': flops, 'mfu': mfu, 'goodput': goodput,
          'effective_mfu': mfu * goodput}
