"""Project 1: reference solution for the simple LLM.

The names and signatures here are the contract that Projects 2 to 8 keep.
Later projects change what is inside them, never how they are called.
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


# ---------------------------------------------------------------------------
# Provided: the configuration and state types.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
  """Shape of the model. Project 2 adds fields; it never removes one."""

  vocab_size: int
  max_seq_len: int = 64
  n_layers: int = 2
  d_model: int = 64
  n_heads: int = 4
  d_ff: int = 256
  use_positions: bool = True
  eps: float = 1e-5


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


def make_optimizer(run: RunConfig) -> optax.GradientTransformation:
  """AdamW with a linear warmup, cosine decay and global-norm clipping."""
  schedule = optax.warmup_cosine_decay_schedule(
      init_value=0.0,
      peak_value=run.learning_rate,
      warmup_steps=run.warmup_steps,
      decay_steps=max(run.steps, run.warmup_steps + 1),
      end_value=0.1 * run.learning_rate,
  )
  return optax.chain(
      optax.clip_by_global_norm(run.grad_clip),
      optax.adamw(schedule, b2=0.95, weight_decay=run.weight_decay),
  )


# ---------------------------------------------------------------------------
# Part 1: assemble the model from your labs.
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


def init_params(key: jax.Array, cfg: ModelConfig) -> Params:
  """Initializes the GPT-2-style parameters with stacked blocks (Lab 02)."""
  if cfg.d_model % cfg.n_heads:
    raise ValueError('d_model must be divisible by n_heads')
  d, f, n = cfg.d_model, cfg.d_ff, cfg.n_layers
  k_tok, k_pos, k_blocks = jax.random.split(key, 3)
  small = 0.02 / math.sqrt(2 * n)
  shapes = {
      'wq': ((d, d), 0.02), 'wk': ((d, d), 0.02), 'wv': ((d, d), 0.02),
      'wo': ((d, d), small), 'w_up': ((d, f), 0.02), 'w_down': ((f, d), small),
  }
  blocks = {
      name: jax.random.normal(k, (n, *shape)) * std
      for k, (name, (shape, std)) in zip(
          jax.random.split(k_blocks, len(shapes)), shapes.items())
  }
  for name in ('ln1', 'ln2'):
    blocks[f'{name}_g'] = jnp.ones((n, d))
    blocks[f'{name}_b'] = jnp.zeros((n, d))
  return {
      'wte': jax.random.normal(k_tok, (cfg.vocab_size, d)) * 0.02,
      'wpe': jax.random.normal(k_pos, (cfg.max_seq_len, d)) * 0.02,
      'blocks': blocks,
      'ln_f_g': jnp.ones(d),
      'ln_f_b': jnp.zeros(d),
  }


def _layer_norm(x, gain, bias, eps):
  mean = jnp.mean(x, -1, keepdims=True)
  var = jnp.mean(jnp.square(x - mean), -1, keepdims=True)
  return gain * (x - mean) * jax.lax.rsqrt(var + eps) + bias


def _attention(block, x, cfg):
  b, t, d = x.shape
  split = lambda u: u.reshape(b, t, cfg.n_heads, -1).transpose(0, 2, 1, 3)
  q, k, v = (split(x @ block[w]) for w in ('wq', 'wk', 'wv'))
  scores = q @ k.swapaxes(-1, -2) / math.sqrt(d // cfg.n_heads)
  mask = jnp.tril(jnp.ones((t, t), dtype=bool))
  probs = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
  return (probs @ v).transpose(0, 2, 1, 3).reshape(b, t, d) @ block['wo']


def forward(params: Params, ids: jax.Array, cfg: ModelConfig) -> jax.Array:
  """Maps token ids (B, T) to logits (B, T, V) (Lab 02)."""
  t = ids.shape[1]
  if t > cfg.max_seq_len:
    raise ValueError(f'{t} tokens exceed max_seq_len {cfg.max_seq_len}')
  x = params['wte'][ids]
  if cfg.use_positions:
    x = x + params['wpe'][:t]

  def body(x, block):
    h = _layer_norm(x, block['ln1_g'], block['ln1_b'], cfg.eps)
    x = x + _attention(block, h, cfg)
    h = _layer_norm(x, block['ln2_g'], block['ln2_b'], cfg.eps)
    h = jax.nn.gelu(h @ block['w_up'], approximate=False) @ block['w_down']
    return x + h, None

  x, _ = jax.lax.scan(body, x, params['blocks'])
  x = _layer_norm(x, params['ln_f_g'], params['ln_f_b'], cfg.eps)
  return x @ params['wte'].T


def token_losses(
    params: Params, x: jax.Array, y: jax.Array, cfg: ModelConfig
) -> jax.Array:
  """Returns the cross-entropy of every target in nats, shape (B, T) (Lab 03)."""
  log_probs = jax.nn.log_softmax(forward(params, x, cfg).astype(jnp.float32))
  return -jnp.take_along_axis(log_probs, y[..., None], axis=-1)[..., 0]


# ---------------------------------------------------------------------------
# Part 2: data without leakage, and baselines worth beating.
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
# Part 3: train, evaluate, stop and resume.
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
# Part 4: predict the cost before you run.
# ---------------------------------------------------------------------------
def predict_cost(cfg: ModelConfig, run: RunConfig) -> dict[str, int]:
  """Returns 'params', 'state_bytes' and 'step_flops' from closed formulas."""
  d, f, n = cfg.d_model, cfg.d_ff, cfg.n_layers
  b, t, v = run.batch_size, run.seq_len, cfg.vocab_size
  params = (v + cfg.max_seq_len) * d + n * (4 * d * d + 2 * d * f + 4 * d) + 2 * d
  forward_flops = (
      n * (8 * b * t * d * d + 4 * b * t * t * d + 4 * b * t * d * f)
      + 2 * b * t * d * v)
  return {
      'params': params,
      'state_bytes': 3 * 4 * params,  # fp32 weights and two Adam moments.
      'step_flops': 3 * forward_flops,  # The backward pass costs about 2x.
  }


# ---------------------------------------------------------------------------
# Part 5: a controlled comparison, and text from the model.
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
