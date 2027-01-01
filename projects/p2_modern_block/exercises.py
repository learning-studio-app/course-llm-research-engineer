"""Project 2: starter for the modern block.

Project 1's interface is unchanged. New ModelConfig and RunConfig fields have
defaults that reproduce Project 1 exactly, so an old configuration still gives
the same parameters, the same logits and the same training run.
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
  raise NotImplementedError('init_params')


def rms_norm(x: jax.Array, gain: jax.Array, eps: float = 1e-5) -> jax.Array:
  """Returns gain * x / sqrt(mean(x²) + eps) over the last axis (Lab 07).

  The mean is taken in float32, and the result has the dtype of x.
  """
  raise NotImplementedError('rms_norm')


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
  raise NotImplementedError('apply_rope')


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
  raise NotImplementedError('grouped_attention')


def swiglu(
    x: jax.Array, w_gate: jax.Array, w_up: jax.Array, w_down: jax.Array
) -> jax.Array:
  """Returns (silu(x @ w_gate) * (x @ w_up)) @ w_down (Lab 07)."""
  raise NotImplementedError('swiglu')


def forward(params: Params, ids: jax.Array, cfg: ModelConfig) -> jax.Array:
  """Maps token ids (B, T) to logits (B, T, V), for any configuration."""
  raise NotImplementedError('forward')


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
  raise NotImplementedError('predict_cost')


def match_d_ff(cfg: ModelConfig, target_params: int) -> int:
  """Returns the d_ff that brings cfg closest to target_params parameters.

  Use it to compare two blocks at equal size: SwiGLU has three MLP matrices
  instead of two, and GQA and RoPE free parameters that the MLP can take.

  Raises:
    ValueError: if the target is too small even for d_ff = 1.
  """
  raise NotImplementedError('match_d_ff')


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
  raise NotImplementedError('ablation_ladder')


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
  raise NotImplementedError('newton_schulz')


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
  raise NotImplementedError('muon')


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
  raise NotImplementedError('fit_power_law')
