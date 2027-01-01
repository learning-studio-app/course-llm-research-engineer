"""Project 5: reference solution for specializing the simple LLM.

The file has two halves. The first is Project 1's reference (model, tokenizer,
training, save and load), unchanged and provided. The second, from "Project 5"
on, post-trains that model: SFT, LoRA, DPO and GRPO.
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
# Provided (Project 1): the model and tokenizer.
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
# Provided (Project 1): data and baselines.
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
# Provided (Project 1): training, evaluation, save and load.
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
# Provided (Project 1): cost.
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
# Provided (Project 1): comparison and generation.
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


# ===========================================================================
# Project 5
# ===========================================================================

# ---------------------------------------------------------------------------
# Provided: the task. Reverse a short word, answered in a chat format.
# ---------------------------------------------------------------------------
# The chat text is spelled one byte per token (ids 0 to 255), so the model sees
# every letter. The three special tokens are new rows of the embedding table.
IM_START, IM_END, PAD = 256, 257, 258
LETTERS = 'abcdefgh'
LORA_TARGETS = ('wq', 'wk', 'wv', 'wo', 'w_up', 'w_down')

Lora = dict[str, dict[str, jax.Array]]


class Batch(NamedTuple):
  """Shifted tokens, shape (N, T). mask is 1 where the target y is scored."""

  x: jax.Array
  y: jax.Array
  mask: jax.Array


def make_words(
    n: int, seed: int = 0, min_len: int = 3, max_len: int = 4,
    letters: str = LETTERS,
) -> list[str]:
  """Returns n distinct random words, so held-out words are truly unseen."""
  possible = sum(len(letters)**k for k in range(min_len, max_len + 1))
  if n > possible:
    raise ValueError(f'Only {possible} words exist, asked for {n}')
  rng = np.random.default_rng(seed)
  words = {}
  while len(words) < n:
    length = rng.integers(min_len, max_len + 1)
    words[''.join(letters[i] for i in rng.integers(len(letters), size=length))] = None
  return list(words)


def wrong_answer(word: str, rng: np.random.Generator) -> str:
  """Returns a wrong reply: the word itself, or its reversal with one slip."""
  answer = word[::-1]
  if word != answer and rng.random() < 0.5:
    return word
  i = rng.integers(len(answer))
  others = [c for c in LETTERS if c != answer[i]]
  return answer[:i] + others[rng.integers(len(others))] + answer[i + 1:]


def sft_examples(
    words: Sequence[str], copy_rate: float = 0.5, seed: int = 0
) -> list[tuple[str, str]]:
  """Returns (word, reply) demonstrations; some replies only copy the word.

  Real instruction data is sloppy too. A model trained on this data learns
  both behaviours, and post-training has to pick the right one.
  """
  rng = np.random.default_rng(seed)
  return [(w, w if rng.random() < copy_rate else w[::-1]) for w in words]


# ---------------------------------------------------------------------------
# Part 1: the chat template, the masked loss and the checker.
# ---------------------------------------------------------------------------
def add_special_tokens(
    params: Params, cfg: ModelConfig, seed: int = 0
) -> tuple[Params, ModelConfig]:
  """Appends embedding rows for IM_START, IM_END and PAD (Lab 17).

  The old rows keep their ids and values. Each new row is the mean of the old
  rows plus noise with standard deviation 0.02. The output layer is tied to the
  embedding, so it grows too. Raise ValueError if cfg.vocab_size is not 256.
  """
  if cfg.vocab_size != IM_START:
    raise ValueError('Expected a byte-level model with vocab_size 256')
  wte = params['wte']
  noise = jax.random.normal(jax.random.key(seed), (3, wte.shape[1]))
  new_rows = jnp.mean(wte, axis=0) + 0.02 * noise
  params = dict(params, wte=jnp.concatenate([wte, new_rows.astype(wte.dtype)]))
  return params, replace(cfg, vocab_size=cfg.vocab_size + 3)


def encode_chat(prompt: str, reply: str) -> tuple[list[int], list[int]]:
  """Serializes one exchange and marks the tokens the model must produce.

  The text is, with the two markers as single tokens and everything else as
  UTF-8 bytes:

    <|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n{reply}<|im_end|>

  mask[i] is 1 on the reply bytes and on the final <|im_end|>, else 0.
  """
  head = [IM_START, *b'user\n', *prompt.encode('utf-8'), IM_END, *b'\n',
          IM_START, *b'assistant\n']
  tail = [*reply.encode('utf-8'), IM_END]
  return head + tail, [0] * len(head) + [1] * len(tail)


def make_batch(
    pairs: Sequence[tuple[str, str]], max_seq_len: int
) -> Batch:
  """Encodes (prompt, reply) pairs into one right-padded, shifted Batch.

  x and y have max_seq_len - 1 columns, with y[:, t] the token after x[:, t].
  mask[:, t] says whether y[:, t] is a reply token. Raise ValueError if an
  example is longer than max_seq_len; a cut answer would train a wrong one.
  """
  ids = np.full((len(pairs), max_seq_len), PAD, np.int32)
  mask = np.zeros((len(pairs), max_seq_len), np.float32)
  for row, (prompt, reply) in enumerate(pairs):
    tokens, scored = encode_chat(prompt, reply)
    if len(tokens) > max_seq_len:
      raise ValueError(f'{len(tokens)} tokens exceed {max_seq_len}')
    ids[row, :len(tokens)] = tokens
    mask[row, :len(tokens)] = scored
  return Batch(jnp.asarray(ids[:, :-1]), jnp.asarray(ids[:, 1:]),
               jnp.asarray(mask[:, 1:]))


def masked_loss(
    logits: jax.Array, targets: jax.Array, mask: jax.Array
) -> jax.Array:
  """Returns the mean cross-entropy over the targets where mask is 1.

  logits is (B, T, V), targets and mask are (B, T). An all-zero mask gives 0.
  """
  log_probs = jax.nn.log_softmax(logits.astype(jnp.float32))
  nll = -jnp.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
  return jnp.sum(nll * mask) / jnp.maximum(jnp.sum(mask), 1.0)


def sft_loss(params: Params, batch: Batch, cfg: ModelConfig) -> jax.Array:
  """Returns the reply-only loss of the model on a Batch."""
  return masked_loss(forward(params, batch.x, cfg), batch.y, batch.mask)


def check_answer(completion: Sequence[int], word: str) -> float:
  """Returns 1.0 only for the exact reversal followed by IM_END, else 0.0.

  completion holds the generated token ids. Everything after the first IM_END
  is ignored. This is the accuracy metric now and the reward in Part 4.
  """
  tokens = [int(t) for t in completion]
  if IM_END not in tokens:
    return 0.0
  return float(tokens[:tokens.index(IM_END)]
               == list(word[::-1].encode('utf-8')))


# ---------------------------------------------------------------------------
# Provided: one training loop and one sampler for every stage.
# ---------------------------------------------------------------------------
def train(
    trainable: Any, loss_fn: Any, data: Any, steps: int, lr: float,
    batch_size: int = 32, seed: int = 0,
) -> tuple[Any, np.ndarray]:
  """Minimizes loss_fn(trainable, minibatch) with AdamW.

  data is a pytree of arrays that share their first axis. Only trainable is
  updated: whatever loss_fn closes over stays frozen.
  """
  schedule = optax.warmup_cosine_decay_schedule(
      0.0, lr, max(1, steps // 10), max(steps, 2), 0.1 * lr)
  tx = optax.chain(optax.clip_by_global_norm(1.0),
                   optax.adamw(schedule, weight_decay=0.01))

  def one_step(carry, rows):
    trainable, opt_state = carry
    batch = jax.tree_util.tree_map(lambda a: a[rows], data)
    loss, grads = jax.value_and_grad(loss_fn)(trainable, batch)
    updates, opt_state = tx.update(grads, opt_state, trainable)
    return (optax.apply_updates(trainable, updates), opt_state), loss

  size = jax.tree_util.tree_leaves(data)[0].shape[0]
  rows = jax.random.randint(
      jax.random.key(seed), (steps, batch_size), 0, size)
  (trainable, _), losses = jax.jit(
      lambda c: jax.lax.scan(one_step, c, rows))((trainable, tx.init(trainable)))
  if not bool(jnp.all(jnp.isfinite(losses))):
    raise FloatingPointError('Loss is not finite')
  return trainable, np.asarray(losses)


@functools.partial(jax.jit, static_argnums=(4, 5))
def _sample(params, ids, lengths, key, cfg, max_new, temperature):
  rows = jnp.arange(ids.shape[0])

  def one_token(carry, i):
    ids, done = carry
    logits = forward(params, ids[:, :-1], cfg)[rows, lengths + i - 1]
    drawn = jax.random.categorical(
        jax.random.fold_in(key, i), logits / jnp.maximum(temperature, 1e-6))
    token = jnp.where(temperature > 0, drawn, jnp.argmax(logits, axis=-1))
    token = jnp.where(done, PAD, token)
    ids = ids.at[rows, lengths + i].set(token)
    return (ids, done | (token == IM_END)), (token, ~done)

  start = (ids, jnp.zeros(ids.shape[0], bool))
  (ids, _), (tokens, live) = jax.lax.scan(
      one_token, start, jnp.arange(max_new))
  return ids, tokens.T, live.T


def sample_completions(
    params: Params, words: Sequence[str], cfg: ModelConfig, key: jax.Array,
    temperature: float = 1.0, max_new: int = 6,
) -> tuple[Batch, np.ndarray]:
  """Generates one reply per word; temperature 0 is greedy.

  Returns a Batch whose mask marks the generated targets (up to and including
  IM_END), and the generated ids, shape (len(words), max_new).
  """
  prompts = [encode_chat(w, '')[0][:-1] for w in words]
  lengths = np.asarray([len(p) for p in prompts], np.int32)
  if lengths.max() + max_new > cfg.max_seq_len:
    raise ValueError('Prompt and reply do not fit in max_seq_len')
  ids = np.full((len(words), cfg.max_seq_len), PAD, np.int32)
  for row, p in enumerate(prompts):
    ids[row, :len(p)] = p
  ids, tokens, live = _sample(
      params, jnp.asarray(ids), jnp.asarray(lengths), key, cfg, max_new,
      float(temperature))
  # Target t of the shifted batch is ids[t + 1].
  positions = jnp.arange(cfg.max_seq_len - 1) + 1
  first = jnp.asarray(lengths)[:, None]
  mask = (positions >= first) & (positions < first + live.sum(1)[:, None])
  batch = Batch(ids[:, :-1], ids[:, 1:], mask.astype(jnp.float32))
  return batch, np.asarray(tokens)


def task_accuracy(
    params: Params, words: Sequence[str], cfg: ModelConfig
) -> float:
  """Returns the share of words the model reverses exactly, decoding greedily."""
  _, tokens = sample_completions(
      params, words, cfg, jax.random.key(0), temperature=0.0)
  return float(np.mean([check_answer(t, w) for t, w in zip(tokens, words)]))


# ---------------------------------------------------------------------------
# Part 2: LoRA.
# ---------------------------------------------------------------------------
def lora_init(key: jax.Array, params: Params, rank: int) -> Lora:
  """Returns {'a', 'b'} factors for every matrix in LORA_TARGETS (Lab 17).

  A stacked weight (layers, d_in, d_out) gets 'a' of shape (layers, d_in, rank),
  drawn from N(0, 1 / d_in), and 'b' of zeros, shape (layers, rank, d_out).
  Raise ValueError if rank < 1.
  """
  if rank < 1:
    raise ValueError('rank must be positive')
  lora = {}
  for name, k in zip(LORA_TARGETS, jax.random.split(key, len(LORA_TARGETS))):
    layers, d_in, d_out = params['blocks'][name].shape
    lora[name] = {
        'a': jax.random.normal(k, (layers, d_in, rank)) / math.sqrt(d_in),
        'b': jnp.zeros((layers, rank, d_out)),
    }
  return lora


def lora_linear(
    x: jax.Array, w: jax.Array, adapter: Mapping[str, jax.Array],
    alpha: float | None = None,
) -> jax.Array:
  """Returns x @ w + (alpha / rank) * (x @ a) @ b; alpha defaults to rank."""
  rank = adapter['a'].shape[-1]
  scale = 1.0 if alpha is None else alpha / rank
  return x @ w + scale * ((x @ adapter['a']) @ adapter['b'])


def apply_lora(
    params: Params, lora: Lora, alpha: float | None = None
) -> Params:
  """Returns new params with (alpha / rank) * a @ b merged into each target.

  alpha defaults to rank. params is not changed.
  """
  blocks = dict(params['blocks'])
  for name, adapter in lora.items():
    rank = adapter['a'].shape[-1]
    scale = 1.0 if alpha is None else alpha / rank
    blocks[name] = blocks[name] + scale * (adapter['a'] @ adapter['b'])
  return dict(params, blocks=blocks)


def lora_forward(
    params: Params, lora: Lora, ids: jax.Array, cfg: ModelConfig,
    alpha: float | None = None,
) -> jax.Array:
  """Provided: forward with the adapters kept separate, through lora_linear."""
  b, t = ids.shape
  x = params['wte'][ids]
  if cfg.use_positions:
    x = x + params['wpe'][:t]

  def body(x, layer):
    block, adapters = layer
    linear = lambda u, name: lora_linear(u, block[name], adapters[name], alpha)
    split = lambda u: u.reshape(b, t, cfg.n_heads, -1).transpose(0, 2, 1, 3)
    h = _layer_norm(x, block['ln1_g'], block['ln1_b'], cfg.eps)
    q, k, v = (split(linear(h, w)) for w in ('wq', 'wk', 'wv'))
    scores = q @ k.swapaxes(-1, -2) / math.sqrt(q.shape[-1])
    mask = jnp.tril(jnp.ones((t, t), dtype=bool))
    probs = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
    x = x + linear((probs @ v).transpose(0, 2, 1, 3).reshape(x.shape), 'wo')
    h = _layer_norm(x, block['ln2_g'], block['ln2_b'], cfg.eps)
    h = jax.nn.gelu(linear(h, 'w_up'), approximate=False)
    return x + linear(h, 'w_down'), None

  x, _ = jax.lax.scan(body, x, (params['blocks'], lora))
  x = _layer_norm(x, params['ln_f_g'], params['ln_f_b'], cfg.eps)
  return x @ params['wte'].T


def train_lora(
    params: Params, lora: Lora, batch: Batch, cfg: ModelConfig, steps: int,
    lr: float = 1e-2, batch_size: int = 32, seed: int = 0,
) -> Lora:
  """Runs SFT on the adapters only, with params frozen. Uses train()."""
  def loss_fn(adapters, minibatch):
    return sft_loss(apply_lora(params, adapters), minibatch, cfg)

  return train(lora, loss_fn, batch, steps, lr, batch_size, seed)[0]


# ---------------------------------------------------------------------------
# Part 3: DPO.
# ---------------------------------------------------------------------------
def preference_batches(
    words: Sequence[str], max_seq_len: int, seed: int = 0
) -> tuple[Batch, Batch]:
  """Provided: (chosen, rejected) batches with the same prompts, row by row."""
  rng = np.random.default_rng(seed)
  chosen = make_batch([(w, w[::-1]) for w in words], max_seq_len)
  rejected = make_batch(
      [(w, wrong_answer(w, rng)) for w in words], max_seq_len)
  return chosen, rejected


def sequence_logprobs(
    params: Params, batch: Batch, cfg: ModelConfig
) -> jax.Array:
  """Returns log p(reply | prompt) for each row, shape (B,), in nats.

  This is a sum over the reply tokens, including IM_END, not a mean.
  """
  losses = token_losses(params, batch.x, batch.y, cfg)
  return -jnp.sum(losses * batch.mask, axis=-1)


def dpo_loss(
    policy_chosen: jax.Array, policy_rejected: jax.Array,
    ref_chosen: jax.Array, ref_rejected: jax.Array, beta: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
  """Returns (loss, margin) of DPO from four (B,) sequence log-probabilities.

  margin = beta * ((policy_chosen - ref_chosen) -
                   (policy_rejected - ref_rejected)), one per pair, and the
  loss is -mean(log sigmoid(margin)). No gradient reaches the reference.
  """
  ref_chosen = jax.lax.stop_gradient(ref_chosen)
  ref_rejected = jax.lax.stop_gradient(ref_rejected)
  margin = beta * ((policy_chosen - ref_chosen)
                   - (policy_rejected - ref_rejected))
  return -jnp.mean(jax.nn.log_sigmoid(margin)), margin


def preference_accuracy(
    params: Params, chosen: Batch, rejected: Batch, cfg: ModelConfig
) -> float:
  """Returns the share of pairs where the chosen reply is more probable."""
  better = (sequence_logprobs(params, chosen, cfg)
            > sequence_logprobs(params, rejected, cfg))
  return float(jnp.mean(better.astype(jnp.float32)))


def train_dpo(
    params: Params, chosen: Batch, rejected: Batch, cfg: ModelConfig,
    steps: int = 100, lr: float = 3e-3, beta: float = 1.0, rank: int = 8,
    batch_size: int = 32, seed: int = 0,
) -> Lora:
  """Trains fresh LoRA adapters with DPO against the frozen params.

  The reference is params itself. Compute its log-probabilities once, before
  training, and pass them to train() as data next to the two batches.
  """
  data = (chosen, rejected,
          sequence_logprobs(params, chosen, cfg),
          sequence_logprobs(params, rejected, cfg))

  def loss_fn(lora, minibatch):
    win, lose, ref_win, ref_lose = minibatch
    policy = apply_lora(params, lora)
    return dpo_loss(
        sequence_logprobs(policy, win, cfg),
        sequence_logprobs(policy, lose, cfg), ref_win, ref_lose, beta)[0]

  lora = lora_init(jax.random.key(seed), params, rank)
  return train(lora, loss_fn, data, steps, lr, batch_size, seed)[0]


# ---------------------------------------------------------------------------
# Part 4: GRPO with a reward you can check.
# ---------------------------------------------------------------------------
def grpo_advantages(rewards: jax.Array, eps: float = 1e-6) -> jax.Array:
  """Standardizes rewards (prompts, group) within each group (Lab 19).

  Uses the population standard deviation. A group with equal rewards returns
  exact zeros. No gradient flows through the result.
  """
  rewards = rewards.astype(jnp.float32)
  centred = rewards - jnp.mean(rewards, axis=-1, keepdims=True)
  std = jnp.std(rewards, axis=-1, keepdims=True)
  tied = jnp.max(rewards, -1, keepdims=True) == jnp.min(
      rewards, -1, keepdims=True)
  return jax.lax.stop_gradient(jnp.where(tied, 0.0, centred / (std + eps)))


def grpo_loss(
    logp: jax.Array, logp_old: jax.Array, logp_ref: jax.Array,
    rewards: jax.Array, mask: jax.Array, clip_eps: float = 0.2,
    beta: float = 0.04,
) -> jax.Array:
  """Returns the clipped GRPO loss with a KL penalty (Lab 19).

  logp, logp_old, logp_ref and mask are (prompts, group, T); rewards is
  (prompts, group). For each token, with ratio = exp(logp - logp_old) and A
  the group advantage of its completion:

    -min(ratio * A, clip(ratio, 1 - clip_eps, 1 + clip_eps) * A)
    + beta * (exp(u) - u - 1),  u = logp_ref - logp

  Average over the masked tokens of each completion, then over completions.
  No gradient flows into logp_old or logp_ref.
  """
  adv = grpo_advantages(rewards)[..., None]
  ratio = jnp.exp(logp - jax.lax.stop_gradient(logp_old))
  surrogate = jnp.minimum(
      ratio * adv, jnp.clip(ratio, 1 - clip_eps, 1 + clip_eps) * adv)
  u = jax.lax.stop_gradient(logp_ref) - logp
  per_token = -surrogate + beta * (jnp.expm1(u) - u)
  length = jnp.maximum(jnp.sum(mask, axis=-1), 1.0)
  return jnp.mean(jnp.sum(per_token * mask, axis=-1) / length)


def train_grpo(
    params: Params, words: Sequence[str], cfg: ModelConfig, steps: int = 150,
    lr: float = 3e-3, prompts_per_step: int = 16, group_size: int = 8,
    beta: float = 0.04, rank: int = 8, seed: int = 0,
) -> tuple[Lora, list[float]]:
  """Trains fresh LoRA adapters with GRPO, using check_answer as the reward.

  The reference is the frozen params. Each step draws prompts_per_step words,
  samples group_size replies to each with the current policy at temperature 1,
  scores them, and takes one optimizer step on grpo_loss. Returns the adapters
  and the mean sampled reward of every step. The same seed gives the same run.
  """
  lora = lora_init(jax.random.key(seed), params, rank)
  tx = optax.chain(optax.clip_by_global_norm(1.0),
                   optax.adamw(lr, weight_decay=0.01))
  opt_state = tx.init(lora)
  shape = (prompts_per_step, group_size, cfg.max_seq_len - 1)

  def logps(p, batch):
    return -token_losses(p, batch.x, batch.y, cfg).reshape(shape)

  @jax.jit
  def update(lora, opt_state, batch, rewards):
    logp_old = logps(apply_lora(params, lora), batch)
    logp_ref = logps(params, batch)
    grads = jax.grad(lambda l: grpo_loss(
        logps(apply_lora(params, l), batch), logp_old, logp_ref, rewards,
        batch.mask.reshape(shape), beta=beta))(lora)
    updates, opt_state = tx.update(grads, opt_state, lora)
    return optax.apply_updates(lora, updates), opt_state

  rng = np.random.default_rng(seed)
  key = jax.random.key(seed)
  history = []
  for step in range(steps):
    chosen = [words[i] for i in rng.integers(len(words), size=prompts_per_step)]
    group = [w for w in chosen for _ in range(group_size)]
    batch, tokens = sample_completions(
        apply_lora(params, lora), group, cfg, jax.random.fold_in(key, step))
    rewards = np.asarray(
        [check_answer(t, w) for t, w in zip(tokens, group)], np.float32)
    history.append(float(rewards.mean()))
    lora, opt_state = update(
        lora, opt_state, batch,
        jnp.asarray(rewards.reshape(prompts_per_step, group_size)))
  return lora, history


# ---------------------------------------------------------------------------
# Part 5: what each stage gained and what it forgot.
# ---------------------------------------------------------------------------
def stage_report(
    stages: Mapping[str, Params], corpus: Corpus, words: Sequence[str],
    cfg: ModelConfig, seq_len: int = 32,
) -> dict[str, dict[str, float]]:
  """Scores every stage on held-out words and held-out pretraining text.

  stages maps a name to merged params, and its first entry is the model before
  post-training. Each row has 'accuracy' (task_accuracy), 'bpb' (evaluate, in
  bits per byte) and 'forgotten_bpb' (bpb minus the first row's bpb).
  """
  report = {}
  for name, params in stages.items():
    bpb = evaluate(params, corpus, cfg, seq_len)
    first = next(iter(report.values()))['bpb'] if report else bpb
    report[name] = {'accuracy': task_accuracy(params, words, cfg), 'bpb': bpb,
                    'forgotten_bpb': bpb - first}
  return report
