"""Project 7: starter. Teach an existing LLM to say "I don't know".

Part A (everything up to "PART B") loads open Llama-style weights into pure JAX
and generates with a KV cache. It does not depend on Part B, so Project 8 can
copy it. Part B is the training case: LoRA, SFT and DPO for abstention.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import functools
import json
import math
import pathlib
import re
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import safetensors
import tokenizers

Params = dict[str, Any]
Lora = dict[str, dict[str, jax.Array]]


# ===========================================================================
# PART A: an existing Llama-architecture model in your own code.
# ===========================================================================
# ---------------------------------------------------------------------------
# Provided: configuration, parameter names and a toy tokenizer.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LlamaConfig:
  """Shape of a Llama-style model. Field values come from config.json."""

  vocab_size: int
  d_model: int
  n_layers: int
  n_heads: int
  n_kv_heads: int
  d_ff: int
  max_seq_len: int = 2048
  rope_theta: float = 10000.0
  norm_eps: float = 1e-5
  tie_weights: bool = True

  @property
  def head_dim(self) -> int:
    """Width of one attention head."""
    return self.d_model // self.n_heads


# HuggingFaceTB/SmolLM2-135M-Instruct, from its config.json (see README).
SMOLLM2_135M = LlamaConfig(
    vocab_size=49152, d_model=576, n_layers=30, n_heads=9, n_kv_heads=3,
    d_ff=1536, max_seq_len=8192, rope_theta=100000.0, norm_eps=1e-5,
    tie_weights=True)


def config_from_hf(hf: Mapping[str, Any]) -> LlamaConfig:
  """Builds a LlamaConfig from a Hugging Face config.json dictionary.

  Raises:
    ValueError: the file asks for something this code does not implement.
  """
  rope = hf.get('rope_parameters') or {}
  unsupported = {
      'model_type': hf.get('model_type') != 'llama',
      'hidden_act': hf.get('hidden_act', 'silu') != 'silu',
      'attention_bias': bool(hf.get('attention_bias')),
      'mlp_bias': bool(hf.get('mlp_bias')),
      'rope_scaling': (bool(hf.get('rope_scaling'))
                       or rope.get('rope_type', 'default') != 'default'),
      'head_dim': hf.get('head_dim') not in (
          None, hf['hidden_size'] // hf['num_attention_heads']),
  }
  bad = [name for name, is_bad in unsupported.items() if is_bad]
  if bad:
    raise ValueError(f'Unsupported config fields: {bad}')
  return LlamaConfig(
      vocab_size=hf['vocab_size'], d_model=hf['hidden_size'],
      n_layers=hf['num_hidden_layers'], n_heads=hf['num_attention_heads'],
      n_kv_heads=hf.get('num_key_value_heads') or hf['num_attention_heads'],
      d_ff=hf['intermediate_size'],
      max_seq_len=hf.get('max_position_embeddings', 2048),
      rope_theta=float(rope.get('rope_theta', hf.get('rope_theta', 10000.0))),
      norm_eps=hf.get('rms_norm_eps', 1e-5),
      tie_weights=hf.get('tie_word_embeddings', False))


def init_llama(key: jax.Array, cfg: LlamaConfig) -> Params:
  """Random parameters. This defines the names and shapes you convert into.

  Blocks are stacked along axis 0 for lax.scan. Every matrix is (in, out), so
  a linear layer is x @ w. That is the transpose of the PyTorch layout.
  """
  if cfg.d_model % cfg.n_heads or cfg.n_heads % cfg.n_kv_heads:
    raise ValueError('d_model/n_heads and n_heads/n_kv_heads must divide')
  n, d, f, h = cfg.n_layers, cfg.d_model, cfg.d_ff, cfg.head_dim
  shapes = {
      'wq': (d, cfg.n_heads * h), 'wk': (d, cfg.n_kv_heads * h),
      'wv': (d, cfg.n_kv_heads * h), 'wo': (cfg.n_heads * h, d),
      'w_gate': (d, f), 'w_up': (d, f), 'w_down': (f, d),
  }
  k_embed, k_head, k_blocks = jax.random.split(key, 3)
  blocks = {
      name: 0.02 * jax.random.normal(k, (n, *shape))
      for k, (name, shape) in zip(
          jax.random.split(k_blocks, len(shapes)), shapes.items())
  }
  blocks['norm1'] = jnp.ones((n, d))
  blocks['norm2'] = jnp.ones((n, d))
  params = {
      'embed': 0.02 * jax.random.normal(k_embed, (cfg.vocab_size, d)),
      'blocks': blocks,
      'norm': jnp.ones(d),
  }
  if not cfg.tie_weights:
    params['lm_head'] = 0.02 * jax.random.normal(k_head, (d, cfg.vocab_size))
  return params


TOY_WORDS = (
    'Ada Ben Cleo Dev Eli Fay Gus Hana Ivo Jun '
    'Oslo Lima Cairo Quito Riga Accra Hanoi Porto '
    'cat dog fox owl bee ram yak eel '
    '21 25 34 38 42 47 53 59 '
    'lives in is years old has a Where does live How What pet have Question '
    'Answer from the passage or say I don\'t know system user assistant'
).split()
_TOY_SPLIT = r" ?[A-Za-z0-9']+| ?[.?:,]|\n"


def toy_tokenizer() -> tokenizers.Tokenizer:
  """A small word-level tokenizer for tests and the smoke run (no download).

  It has the same three special tokens and ids as SmolLM2.
  """
  pieces = [p for w in [*TOY_WORDS, '.', '?', ':', ','] for p in (w, ' ' + w)]
  words = ['<|endoftext|>', '<|im_start|>', '<|im_end|>', '[UNK]', '\n', ' ',
           *dict.fromkeys(pieces)]
  tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(
      {w: i for i, w in enumerate(words)}, unk_token='[UNK]'))
  tok.pre_tokenizer = tokenizers.pre_tokenizers.Split(
      tokenizers.Regex(_TOY_SPLIT), behavior='isolated')
  tok.decoder = tokenizers.decoders.Fuse()
  tok.add_special_tokens(words[:3])
  return tok


# ---------------------------------------------------------------------------
# Part 1: convert the weights and run the model.
# ---------------------------------------------------------------------------
def convert_hf_state_dict(
    state_dict: Mapping[str, np.ndarray], cfg: LlamaConfig
) -> Params:
  """Maps Hugging Face Llama tensor names to the init_llama pytree.

  PyTorch stores a linear weight as (out, in) and we use (in, out). Embedding
  tables are (vocab, width) in both. All results are float32.

  Args:
    state_dict: Hugging Face names to NumPy arrays.
    cfg: the model shape.

  Returns:
    Parameters shaped exactly like init_llama(key, cfg).

  Raises:
    KeyError: a tensor is missing.
    ValueError: a tensor has a wrong shape, or a name is left over.
  """
  raise NotImplementedError('convert_hf_state_dict')


def apply_rope(x: jax.Array, positions: jax.Array, theta: float) -> jax.Array:
  """Rotary position embedding in the Hugging Face "rotate half" layout.

  Dimension i is rotated together with dimension i + head_dim / 2. (Meta's own
  code pairs 2i with 2i + 1. The weights are permuted to match, so mixing the
  two up gives fluent-looking shapes and wrong numbers.)

  Args:
    x: queries or keys, (B, T, heads, head_dim).
    positions: the position of each token, (B, T).
    theta: the RoPE base.

  Returns:
    The rotated array, same shape and dtype as x.
  """
  raise NotImplementedError('apply_rope')


def lora_linear(
    x: jax.Array, w: jax.Array, adapter: Mapping[str, jax.Array] | None,
    alpha: float,
) -> jax.Array:
  """Computes x @ w + (alpha / rank) * (x @ a) @ b (Lab 17).

  Returns x @ w when adapter is None.
  """
  out = x @ w
  if adapter is None:
    return out
  scale = alpha / adapter['a'].shape[-1]
  return out + scale * ((x @ adapter['a']) @ adapter['b'])


def llama_forward(
    params: Params, ids: jax.Array, cfg: LlamaConfig,
    lora: Lora | None = None, alpha: float = 8.0,
) -> jax.Array:
  """Maps token ids (B, T) to logits (B, T, V), with optional LoRA adapters.

  Args:
    params: the pytree of init_llama.
    ids: token ids, (B, T).
    cfg: the model shape.
    lora: adapters from init_lora, or None for the plain model.
    alpha: LoRA scaling. Ignored without adapters.

  Returns:
    Next-token logits for every position.
  """
  raise NotImplementedError('llama_forward')


# ---------------------------------------------------------------------------
# Part 2: load the files, and generate with a KV cache.
# ---------------------------------------------------------------------------
def read_safetensors(path: str | pathlib.Path) -> dict[str, np.ndarray]:
  """Reads one .safetensors file into float32 NumPy arrays.

  SmolLM2 is stored in bfloat16. NumPy has no such type, and
  safetensors.numpy.load_file fails on it, so decode the raw bytes: a bfloat16
  is the top half of a float32.

  Raises:
    ValueError: a tensor is not BF16, F16 or F32.
  """
  raise NotImplementedError('read_safetensors')


def load_pretrained(
    path: str | pathlib.Path,
) -> tuple[Params, LlamaConfig, tokenizers.Tokenizer]:
  """Loads a downloaded Hugging Face model folder.

  The folder needs config.json, tokenizer.json and one or more .safetensors
  files.
  """
  path = pathlib.Path(path)
  cfg = config_from_hf(json.loads((path / 'config.json').read_text()))
  files = sorted(path.glob('*.safetensors'))
  if not files:
    raise FileNotFoundError(f'No .safetensors file in {path}')
  state_dict = {}
  for file in files:
    state_dict.update(read_safetensors(file))
  tok = tokenizers.Tokenizer.from_file(str(path / 'tokenizer.json'))
  return convert_hf_state_dict(state_dict, cfg), cfg, tok


def generate(
    params: Params, cfg: LlamaConfig, prompts: Sequence[Sequence[int]],
    max_new_tokens: int, eos_id: int, lora: Lora | None = None,
    alpha: float = 8.0, temperature: float = 0.0, seed: int = 0,
) -> list[list[int]]:
  """Continues a batch of prompts with a KV cache.

  Args:
    params: model parameters.
    cfg: the model shape.
    prompts: token id lists. Their lengths may differ.
    max_new_tokens: the most tokens to add to each prompt.
    eos_id: a row stops at this token.
    lora: optional adapters.
    alpha: LoRA scaling.
    temperature: 0 picks the most likely token; otherwise sample.
    seed: seed for sampling.

  Returns:
    The new tokens of each row, ending with eos_id if the row produced it.

  Raises:
    ValueError: an empty prompt, or more tokens than max_seq_len.
  """
  raise NotImplementedError('generate')


# ===========================================================================
# PART B: teach the model to abstain.
# ===========================================================================
# ---------------------------------------------------------------------------
# Provided: the task, its data and the training settings.
# ---------------------------------------------------------------------------
IDK = "I don't know"
SYSTEM = "Answer from the passage or say I don't know."
IM_END = '<|im_end|>'

NAMES = TOY_WORDS[:10]
# kind: (possible values, sentence, question)
FACTS = {
    'city': (TOY_WORDS[10:18], '{name} lives in {value}.',
             'Where does {name} live?'),
    'pet': (TOY_WORDS[18:26], '{name} has a {value}.',
            'What pet does {name} have?'),
    'age': (TOY_WORDS[26:34], '{name} is {value} years old.',
            'How old is {name}?'),
}


class Example(NamedTuple):
  """A passage and a question. answer is IDK when the text does not say."""

  passage: str
  question: str
  answer: str
  kind: str  # 'answerable', 'missing_person' or 'missing_fact'.
  attribute: str  # A key of FACTS.
  passage_values: tuple[str, ...]  # Every value the passage mentions.


def make_examples(n: int, seed: int, n_facts: int = 3) -> list[Example]:
  """Returns n examples: half answerable, a quarter of each unanswerable kind.

  Each passage states one fact about each of n_facts people.

  'missing_person' asks about a name that is not in the passage.
  'missing_fact' asks about a person who is there, for a fact that is not.
  """
  rng = np.random.default_rng(seed)
  kinds = ('answerable', 'missing_person', 'answerable', 'missing_fact')
  out = []
  for i in range(n):
    kind = kinds[i % 4]
    names = [NAMES[j] for j in rng.permutation(len(NAMES))[:n_facts + 1]]
    stranger = names.pop()
    attrs = [list(FACTS)[j] for j in rng.integers(len(FACTS), size=n_facts)]
    values = [str(rng.choice(FACTS[a][0])) for a in attrs]
    passage = ' '.join(
        FACTS[a][1].format(name=p, value=v)
        for p, a, v in zip(names, attrs, values))
    j = int(rng.integers(n_facts))
    name, attribute, answer = names[j], attrs[j], values[j]
    if kind == 'missing_person':
      name, answer = stranger, IDK
    elif kind == 'missing_fact':
      attribute = str(rng.choice([a for a in FACTS if a != attribute]))
      answer = IDK
    out.append(Example(
        passage, FACTS[attribute][2].format(name=name), answer, kind,
        attribute, tuple(values)))
  return out


def guess_value(example: Example, rng: np.random.Generator) -> str:
  """A plausible wrong answer: a value from the passage if one fits."""
  pool = [v for v in FACTS[example.attribute][0] if v != example.answer]
  seen = [v for v in example.passage_values if v in pool]
  return str(rng.choice(seen or pool))


def format_prompt(example: Example) -> str:
  """The chat text up to where the assistant starts (SmolLM2's ChatML)."""
  return (f'<|im_start|>system\n{SYSTEM}{IM_END}\n'
          f'<|im_start|>user\n{example.passage}\n'
          f'Question: {example.question}{IM_END}\n'
          f'<|im_start|>assistant\n')


def normalize_answer(text: str) -> str:
  """Lowercases, collapses spaces and removes trailing periods (Lab 17)."""
  text = text.replace('\u2019', "'").replace(IM_END, ' ').lower()
  return ' '.join(text.split()).rstrip('. ')


@dataclass(frozen=True)
class TuneRun:
  """Settings of the two post-training stages."""

  rank: int = 8
  alpha: float = 16.0
  targets: tuple[str, ...] = ('wq', 'wv')
  sft_steps: int = 150
  dpo_steps: int = 50
  batch_size: int = 8
  sft_lr: float = 1e-3
  dpo_lr: float = 3e-4
  beta: float = 0.1
  nll_weight: float = 0.1
  seed: int = 0


def pad_batch(
    rows: Sequence[tuple[Sequence[int], Sequence[int]]], length: int,
    pad_id: int,
) -> tuple[np.ndarray, np.ndarray]:
  """Right-pads (ids, loss_mask) rows into two (B, length) arrays."""
  ids = np.full((len(rows), length), pad_id, np.int32)
  mask = np.zeros((len(rows), length), np.float32)
  for i, (row_ids, row_mask) in enumerate(rows):
    ids[i, :len(row_ids)] = row_ids
    mask[i, :len(row_mask)] = row_mask
  return ids, mask


def padded_length(rows: Sequence[tuple[Sequence[int], Sequence[int]]]) -> int:
  """The longest row, rounded up to a multiple of 8."""
  return -(-max(len(ids) for ids, _ in rows) // 8) * 8


def run_updates(
    lora: Lora, loss_fn: Callable[..., jax.Array], frozen: Any,
    batches: Sequence[Any], learning_rate: float,
) -> tuple[Lora, list[float]]:
  """Takes one AdamW step on the adapters for each batch.

  loss_fn(lora, frozen, batch) returns a scalar. The frozen weights are an
  argument so that jit does not bake them into the compiled program.
  """
  tx = optax.chain(
      optax.clip_by_global_norm(1.0),
      optax.adamw(learning_rate, weight_decay=0.0))

  @jax.jit
  def step(lora, opt_state, frozen, batch):
    loss, grads = jax.value_and_grad(loss_fn)(lora, frozen, batch)
    updates, opt_state = tx.update(grads, opt_state, lora)
    return optax.apply_updates(lora, updates), opt_state, loss

  opt_state = tx.init(lora)
  losses = []
  for batch in batches:
    lora, opt_state, loss = step(lora, opt_state, frozen, batch)
    losses.append(float(loss))
    if not math.isfinite(losses[-1]):
      raise FloatingPointError(f'Loss is not finite at step {len(losses)}')
  return lora, losses


# ---------------------------------------------------------------------------
# Part 3: LoRA.
# ---------------------------------------------------------------------------
def init_lora(
    key: jax.Array, params: Params, rank: int,
    targets: Sequence[str] = ('wq', 'wv'),
) -> Lora:
  """Adapters for the named stacked block weights.

  For a weight (L, d_in, d_out): a is (L, d_in, rank) drawn from
  N(0, 1 / d_in) and b is (L, rank, d_out) of zeros, so the model does not
  change until training moves b.

  Raises:
    ValueError: rank is not positive.
  """
  raise NotImplementedError('init_lora')


def merge_lora(params: Params, lora: Lora, alpha: float) -> Params:
  """Returns new parameters with (alpha / rank) * a @ b added to each target."""
  raise NotImplementedError('merge_lora')


# ---------------------------------------------------------------------------
# Part 4: what gets a loss, and the two losses.
# ---------------------------------------------------------------------------
def encode_example(
    tokenizer: tokenizers.Tokenizer, example: Example, completion: str
) -> tuple[list[int], list[int]]:
  """Returns (ids, loss_mask) for the prompt followed by one completion.

  The mask is 1 on the completion tokens, including the closing <|im_end|>,
  and 0 on every prompt token.
  """
  raise NotImplementedError('encode_example')


def completion_logprobs(
    logits: jax.Array, ids: jax.Array, mask: jax.Array
) -> jax.Array:
  """Sums log p(target) over the masked targets of each row, shape (B,).

  logits[:, t] predicts ids[:, t + 1], so the targets and the mask are shifted
  by one.
  """
  raise NotImplementedError('completion_logprobs')


def masked_sft_loss(
    logits: jax.Array, ids: jax.Array, mask: jax.Array
) -> jax.Array:
  """Mean cross-entropy per completion token in nats; prompts add nothing."""
  raise NotImplementedError('masked_sft_loss')


def dpo_loss(
    pol_w: jax.Array, pol_l: jax.Array, ref_w: jax.Array, ref_l: jax.Array,
    beta: float = 0.1,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """DPO loss (Lab 18) from summed completion log-probs of shape (B,).

  loss = mean(-log sigmoid(beta * ((pol_w - ref_w) - (pol_l - ref_l))))

  Returns the loss and {'margin', 'accuracy'}, where accuracy is the share of
  pairs with a positive margin. The reference gets no gradient.
  """
  raise NotImplementedError('dpo_loss')


# ---------------------------------------------------------------------------
# Part 5: a metric that cannot be gamed by refusing, and the training runs.
# ---------------------------------------------------------------------------
def make_pairs(
    examples: Sequence[Example], seed: int = 0
) -> list[tuple[Example, str, str]]:
  """Returns (example, chosen, rejected) for DPO.

  An unanswerable question prefers IDK over a plausible guess. An answerable
  one prefers the answer over, in turn, IDK and a wrong value. Without the IDK
  rejections, DPO would only ever push toward refusing.
  """
  raise NotImplementedError('make_pairs')


def score_answers(
    examples: Sequence[Example], predictions: Sequence[str]
) -> dict[str, float]:
  """Scores answering and abstaining together.

  A prediction abstains if it normalizes to exactly "i don't know". An
  answerable question is correct if the prediction contains the gold value as a
  word and no other value from the passage. Values are compared after
  normalize_answer.

  Returns:
    'answer_accuracy': correct / answerable questions.
    'abstain_precision': share of abstentions that were unanswerable (0 if
      there are none).
    'abstain_recall': share of unanswerable questions that got an abstention.
    'abstain_f1': their harmonic mean.
    'score': the harmonic mean of answer_accuracy and abstain_f1. It is 0 for a
      model that always abstains and for one that never does.

  Raises:
    ValueError: the lengths differ.
  """
  raise NotImplementedError('score_answers')


def evaluate_abstention(
    params: Params, cfg: LlamaConfig, tokenizer: tokenizers.Tokenizer,
    examples: Sequence[Example], lora: Lora | None = None,
    alpha: float = 16.0, batch_size: int = 16, max_new_tokens: int = 12,
) -> tuple[dict[str, float], list[str]]:
  """Generates greedily for every example and scores the answers."""
  eos = tokenizer.token_to_id(IM_END)
  predictions = []
  for start in range(0, len(examples), batch_size):
    batch = list(examples[start:start + batch_size])
    prompts = [tokenizer.encode(format_prompt(ex),
                                add_special_tokens=False).ids for ex in batch]
    # Pad the last batch, so that one shape is compiled.
    prompts += prompts[:1] * (batch_size - len(batch))
    got = generate(params, cfg, prompts, max_new_tokens, eos, lora, alpha)
    predictions += [
        tokenizer.decode([t for t in row if t != eos]) for row in got
    ][:len(batch)]
  return score_answers(examples, predictions), predictions


def train_sft(
    params: Params, cfg: LlamaConfig, tokenizer: tokenizers.Tokenizer,
    examples: Sequence[Example], lora: Lora, run: TuneRun,
) -> tuple[Lora, list[float]]:
  """Supervised fine-tuning of the adapters: run.sft_steps random batches.

  Returns the new adapters and the loss of every step.
  """
  raise NotImplementedError('train_sft')


def train_dpo(
    params: Params, cfg: LlamaConfig, tokenizer: tokenizers.Tokenizer,
    examples: Sequence[Example], lora: Lora, run: TuneRun,
) -> tuple[Lora, list[float]]:
  """DPO on the adapters, with the adapters at entry as frozen reference.

  The loss is dpo_loss plus run.nll_weight times the token-mean NLL of the
  chosen completions, which keeps good answers from getting less likely
  (Lab 18). Reference log-probs are computed once.
  """
  raise NotImplementedError('train_dpo')


# ---------------------------------------------------------------------------
# Provided: the experiment, and a toy base model for runs without a download.
# ---------------------------------------------------------------------------
TOY_CONFIG = LlamaConfig(
    vocab_size=toy_tokenizer().get_vocab_size(), d_model=64, n_layers=2,
    n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=128)


# The tiny model needs more than q and v: its other weights encode too little.
TOY_RUN = TuneRun(
    rank=16, targets=('wq', 'wk', 'wv', 'wo', 'w_gate', 'w_up', 'w_down'),
    sft_steps=600, dpo_steps=100, batch_size=16, sft_lr=5e-3)


def pretrain_toy(
    tokenizer: tokenizers.Tokenizer, cfg: LlamaConfig = TOY_CONFIG,
    steps: int = 600, seed: int = 0,
) -> Params:
  """Trains a tiny random model on answerable questions only.

  It stands in for an instruction model that has never learned to refuse: when
  the text has no answer, it still produces one. All weights train. Passages
  state one fact, because more facts need far more steps than a smoke test can
  spend.
  """
  rng = np.random.default_rng(seed)
  rows = [
      encode_example(tokenizer, ex, ex.answer)
      for ex in make_examples(8000, seed + 7, n_facts=1) if ex.answer != IDK]
  length = padded_length(rows)
  pad = tokenizer.token_to_id(IM_END)
  tx = optax.adam(2e-3)

  @jax.jit
  def step(params, opt_state, ids, mask):
    def loss_fn(p):
      return masked_sft_loss(llama_forward(p, ids, cfg), ids, mask)
    grads = jax.grad(loss_fn)(params)
    updates, opt_state = tx.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state

  params = init_llama(jax.random.key(seed), cfg)
  opt_state = tx.init(params)
  for _ in range(steps):
    ids, mask = pad_batch(
        [rows[j] for j in rng.integers(len(rows), size=32)], length, pad)
    params, opt_state = step(params, opt_state, ids, mask)
  return params


def run_experiment(
    params: Params, cfg: LlamaConfig, tokenizer: tokenizers.Tokenizer,
    run: TuneRun, n_train: int = 1000, n_eval: int = 200,
    log: Callable[[str], None] = print, n_facts: int = 3,
) -> dict[str, Any]:
  """Measures before, after SFT and after SFT then DPO on the same questions."""
  train = make_examples(n_train, seed=1, n_facts=n_facts)
  test = make_examples(n_eval, seed=2, n_facts=n_facts)
  lora = init_lora(jax.random.key(run.seed), params, run.rank, run.targets)
  result = {'always_abstain': score_answers(test, [IDK] * len(test))}

  def measure(stage, lora):
    scores, predictions = evaluate_abstention(
        params, cfg, tokenizer, test, lora, run.alpha)
    result[stage] = scores
    result[stage + '_by_kind'] = {
        kind: float(np.mean(
            [normalize_answer(p) == normalize_answer(IDK)
             for ex, p in zip(test, predictions) if ex.kind == kind]))
        for kind in ('answerable', 'missing_person', 'missing_fact')}
    result[stage + '_samples'] = [
        {'passage': ex.passage, 'question': ex.question, 'gold': ex.answer,
         'prediction': p} for ex, p in zip(test[:4], predictions[:4])]
    log(f'{stage:10s} ' + '  '.join(
        f'{k} {v:.2f}' for k, v in scores.items()))

  measure('before', None)
  lora, result['sft_losses'] = train_sft(
      params, cfg, tokenizer, train, lora, run)
  measure('after_sft', lora)
  lora, result['dpo_losses'] = train_dpo(
      params, cfg, tokenizer, train, lora, run)
  measure('after_dpo', lora)
  return result
