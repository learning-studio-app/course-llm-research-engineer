"""Project 1: starter for the simple LLM.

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
def train_bpe(text: str, vocab_size: int) -> Merges:
  """Learns ordered byte-pair merges (Lab 01)."""
  raise NotImplementedError('train_bpe')


def encode(text: str, merges: Merges) -> list[int]:
  """Replays the merges in order on the UTF-8 bytes of text (Lab 01)."""
  raise NotImplementedError('encode')


def decode(ids: Sequence[int], merges: Merges) -> str:
  """Expands ids to bytes, replacing invalid UTF-8 (samples may contain it)."""
  raise NotImplementedError('decode')


def init_params(key: jax.Array, cfg: ModelConfig) -> Params:
  """Initializes the GPT-2-style parameters with stacked blocks (Lab 02)."""
  raise NotImplementedError('init_params')


def forward(params: Params, ids: jax.Array, cfg: ModelConfig) -> jax.Array:
  """Maps token ids (B, T) to logits (B, T, V) (Lab 02)."""
  raise NotImplementedError('forward')


def token_losses(
    params: Params, x: jax.Array, y: jax.Array, cfg: ModelConfig
) -> jax.Array:
  """Returns the cross-entropy of every target in nats, shape (B, T) (Lab 03)."""
  raise NotImplementedError('token_losses')


# ---------------------------------------------------------------------------
# Part 2: data without leakage, and baselines worth beating.
# ---------------------------------------------------------------------------
def prepare_corpus(
    text: str, vocab_size: int = 300, val_fraction: float = 0.2
) -> Corpus:
  """Splits by paragraph, then learns the tokenizer from the training part."""
  raise NotImplementedError('prepare_corpus')


def to_bits_per_byte(total_nats: float, corpus: Corpus) -> float:
  """Converts the summed loss of val_ids[1:] to bits per validation byte."""
  return total_nats / math.log(2.0) / corpus.val_bytes


def ngram_baselines(corpus: Corpus, alpha: float = 0.1) -> dict[str, float]:
  """Returns validation bits per byte for 'uniform', 'unigram' and 'bigram'."""
  raise NotImplementedError('ngram_baselines')


# ---------------------------------------------------------------------------
# Part 3: train, evaluate, stop and resume.
# ---------------------------------------------------------------------------
def init_state(cfg: ModelConfig, run: RunConfig) -> TrainState:
  """Builds the step-0 state; run.seed decides everything random."""
  k_params, k_data = jax.random.split(jax.random.key(run.seed))
  params = init_params(k_params, cfg)
  return TrainState(params, make_optimizer(run).init(params),
                    jnp.zeros((), jnp.int32), k_data)


def evaluate(
    params: Params, corpus: Corpus, cfg: ModelConfig, seq_len: int,
    batch_size: int = 16,
) -> float:
  """Returns bits per byte over every target in val_ids[1:], exactly once."""
  raise NotImplementedError('evaluate')


def fit(
    corpus: Corpus, cfg: ModelConfig, run: RunConfig,
    state: TrainState | None = None, until: int | None = None,
) -> tuple[TrainState, list[dict[str, float]]]:
  """Trains from state (or from scratch) up to step until (default run.steps)."""
  raise NotImplementedError('fit')


def save_run(
    path: str | pathlib.Path, state: TrainState, cfg: ModelConfig,
    run: RunConfig,
) -> None:
  """Writes the whole state and both configurations to one .npz file."""
  raise NotImplementedError('save_run')


def load_run(
    path: str | pathlib.Path,
) -> tuple[TrainState, ModelConfig, RunConfig]:
  """Restores what save_run wrote, without needing any other information."""
  raise NotImplementedError('load_run')


# ---------------------------------------------------------------------------
# Part 4: predict the cost before you run.
# ---------------------------------------------------------------------------
def predict_cost(cfg: ModelConfig, run: RunConfig) -> dict[str, int]:
  """Returns 'params', 'state_bytes' and 'step_flops' from closed formulas."""
  raise NotImplementedError('predict_cost')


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
  raise NotImplementedError('compare_variants')


def generate(
    params: Params, corpus: Corpus, cfg: ModelConfig, prompt: str,
    max_new_tokens: int, temperature: float = 0.8, seed: int = 0,
) -> str:
  """Continues prompt, sliding the context when max_seq_len is full."""
  raise NotImplementedError('generate')
