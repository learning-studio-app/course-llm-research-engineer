"""Lecture 17: starter exercises for SFT, chat templates and LoRA."""

from collections.abc import Callable, Collection, Mapping, Sequence
import functools
from typing import Any, NamedTuple, TypeVar

import jax
import optax

_Tree = TypeVar('_Tree')


# 17.1: Chat template formatter and masked SFT loss.
def encode_chat_turns(
    turns: Sequence[Mapping[str, str]],
    encode_fn: Callable[[str], Sequence[int]],
    special_ids: Mapping[str, int],
) -> tuple[list[int], list[int]]:
  """Serializes chat turns with atomic role tokens and an assistant mask.

  Format each turn as `<|im_start|>{role}\\n{content}<|im_end|>\\n`, inserting
  `special_ids['im_start']` and `special_ids['im_end']` directly as integers.
  Set `token_mask[i] == 1` only on assistant `content` tokens and the closing
  `<|im_end|>` token (not role headers or trailing newlines). Validate that
  each role is in `{'system', 'user', 'assistant'}` and that `im_start` and
  `im_end` are present and distinct (otherwise raise ValueError).
  """
  raise NotImplementedError('encode_chat_turns')


def format_generation_prompt(
    turns: Sequence[Mapping[str, str]],
    encode_fn: Callable[[str], Sequence[int]],
    special_ids: Mapping[str, int],
) -> list[int]:
  """Encodes turns and appends the opening `<|im_start|>assistant\\n` prefix."""
  raise NotImplementedError('format_generation_prompt')


def pad_sft_batch(
    examples: Sequence[tuple[Sequence[int], Sequence[int]]],
    max_len: int,
    pad_id: int,
) -> tuple[jax.Array, jax.Array]:
  """Right-pads and truncates `(ids, mask)` examples to static `(B, max_len)`.

  Returns `(ids, mask)` as int32 JAX arrays with `0` on padded mask slots.
  Reject empty `examples`, `max_len <= 0`, or mismatched lengths with
  ValueError.
  """
  raise NotImplementedError('pad_sft_batch')


def masked_sft_loss(
    logits: jax.typing.ArrayLike,
    ids: jax.typing.ArrayLike,
    token_mask: jax.typing.ArrayLike,
) -> jax.Array:
  """Computes shifted assistant-only token-mean cross-entropy in float32.

  Aligns `logits[:, :-1, :]` with `ids[:, 1:]` and `token_mask[:, 1:]`.
  Divides by `max(sum(shift_mask), 1.0)` so an all-masked batch returns `0.0`.
  """
  raise NotImplementedError('masked_sft_loss')


def packed_causal_and_loss_mask(
    segment_ids: jax.typing.ArrayLike,
    token_mask: jax.typing.ArrayLike,
) -> tuple[jax.Array, jax.Array]:
  """Returns block-diagonal causal mask `[T, T]` and loss mask `[T - 1]`.

  The boolean causal mask allows position `i` to attend to `j` iff `j <= i` and
  `segment_ids[i] == segment_ids[j]`. The float32 loss mask equals
  `token_mask[1:]` gated by `segment_ids[:-1] == segment_ids[1:]`.
  """
  raise NotImplementedError('packed_causal_and_loss_mask')


# 17.2: LoRA pytree adapters, scaling and weight merging.
class LoraBudget(NamedTuple):
  """Model and optimizer state sizes in bytes, excluding activations.

  Attributes:
    lora_bytes: Frozen BF16 base (`2 * N_base`) plus FP32/AdamW LoRA state
      (`16 * N_trainable`).
    full_sft_bytes: Full FP32/AdamW fine-tuning state (`16 * N_base`).
  """

  lora_bytes: int
  full_sft_bytes: int


def init_lora_tree(
    key: jax.Array,
    base_params: Any,
    target_keys: Collection[str],
    rank: int,
) -> Any:
  """Builds a matching LoRA adapter pytree for targeted 2D or stacked 3D leaves.

  Walk `base_params` with `jax.tree_util.tree_flatten_with_path`. For each 2D
  `(d_in, d_out)` or 3D `(L, d_in, d_out)` leaf whose final key name is in
  `target_keys`, create `{'a': A, 'b': B}` in float32 with `A ~ N(0, 1 / d_in)`
  (distinct PRNG key per leaf and per layer) and `B = 0`. Leave all other leaves
  as `None`. Reject `rank <= 0` with ValueError.
  """
  raise NotImplementedError('init_lora_tree')


def lora_linear(
    x: jax.Array,
    w_base: jax.Array,
    adapter: Mapping[str, jax.Array] | None,
    alpha: float,
) -> jax.Array:
  """Computes `x @ w_base + (alpha / rank) * ((x @ a) @ b)`.

  Returns `x @ w_base` unchanged when `adapter is None`. Casts `a` and `b` to
  `x.dtype` for the matmul without mutating the stored FP32 adapter arrays.
  """
  raise NotImplementedError('lora_linear')


def count_lora_params(
    base_params: Any, lora_params: Any
) -> tuple[int, int, float]:
  """Returns `(trainable, total_base, fraction)` using Python ints/float."""
  raise NotImplementedError('count_lora_params')


def lora_memory_budget(base_params: Any, lora_params: Any) -> LoraBudget:
  """Returns `LoraBudget(2 * N_base + 16 * N_trainable, 16 * N_base)`."""
  raise NotImplementedError('lora_memory_budget')


def merge_lora_tree(base_params: _Tree, lora_params: Any, alpha: float) -> _Tree:
  """Returns a new pytree with `(alpha / rank) * (A @ B)` added in float32.

  Casts each merged leaf back to its original dtype and leaves untargeted
  (`None`) leaves unchanged.
  """
  raise NotImplementedError('merge_lora_tree')


def unmerge_lora_tree(
    merged_params: _Tree, lora_params: Any, alpha: float
) -> _Tree:
  """Returns a new pytree with `(alpha / rank) * (A @ B)` subtracted in FP32."""
  raise NotImplementedError('unmerge_lora_tree')


# 17.3: Split-pytree SFT loop: full fine-tuning vs LoRA.
def make_sft_optimizer(
    peak_lr: float,
    total_steps: int,
    warmup_frac: float = 0.05,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
) -> optax.GradientTransformation:
  """Builds `clip_by_global_norm` followed by warmup-cosine AdamW.

  Warms linearly from `0.0` to `peak_lr` over `max(1, int(total_steps *
  warmup_frac))` steps, then decays by cosine to `0.1 * peak_lr` over
  `max(total_steps, warmup_steps + 1)` total steps. Reject invalid
  hyperparameters with ValueError.
  """
  raise NotImplementedError('make_sft_optimizer')


@functools.partial(jax.jit, static_argnames=('forward_fn', 'tx', 'alpha'))
def lora_train_step(
    lora_params: _Tree,
    opt_state: Any,
    base_params: Any,
    batch: Mapping[str, jax.Array],
    forward_fn: Callable[..., jax.Array],
    tx: optax.GradientTransformation,
    alpha: float,
) -> tuple[_Tree, Any, dict[str, jax.Array]]:
  """Runs one jitted LoRA SFT step differentiating only `lora_params`.

  Calls `forward_fn(base_params, lora_params, batch['ids'], alpha=alpha)` and
  returns `(new_lora_params, new_opt_state, {'loss': ..., 'grad_norm': ...})`.
  """
  raise NotImplementedError('lora_train_step')


@functools.partial(jax.jit, static_argnames=('forward_fn', 'tx'))
def full_train_step(
    base_params: _Tree,
    opt_state: Any,
    batch: Mapping[str, jax.Array],
    forward_fn: Callable[[Any, jax.Array], jax.Array],
    tx: optax.GradientTransformation,
) -> tuple[_Tree, Any, dict[str, jax.Array]]:
  """Runs one jitted full-parameter SFT step over `masked_sft_loss`.

  Calls `forward_fn(base_params, batch['ids'])` and returns
  `(new_base_params, new_opt_state, {'loss': ..., 'grad_norm': ...})`.
  """
  raise NotImplementedError('full_train_step')


def effective_delta_norm(
    base_before: Any,
    base_after_or_lora: Any,
    alpha: float | None = None,
) -> jax.Array:
  """Returns global Frobenius norm `sqrt(sum ||dW||_F^2)` in float32.

  When `alpha is None`, `base_after_or_lora` is a full updated parameter tree.
  Otherwise it is a matching LoRA adapter tree and `dW = (alpha / r) * A @ B`.
  """
  raise NotImplementedError('effective_delta_norm')


@functools.partial(
    jax.jit, static_argnames=('forward_fn', 'trainable_tx', 'label_fn')
)
def partitioned_optax_train_step(
    params: _Tree,
    opt_state: Any,
    batch: Mapping[str, jax.Array],
    forward_fn: Callable[[Any, jax.Array], jax.Array],
    trainable_tx: optax.GradientTransformation,
    label_fn: Callable[[Any], Any],
) -> tuple[_Tree, Any, dict[str, jax.Array]]:
  """Updates only `'train'` leaves via `optax.partition` and `set_to_zero`.

  `label_fn(params)` returns a matching pytree with `'train'` or `'freeze'` on
  each leaf. If `opt_state is None`, initialize it from the partitioned
  transform. Returns `(new_params, new_opt_state, metrics)` with `loss` and
  `grad_norm`.
  """
  raise NotImplementedError('partitioned_optax_train_step')


# 17.4: Deterministic held-out evaluation harness and paired bootstrap CI.
def normalize_answer(text: str) -> str:
  """Strips, lowercases, collapses whitespace runs, and drops trailing dots."""
  raise NotImplementedError('normalize_answer')


def detect_ngram_leakage(
    train_prompts: Sequence[str],
    eval_prompts: Sequence[str],
    n: int = 5,
) -> set[int]:
  """Returns indices of `eval_prompts` overlapping `train_prompts`.

  Uses whitespace-tokenized `normalize_answer` strings. For prompts with at
  least `n` tokens, checks shared `n`-grams; for shorter nonempty prompts,
  checks exact normalized token-tuple match. Reject `n <= 0` with ValueError.
  """
  raise NotImplementedError('detect_ngram_leakage')


def summarize_eval(
    predictions: Sequence[str],
    references: Sequence[str],
    stopped_at_eos: Sequence[bool],
) -> dict[str, Any]:
  """Returns `exact_match`, `eos_rate`, `truncation_rate`, and `per_example`.

  Reject unequal input lengths with ValueError.
  """
  raise NotImplementedError('summarize_eval')


def paired_bootstrap_ci(
    scores_a: Sequence[float] | jax.typing.ArrayLike,
    scores_b: Sequence[float] | jax.typing.ArrayLike,
    key: jax.Array,
    num_resamples: int = 2000,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
  """Returns `(mean_diff, ci_low, ci_high)` for `scores_b - scores_a`.

  `mean_diff` is the observed mean difference; `ci_low` and `ci_high` are the
  bootstrap quantiles at `alpha / 2` and `1 - alpha / 2` drawn with replacement
  using `key`. Reject mismatched/empty 1D arrays, `num_resamples <= 0`, or
  `alpha` outside `(0, 1)` with ValueError.
  """
  raise NotImplementedError('paired_bootstrap_ci')


def retention_perplexity(
    logits: jax.typing.ArrayLike,
    ids: jax.typing.ArrayLike,
    pad_mask: jax.typing.ArrayLike,
) -> jax.Array:
  """Returns `exp(masked_sft_loss(logits, ids, pad_mask))` in float32."""
  raise NotImplementedError('retention_perplexity')
