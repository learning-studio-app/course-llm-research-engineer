"""Lecture 17: reference solutions for SFT, chat templates and LoRA."""

from collections.abc import Callable, Collection, Mapping, Sequence
import functools
import math
from typing import Any, NamedTuple, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
import optax

_Tree = TypeVar('_Tree')
_VALID_ROLES = frozenset({'system', 'user', 'assistant'})


def _count_params(tree: Any) -> int:
  return sum(math.prod(np.shape(x)) for x in jax.tree_util.tree_leaves(tree))


def _leaf_key_name(path: Sequence[Any]) -> str | None:
  if not path:
    return None
  last = path[-1]
  if isinstance(last, jax.tree_util.DictKey):
    return str(last.key)
  if isinstance(last, jax.tree_util.GetAttrKey):
    return str(last.name)
  return None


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
  if 'im_start' not in special_ids or 'im_end' not in special_ids:
    raise ValueError('special_ids must contain im_start and im_end')
  im_start = int(special_ids['im_start'])
  im_end = int(special_ids['im_end'])
  if im_start == im_end:
    raise ValueError('im_start and im_end must be distinct token IDs')

  ids: list[int] = []
  mask: list[int] = []
  for turn in turns:
    role = turn['role']
    if role not in _VALID_ROLES:
      raise ValueError(f'Unsupported role: {role!r}')
    is_assistant = 1 if role == 'assistant' else 0
    header = [int(tok) for tok in encode_fn(f'{role}\n')]
    content = [int(tok) for tok in encode_fn(turn['content'])]
    newline = [int(tok) for tok in encode_fn('\n')]

    ids.append(im_start)
    mask.append(0)
    ids.extend(header)
    mask.extend([0] * len(header))
    ids.extend(content)
    mask.extend([is_assistant] * len(content))
    ids.append(im_end)
    mask.append(is_assistant)
    ids.extend(newline)
    mask.extend([0] * len(newline))
  return ids, mask


def format_generation_prompt(
    turns: Sequence[Mapping[str, str]],
    encode_fn: Callable[[str], Sequence[int]],
    special_ids: Mapping[str, int],
) -> list[int]:
  """Encodes turns and appends the opening `<|im_start|>assistant\\n` prefix."""
  ids, _ = encode_chat_turns(turns, encode_fn, special_ids)
  ids.append(int(special_ids['im_start']))
  ids.extend(int(tok) for tok in encode_fn('assistant\n'))
  return ids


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
  if not examples:
    raise ValueError('examples must be nonempty')
  if max_len <= 0:
    raise ValueError('max_len must be positive')
  batch_size = len(examples)
  ids = np.full((batch_size, max_len), int(pad_id), dtype=np.int32)
  mask = np.zeros((batch_size, max_len), dtype=np.int32)
  for row, (seq_ids, seq_mask) in enumerate(examples):
    if len(seq_ids) != len(seq_mask):
      raise ValueError(f'Mismatched ids/mask length at example {row}')
    take = min(len(seq_ids), max_len)
    if take > 0:
      ids[row, :take] = seq_ids[:take]
      mask[row, :take] = seq_mask[:take]
  return jnp.asarray(ids), jnp.asarray(mask)


def masked_sft_loss(
    logits: jax.typing.ArrayLike,
    ids: jax.typing.ArrayLike,
    token_mask: jax.typing.ArrayLike,
) -> jax.Array:
  """Computes shifted assistant-only token-mean cross-entropy in float32.

  Aligns `logits[:, :-1, :]` with `ids[:, 1:]` and `token_mask[:, 1:]`.
  Divides by `max(sum(shift_mask), 1.0)` so an all-masked batch returns `0.0`.
  """
  shift_logits = jnp.asarray(logits)[:, :-1, :].astype(jnp.float32)
  shift_targets = jnp.asarray(ids, dtype=jnp.int32)[:, 1:]
  shift_mask = jnp.asarray(token_mask)[:, 1:].astype(jnp.float32)
  max_logits = jax.lax.stop_gradient(
      jnp.max(shift_logits, axis=-1, keepdims=True)
  )
  shifted = shift_logits - max_logits
  lse_shifted = jax.nn.logsumexp(shifted, axis=-1)
  target_shifted = jnp.take_along_axis(
      shifted, shift_targets[..., None], axis=-1
  )[..., 0]
  per_tok = lse_shifted - target_shifted
  denom = jnp.maximum(jnp.sum(shift_mask), 1.0)
  return jnp.sum(per_tok * shift_mask) / denom


def packed_causal_and_loss_mask(
    segment_ids: jax.typing.ArrayLike,
    token_mask: jax.typing.ArrayLike,
) -> tuple[jax.Array, jax.Array]:
  """Returns block-diagonal causal mask `[T, T]` and loss mask `[T - 1]`.

  The boolean causal mask allows position `i` to attend to `j` iff `j <= i` and
  `segment_ids[i] == segment_ids[j]`. The float32 loss mask equals
  `token_mask[1:]` gated by `segment_ids[:-1] == segment_ids[1:]`.
  """
  seg = jnp.asarray(segment_ids)
  t = seg.shape[0]
  causal = jnp.tril(jnp.ones((t, t), dtype=bool))
  same_doc = seg[:, None] == seg[None, :]
  attn_mask = causal & same_doc
  same_next = (seg[:-1] == seg[1:]).astype(jnp.float32)
  loss_mask = jnp.asarray(token_mask)[1:].astype(jnp.float32) * same_next
  return attn_mask, loss_mask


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
  if rank <= 0:
    raise ValueError('rank must be positive')
  targets = set(target_keys)
  path_leaves, treedef = jax.tree_util.tree_flatten_with_path(
      base_params, is_leaf=lambda x: x is None
  )
  out_leaves: list[Any] = []
  for idx, (path, leaf) in enumerate(path_leaves):
    name = _leaf_key_name(path)
    shape = np.shape(leaf) if leaf is not None else ()
    if leaf is None or name not in targets or len(shape) not in (2, 3):
      out_leaves.append(None)
      continue
    leaf_key = jax.random.fold_in(key, idx)
    if len(shape) == 2:
      d_in, d_out = shape
      scale = jnp.sqrt(jnp.asarray(d_in, dtype=jnp.float32))
      a = jax.random.normal(leaf_key, (d_in, rank), dtype=jnp.float32) / scale
      b = jnp.zeros((rank, d_out), dtype=jnp.float32)
    else:
      num_layers, d_in, d_out = shape
      scale = jnp.sqrt(jnp.asarray(d_in, dtype=jnp.float32))
      layer_keys = jax.random.split(leaf_key, num_layers)
      a = (
          jax.vmap(
              lambda k, di=d_in: jax.random.normal(
                  k, (di, rank), dtype=jnp.float32
              )
          )(layer_keys)
          / scale
      )
      b = jnp.zeros((num_layers, rank, d_out), dtype=jnp.float32)
    out_leaves.append({'a': a, 'b': b})
  return jax.tree_util.tree_unflatten(treedef, out_leaves)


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
  base_out = x @ w_base
  if adapter is None:
    return base_out
  rank = adapter['a'].shape[-1]
  scale = jnp.asarray(alpha / rank, dtype=x.dtype)
  a = adapter['a'].astype(x.dtype)
  b = adapter['b'].astype(x.dtype)
  return base_out + scale * ((x @ a) @ b)


def count_lora_params(
    base_params: Any, lora_params: Any
) -> tuple[int, int, float]:
  """Returns `(trainable, total_base, fraction)` using Python ints/float."""
  trainable = _count_params(lora_params)
  total_base = _count_params(base_params)
  fraction = trainable / total_base if total_base > 0 else 0.0
  return trainable, total_base, float(fraction)


def lora_memory_budget(base_params: Any, lora_params: Any) -> LoraBudget:
  """Returns `LoraBudget(2 * N_base + 16 * N_trainable, 16 * N_base)`."""
  trainable, total_base, _ = count_lora_params(base_params, lora_params)
  return LoraBudget(2 * total_base + 16 * trainable, 16 * total_base)


def merge_lora_tree(base_params: _Tree, lora_params: Any, alpha: float) -> _Tree:
  """Returns a new pytree with `(alpha / rank) * (A @ B)` added in float32.

  Casts each merged leaf back to its original dtype and leaves untargeted
  (`None`) leaves unchanged.
  """

  def _merge(w_base: Any, adapter: Any) -> Any:
    if w_base is None or adapter is None:
      return w_base
    rank = adapter['a'].shape[-1]
    a = adapter['a'].astype(jnp.float32)
    b = adapter['b'].astype(jnp.float32)
    delta = (alpha / rank) * (a @ b)
    return (w_base.astype(jnp.float32) + delta).astype(w_base.dtype)

  return jax.tree_util.tree_map(
      _merge, base_params, lora_params, is_leaf=lambda x: x is None
  )


def unmerge_lora_tree(
    merged_params: _Tree, lora_params: Any, alpha: float
) -> _Tree:
  """Returns a new pytree with `(alpha / rank) * (A @ B)` subtracted in FP32."""
  return merge_lora_tree(merged_params, lora_params, -alpha)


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
  if not math.isfinite(peak_lr) or peak_lr <= 0.0:
    raise ValueError('peak_lr must be positive and finite')
  if total_steps < 1:
    raise ValueError('total_steps must be at least 1')
  if not (0.0 <= warmup_frac <= 1.0):
    raise ValueError('warmup_frac must lie in [0, 1]')
  if weight_decay < 0.0:
    raise ValueError('weight_decay must be nonnegative')
  if not math.isfinite(max_grad_norm) or max_grad_norm <= 0.0:
    raise ValueError('max_grad_norm must be positive and finite')

  warmup_steps = max(1, int(total_steps * warmup_frac))
  decay_steps = max(total_steps, warmup_steps + 1)
  schedule = optax.warmup_cosine_decay_schedule(
      init_value=0.0,
      peak_value=peak_lr,
      warmup_steps=warmup_steps,
      decay_steps=decay_steps,
      end_value=0.1 * peak_lr,
  )
  return optax.chain(
      optax.clip_by_global_norm(max_grad_norm),
      optax.adamw(learning_rate=schedule, weight_decay=weight_decay),
  )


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

  def loss_fn(lp: Any) -> jax.Array:
    logits = forward_fn(base_params, lp, batch['ids'], alpha=alpha)
    return masked_sft_loss(logits, batch['ids'], batch['mask'])

  loss, grads = jax.value_and_grad(loss_fn)(lora_params)
  updates, new_opt_state = tx.update(grads, opt_state, lora_params)
  new_lora = optax.apply_updates(lora_params, updates)
  metrics = {'loss': loss, 'grad_norm': optax.global_norm(grads)}
  return new_lora, new_opt_state, metrics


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

  def loss_fn(params: Any) -> jax.Array:
    logits = forward_fn(params, batch['ids'])
    return masked_sft_loss(logits, batch['ids'], batch['mask'])

  loss, grads = jax.value_and_grad(loss_fn)(base_params)
  updates, new_opt_state = tx.update(grads, opt_state, base_params)
  new_params = optax.apply_updates(base_params, updates)
  metrics = {'loss': loss, 'grad_norm': optax.global_norm(grads)}
  return new_params, new_opt_state, metrics


def effective_delta_norm(
    base_before: Any,
    base_after_or_lora: Any,
    alpha: float | None = None,
) -> jax.Array:
  """Returns global Frobenius norm `sqrt(sum ||dW||_F^2)` in float32.

  When `alpha is None`, `base_after_or_lora` is a full updated parameter tree.
  Otherwise it is a matching LoRA adapter tree and `dW = (alpha / r) * A @ B`.
  """

  def _sq_norm(before: Any, other: Any) -> jax.Array:
    if before is None or other is None:
      return jnp.asarray(0.0, dtype=jnp.float32)
    if alpha is None:
      delta = other.astype(jnp.float32) - before.astype(jnp.float32)
    else:
      rank = other['a'].shape[-1]
      delta = (alpha / rank) * (
          other['a'].astype(jnp.float32) @ other['b'].astype(jnp.float32)
      )
    return jnp.sum(jnp.square(delta))

  sq_tree = jax.tree_util.tree_map(
      _sq_norm, base_before, base_after_or_lora, is_leaf=lambda x: x is None
  )
  sq_sum = jnp.asarray(0.0, dtype=jnp.float32)
  for leaf in jax.tree_util.tree_leaves(sq_tree):
    sq_sum = sq_sum + leaf
  return jnp.sqrt(sq_sum)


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
  part_tx = optax.partition(
      {'train': trainable_tx, 'freeze': optax.set_to_zero()}, label_fn
  )
  if opt_state is None:
    opt_state = part_tx.init(params)

  def loss_fn(p: Any) -> jax.Array:
    logits = forward_fn(p, batch['ids'])
    return masked_sft_loss(logits, batch['ids'], batch['mask'])

  loss, grads = jax.value_and_grad(loss_fn)(params)
  updates, new_opt_state = part_tx.update(grads, opt_state, params)
  new_params = optax.apply_updates(params, updates)
  metrics = {'loss': loss, 'grad_norm': optax.global_norm(grads)}
  return new_params, new_opt_state, metrics


# 17.4: Deterministic held-out evaluation harness and paired bootstrap CI.
def normalize_answer(text: str) -> str:
  """Strips, lowercases, collapses whitespace runs, and drops trailing dots."""
  return ' '.join(text.strip().lower().split()).rstrip('.').strip()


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
  if n <= 0:
    raise ValueError('n must be positive')
  train_ngrams: set[tuple[str, ...]] = set()
  train_short: set[tuple[str, ...]] = set()
  for prompt in train_prompts:
    tokens = normalize_answer(prompt).split()
    if not tokens:
      continue
    if len(tokens) < n:
      train_short.add(tuple(tokens))
    else:
      for idx in range(len(tokens) - n + 1):
        train_ngrams.add(tuple(tokens[idx : idx + n]))

  leaked: set[int] = set()
  for eval_idx, prompt in enumerate(eval_prompts):
    tokens = normalize_answer(prompt).split()
    if not tokens:
      continue
    if len(tokens) < n:
      if tuple(tokens) in train_short:
        leaked.add(eval_idx)
    else:
      if any(
          tuple(tokens[idx : idx + n]) in train_ngrams
          for idx in range(len(tokens) - n + 1)
      ):
        leaked.add(eval_idx)
  return leaked


def summarize_eval(
    predictions: Sequence[str],
    references: Sequence[str],
    stopped_at_eos: Sequence[bool],
) -> dict[str, Any]:
  """Returns `exact_match`, `eos_rate`, `truncation_rate`, and `per_example`.

  Reject unequal input lengths with ValueError.
  """
  if not (len(predictions) == len(references) == len(stopped_at_eos)):
    raise ValueError('predictions, references, and stopped_at_eos must align')
  if not predictions:
    return {
        'exact_match': 0.0,
        'eos_rate': 0.0,
        'truncation_rate': 0.0,
        'per_example': [],
    }
  per_example = [
      1.0 if normalize_answer(pred) == normalize_answer(ref) else 0.0
      for pred, ref in zip(predictions, references)
  ]
  exact_match = sum(per_example) / len(per_example)
  eos_rate = sum(1.0 if flag else 0.0 for flag in stopped_at_eos) / len(
      stopped_at_eos
  )
  return {
      'exact_match': exact_match,
      'eos_rate': eos_rate,
      'truncation_rate': 1.0 - eos_rate,
      'per_example': per_example,
  }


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
  a = jnp.asarray(scores_a, dtype=jnp.float32)
  b = jnp.asarray(scores_b, dtype=jnp.float32)
  if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape or a.shape[0] == 0:
    raise ValueError('scores_a and scores_b must be nonempty 1D arrays')
  if num_resamples <= 0:
    raise ValueError('num_resamples must be positive')
  if not (0.0 < alpha < 1.0):
    raise ValueError('alpha must lie strictly in (0, 1)')

  n = a.shape[0]
  obs_diff = float(jnp.mean(b - a))
  indices = jax.random.randint(key, (num_resamples, n), 0, n)
  diffs = jnp.mean(b[indices] - a[indices], axis=1)
  ci_low = float(jnp.quantile(diffs, alpha / 2.0))
  ci_high = float(jnp.quantile(diffs, 1.0 - alpha / 2.0))
  return obs_diff, ci_low, ci_high


def retention_perplexity(
    logits: jax.typing.ArrayLike,
    ids: jax.typing.ArrayLike,
    pad_mask: jax.typing.ArrayLike,
) -> jax.Array:
  """Returns `exp(masked_sft_loss(logits, ids, pad_mask))` in float32."""
  return jnp.exp(masked_sft_loss(logits, ids, pad_mask))
