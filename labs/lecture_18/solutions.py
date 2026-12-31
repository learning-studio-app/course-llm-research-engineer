"""Lecture 18: reference solutions for reward modeling and DPO."""

from collections.abc import Callable, Mapping, Sequence
import functools
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
import optax

_Tree = TypeVar('_Tree')


# 18.1: Bradley-Terry reward head and pairwise ranking loss.
def gather_last_valid_hidden(
    hidden: jax.typing.ArrayLike,
    attention_mask: jax.typing.ArrayLike,
) -> jax.Array:
  """Selects the last valid token's hidden state `[B, D]` without Python loops.

  Args:
    hidden: Hidden states of shape `[B, T, D]`.
    attention_mask: Binary/numeric mask of shape `[B, T]` (`1` valid, `0` pad).
  """
  h = jnp.asarray(hidden)
  mask = jnp.asarray(attention_mask)
  positions = jnp.arange(h.shape[1], dtype=jnp.int32)
  masked_pos = jnp.where(mask > 0, positions[None, :], -1)
  last_idx = jnp.argmax(masked_pos, axis=-1)
  return h[jnp.arange(h.shape[0]), last_idx]


def reward_head_forward(
    hidden: jax.typing.ArrayLike,
    attention_mask: jax.typing.ArrayLike,
    w_r: jax.typing.ArrayLike,
    b_r: jax.typing.ArrayLike,
) -> jax.Array:
  """Projects the gathered final valid hidden state to `[B]` scalar rewards."""
  last = gather_last_valid_hidden(hidden, attention_mask).astype(jnp.float32)
  w = jnp.asarray(w_r, dtype=jnp.float32)
  b = jnp.asarray(b_r, dtype=jnp.float32)
  return jnp.reshape(last @ w + b, (last.shape[0],))


def bradley_terry_loss(
    r_chosen: jax.typing.ArrayLike,
    r_rejected: jax.typing.ArrayLike,
    margin: float = 0.0,
    l2_reg: float = 0.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Computes numerically stable Bradley-Terry pairwise MLE loss.

  Computes `-mean(log_sigmoid(r_chosen - r_rejected - margin))` plus
  `l2_reg * mean((r_chosen + r_rejected)^2)`. Returns `(loss, metrics)` with
  `loss`, `accuracy`, `margin_mean`, and `reward_mean`. Reject `l2_reg < 0`
  with ValueError.
  """
  if l2_reg < 0.0:
    raise ValueError('l2_reg must be nonnegative')
  r_c = jnp.asarray(r_chosen, dtype=jnp.float32)
  r_r = jnp.asarray(r_rejected, dtype=jnp.float32)
  diff = r_c - r_r
  loss = -jnp.mean(jax.nn.log_sigmoid(diff - margin))
  if l2_reg > 0.0:
    loss = loss + l2_reg * jnp.mean(jnp.square(r_c + r_r))
  metrics = {
      'loss': loss,
      'accuracy': jnp.mean((diff > 0.0).astype(jnp.float32)),
      'margin_mean': jnp.mean(diff),
      'reward_mean': 0.5 * jnp.mean(r_c + r_r),
  }
  return loss, metrics


def listwise_k_ranking_loss(
    rewards: jax.typing.ArrayLike,
    ranks: jax.typing.ArrayLike,
) -> jax.Array:
  """Averages `-log_sigmoid(r_i - r_j)` over all pairs with `rank_i < rank_j`.

  Args:
    rewards: Scores of shape `[B, K]`.
    ranks: Integer ranks of shape `[B, K]` (smaller is better; ties ignored).
  """
  r = jnp.asarray(rewards, dtype=jnp.float32)
  rk = jnp.asarray(ranks)
  diff = r[:, :, None] - r[:, None, :]
  valid = (rk[:, :, None] < rk[:, None, :]).astype(jnp.float32)
  denom = jnp.maximum(jnp.sum(valid), 1.0)
  return jnp.sum(-jax.nn.log_sigmoid(diff) * valid) / denom


def calibrate_rewards(
    rewards: jax.typing.ArrayLike, eps: float = 1e-8
) -> jax.Array:
  """Standardizes rewards to zero mean and unit std (zeros if constant)."""
  r = jnp.asarray(rewards, dtype=jnp.float32)
  mean = jnp.mean(r)
  std = jnp.std(r)
  safe_std = jnp.where(std < eps, 1.0, std)
  return jnp.where(std < eps, jnp.zeros_like(r), (r - mean) / safe_std)


# 18.2: Gibbs policy identity and DPO gradient verification.
def gibbs_optimal_policy(
    ref_probs: jax.typing.ArrayLike,
    rewards: jax.typing.ArrayLike,
    beta: float,
) -> tuple[jax.Array, jax.Array]:
  """Returns `(pi_star, log_z)` for the KL-regularized optimal policy.

  Computes `log_unnorm = log(ref_probs) + rewards / beta` stably using
  `log_softmax` and `logsumexp`. Reject `beta <= 0` with ValueError.
  """
  if beta <= 0.0:
    raise ValueError('beta must be strictly positive')
  ref = jnp.asarray(ref_probs, dtype=jnp.float32)
  rew = jnp.asarray(rewards, dtype=jnp.float32)
  safe_ref = jnp.where(ref > 0.0, ref, 1.0)
  log_unnorm = jnp.where(ref > 0.0, jnp.log(safe_ref) + rew / beta, -jnp.inf)
  log_z = jax.nn.logsumexp(log_unnorm, axis=-1)
  pi_star = jnp.exp(jax.nn.log_softmax(log_unnorm, axis=-1))
  return pi_star, log_z


def kl_regularized_objective(
    pi: jax.typing.ArrayLike,
    ref_probs: jax.typing.ArrayLike,
    rewards: jax.typing.ArrayLike,
    beta: float,
) -> jax.Array:
  """Returns `sum(pi * rewards) - beta * KL(pi || ref_probs)` in float32."""
  if isinstance(beta, (int, float, np.number)) and beta < 0.0:
    raise ValueError('beta must be nonnegative')
  p = jnp.asarray(pi, dtype=jnp.float32)
  q = jnp.asarray(ref_probs, dtype=jnp.float32)
  r = jnp.asarray(rewards, dtype=jnp.float32)
  beta_arr = jnp.asarray(beta, dtype=jnp.float32)
  out_of_support = jnp.any((p > 0.0) & (q <= 0.0), axis=-1)
  valid = (p > 0.0) & (q > 0.0)
  safe_p = jnp.where(valid, p, 1.0)
  safe_q = jnp.where(valid, q, 1.0)
  kl = jnp.sum(
      jnp.where(valid, p * (jnp.log(safe_p) - jnp.log(safe_q)), 0.0), axis=-1
  )
  obj = jnp.sum(p * r, axis=-1) - beta_arr * kl
  return jnp.where(out_of_support & (beta_arr > 0.0), -jnp.inf, obj)


def recover_reward_up_to_shift(
    pi_star: jax.typing.ArrayLike,
    ref_probs: jax.typing.ArrayLike,
    beta: float,
) -> jax.Array:
  """Returns `beta * (log(pi_star) - log(ref_probs))` in float32."""
  p = jnp.maximum(jnp.asarray(pi_star, dtype=jnp.float32), 1e-30)
  q = jnp.maximum(jnp.asarray(ref_probs, dtype=jnp.float32), 1e-30)
  return beta * (jnp.log(p) - jnp.log(q))


def analytic_dpo_grad_weights(
    r_w: jax.typing.ArrayLike,
    r_l: jax.typing.ArrayLike,
    beta: float,
) -> tuple[jax.Array, jax.Array]:
  """Returns per-example `(dL/dpol_w, dL/dpol_l)` analytically.

  Returns `(-beta * sigmoid(r_l - r_w), +beta * sigmoid(r_l - r_w))`.
  """
  w = jnp.asarray(r_w, dtype=jnp.float32)
  l = jnp.asarray(r_l, dtype=jnp.float32)
  weight = jax.nn.sigmoid(l - w)
  return -beta * weight, beta * weight


def verify_shift_equivalence(
    ref_probs: jax.typing.ArrayLike,
    rewards: jax.typing.ArrayLike,
    beta: float,
    shift: float,
    atol: float = 1e-5,
) -> bool:
  """Returns True iff shifting `rewards` preserves `pi_star` and BT probs."""
  r = jnp.asarray(rewards, dtype=jnp.float32)
  r_shifted = r + shift
  pi_1, _ = gibbs_optimal_policy(ref_probs, r, beta)
  pi_2, _ = gibbs_optimal_policy(ref_probs, r_shifted, beta)
  bt_1 = jax.nn.sigmoid(r[..., :, None] - r[..., None, :])
  bt_2 = jax.nn.sigmoid(r_shifted[..., :, None] - r_shifted[..., None, :])
  return bool(
      jnp.allclose(pi_1, pi_2, atol=atol) and jnp.allclose(bt_1, bt_2, atol=atol)
  )


# 18.3: DPO loss with frozen reference and implicit reward margin.
def sequence_logprobs(
    logits: jax.typing.ArrayLike,
    ids: jax.typing.ArrayLike,
    completion_mask: jax.typing.ArrayLike,
) -> tuple[jax.Array, jax.Array]:
  """Returns `(sum_logp, token_counts)` of shape `[B]` on completion tokens.

  Uses shifted alignment `logits[:, :-1, :]`, `ids[:, 1:]`, and
  `completion_mask[:, 1:]` in float32.
  """
  log_p = jax.nn.log_softmax(
      jnp.asarray(logits)[:, :-1, :].astype(jnp.float32), axis=-1
  )
  targets = jnp.asarray(ids)[:, 1:, None]
  tok_logp = jnp.take_along_axis(log_p, targets, axis=-1).squeeze(-1)
  mask = jnp.asarray(completion_mask)[:, 1:].astype(jnp.float32)
  return jnp.sum(tok_logp * mask, axis=-1), jnp.sum(mask, axis=-1)


def dpo_loss(
    pol_w: jax.typing.ArrayLike,
    pol_l: jax.typing.ArrayLike,
    ref_w: jax.typing.ArrayLike,
    ref_l: jax.typing.ArrayLike,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Computes exact DPO (or cDPO with `label_smoothing > 0`) loss and metrics.

  Applies `jax.lax.stop_gradient` to `ref_w` and `ref_l`. Returns
  `(loss, metrics)` with `loss`, `r_chosen`, `r_rejected`, `margin`, and
  `reward_acc`. Reject `beta <= 0` or `label_smoothing` outside `[0, 0.5]`
  with ValueError.
  """
  if beta <= 0.0:
    raise ValueError('beta must be strictly positive')
  if not (0.0 <= label_smoothing <= 0.5):
    raise ValueError('label_smoothing must lie in [0, 0.5]')
  rw_ref = jax.lax.stop_gradient(jnp.asarray(ref_w, dtype=jnp.float32))
  rl_ref = jax.lax.stop_gradient(jnp.asarray(ref_l, dtype=jnp.float32))
  r_w = beta * (jnp.asarray(pol_w, dtype=jnp.float32) - rw_ref)
  r_l = beta * (jnp.asarray(pol_l, dtype=jnp.float32) - rl_ref)
  logits = r_w - r_l
  loss_vec = -(1.0 - label_smoothing) * jax.nn.log_sigmoid(
      logits
  ) - label_smoothing * jax.nn.log_sigmoid(-logits)
  loss = jnp.mean(loss_vec)
  metrics = {
      'loss': loss,
      'r_chosen': jnp.mean(r_w),
      'r_rejected': jnp.mean(r_l),
      'margin': jnp.mean(logits),
      'reward_acc': jnp.mean((logits > 0.0).astype(jnp.float32)),
  }
  return loss, metrics


@functools.partial(jax.jit, static_argnames=('forward_fn',))
def cache_reference_logprobs(
    ref_params: Any,
    forward_fn: Callable[[Any, jax.Array], jax.Array],
    chosen_ids: jax.Array,
    chosen_mask: jax.Array,
    rejected_ids: jax.Array,
    rejected_mask: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Runs one concatenated `(2B, T)` pass and returns `(ref_w, ref_l)`."""
  all_ids = jnp.concatenate([chosen_ids, rejected_ids], axis=0)
  all_mask = jnp.concatenate([chosen_mask, rejected_mask], axis=0)
  logits = jax.lax.stop_gradient(forward_fn(ref_params, all_ids))
  all_logp, _ = sequence_logprobs(logits, all_ids, all_mask)
  batch_size = chosen_ids.shape[0]
  return all_logp[:batch_size], all_logp[batch_size:]


@functools.partial(
    jax.jit, static_argnames=('forward_fn', 'tx', 'beta', 'label_smoothing')
)
def dpo_train_step(
    params: _Tree,
    opt_state: Any,
    batch: Mapping[str, jax.Array],
    forward_fn: Callable[[Any, jax.Array], jax.Array],
    tx: optax.GradientTransformation,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[_Tree, Any, dict[str, jax.Array]]:
  """Runs one jitted DPO step with cached `ref_w`/`ref_l` in `batch`.

  Expects `batch` keys `chosen_ids`, `chosen_mask`, `rejected_ids`,
  `rejected_mask`, `ref_w`, and `ref_l`. Runs a single `(2B, T)` forward pass
  and returns `(new_params, new_opt_state, metrics)`.
  """
  all_ids = jnp.concatenate(
      [batch['chosen_ids'], batch['rejected_ids']], axis=0
  )
  all_mask = jnp.concatenate(
      [batch['chosen_mask'], batch['rejected_mask']], axis=0
  )
  batch_size = batch['chosen_ids'].shape[0]

  def loss_fn(p: Any) -> tuple[jax.Array, dict[str, jax.Array]]:
    logits = forward_fn(p, all_ids)
    all_logp, _ = sequence_logprobs(logits, all_ids, all_mask)
    return dpo_loss(
        all_logp[:batch_size],
        all_logp[batch_size:],
        batch['ref_w'],
        batch['ref_l'],
        beta=beta,
        label_smoothing=label_smoothing,
    )

  (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
  updates, new_opt_state = tx.update(grads, opt_state, params)
  new_params = optax.apply_updates(params, updates)
  metrics = {**metrics, 'grad_norm': optax.global_norm(grads)}
  return new_params, new_opt_state, metrics


@functools.partial(
    jax.jit,
    static_argnames=('forward_fn', 'tx', 'alpha', 'beta', 'label_smoothing'),
)
def lora_dpo_train_step(
    lora_params: _Tree,
    opt_state: Any,
    base_params: Any,
    batch: Mapping[str, jax.Array],
    forward_fn: Callable[..., jax.Array],
    tx: optax.GradientTransformation,
    alpha: float,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[_Tree, Any, dict[str, jax.Array]]:
  """Runs one DPO step toggling `lora_params` vs `None` on frozen `base_params`.

  Evaluates the frozen reference with `forward_fn(base_params, None, all_ids,
  alpha=alpha)` (under `stop_gradient`) and updates only `lora_params`.
  """
  all_ids = jnp.concatenate(
      [batch['chosen_ids'], batch['rejected_ids']], axis=0
  )
  all_mask = jnp.concatenate(
      [batch['chosen_mask'], batch['rejected_mask']], axis=0
  )
  batch_size = batch['chosen_ids'].shape[0]
  ref_logits = jax.lax.stop_gradient(
      forward_fn(base_params, None, all_ids, alpha=alpha)
  )
  ref_logp, _ = sequence_logprobs(ref_logits, all_ids, all_mask)
  ref_w = ref_logp[:batch_size]
  ref_l = ref_logp[batch_size:]

  def loss_fn(lp: Any) -> tuple[jax.Array, dict[str, jax.Array]]:
    pol_logits = forward_fn(base_params, lp, all_ids, alpha=alpha)
    pol_logp, _ = sequence_logprobs(pol_logits, all_ids, all_mask)
    return dpo_loss(
        pol_logp[:batch_size],
        pol_logp[batch_size:],
        ref_w,
        ref_l,
        beta=beta,
        label_smoothing=label_smoothing,
    )

  (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(lora_params)
  updates, new_opt_state = tx.update(grads, opt_state, lora_params)
  new_lora = optax.apply_updates(lora_params, updates)
  metrics = {**metrics, 'grad_norm': optax.global_norm(grads)}
  return new_lora, new_opt_state, metrics


# 18.4: DPO vs SFT benchmark and likelihood-displacement audit.
def dpo_nll_loss(
    pol_w: jax.typing.ArrayLike,
    pol_l: jax.typing.ArrayLike,
    ref_w: jax.typing.ArrayLike,
    ref_l: jax.typing.ArrayLike,
    count_w: jax.typing.ArrayLike,
    beta: float = 0.1,
    nll_weight: float = 0.1,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Combines `dpo_loss` with `nll_weight * mean(-pol_w / max(count_w, 1))`."""
  if nll_weight < 0.0:
    raise ValueError('nll_weight must be nonnegative')
  base_loss, metrics = dpo_loss(pol_w, pol_l, ref_w, ref_l, beta=beta)
  safe_count = jnp.maximum(jnp.asarray(count_w, dtype=jnp.float32), 1.0)
  chosen_nll = jnp.mean(-jnp.asarray(pol_w, dtype=jnp.float32) / safe_count)
  total = base_loss + nll_weight * chosen_nll
  out_metrics = {
      **metrics,
      'loss': total,
      'dpo_loss': base_loss,
      'chosen_nll': chosen_nll,
  }
  return total, out_metrics


def detect_likelihood_displacement(
    history: Sequence[Mapping[str, float]],
) -> dict[str, Any]:
  """Flags rising margin alongside falling negative `r_chosen`.

  Returns `{'displaced': bool, 'chosen_drop': float, 'margin_gain': float}`
  where `chosen_drop = first_r_chosen - last_r_chosen`.
  """
  if not history:
    return {'displaced': False, 'chosen_drop': 0.0, 'margin_gain': 0.0}
  first = history[0]
  last = history[-1]
  first_margin = float(first['margin'])
  last_margin = float(last['margin'])
  first_chosen = float(first['r_chosen'])
  last_chosen = float(last['r_chosen'])
  displaced = (
      last_margin > first_margin
      and last_chosen < 0.0
      and last_chosen < first_chosen
  )
  return {
      'displaced': displaced,
      'chosen_drop': first_chosen - last_chosen,
      'margin_gain': last_margin - first_margin,
  }


def length_margin_correlation(
    margins: Sequence[float] | jax.typing.ArrayLike,
    len_chosen: Sequence[float] | jax.typing.ArrayLike,
    len_rejected: Sequence[float] | jax.typing.ArrayLike,
) -> float:
  """Returns Pearson correlation between `margins` and `len_chosen - len_rejected`.

  Returns `0.0` when fewer than 2 items or either side has zero variance.
  """
  x = np.asarray(margins, dtype=np.float64)
  lc = np.asarray(len_chosen, dtype=np.float64)
  lr = np.asarray(len_rejected, dtype=np.float64)
  if not (x.shape == lc.shape == lr.shape):
    raise ValueError('margins, len_chosen, and len_rejected must match shape')
  if x.size < 2:
    return 0.0
  y = lc - lr
  dx = x - np.mean(x)
  dy = y - np.mean(y)
  denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
  if denom == 0.0:
    return 0.0
  return float(np.clip(np.sum(dx * dy) / denom, -1.0, 1.0))


def compare_sft_vs_dpo(
    sft_metrics: Mapping[str, float],
    dpo_metrics: Mapping[str, float],
) -> dict[str, Any]:
  """Returns a structured comparison of matched SFT and DPO preference metrics."""
  sft_acc = float(sft_metrics['reward_acc'])
  dpo_acc = float(dpo_metrics['reward_acc'])
  sft_margin = float(sft_metrics['mean_margin'])
  dpo_margin = float(dpo_metrics['mean_margin'])
  sft_nll = float(sft_metrics['chosen_nll'])
  dpo_nll = float(dpo_metrics['chosen_nll'])
  return {
      'reward_acc': {'sft': sft_acc, 'dpo': dpo_acc},
      'mean_margin': {'sft': sft_margin, 'dpo': dpo_margin},
      'chosen_nll': {'sft': sft_nll, 'dpo': dpo_nll},
      'delta_reward_acc': dpo_acc - sft_acc,
      'delta_margin': dpo_margin - sft_margin,
      'delta_chosen_nll': dpo_nll - sft_nll,
  }


def simpo_margin_loss(
    pol_w: jax.typing.ArrayLike,
    pol_l: jax.typing.ArrayLike,
    count_w: jax.typing.ArrayLike,
    count_l: jax.typing.ArrayLike,
    beta: float = 2.0,
    gamma: float = 0.5,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Computes length-normalized reference-free SimPO margin loss."""
  if beta <= 0.0:
    raise ValueError('beta must be strictly positive')
  avg_w = jnp.asarray(pol_w, dtype=jnp.float32) / jnp.maximum(
      jnp.asarray(count_w, dtype=jnp.float32), 1.0
  )
  avg_l = jnp.asarray(pol_l, dtype=jnp.float32) / jnp.maximum(
      jnp.asarray(count_l, dtype=jnp.float32), 1.0
  )
  scaled_diff = beta * (avg_w - avg_l)
  loss = -jnp.mean(jax.nn.log_sigmoid(scaled_diff - gamma))
  metrics = {
      'loss': loss,
      'margin': jnp.mean(scaled_diff),
      'reward_acc': jnp.mean((scaled_diff > 0.0).astype(jnp.float32)),
  }
  return loss, metrics
