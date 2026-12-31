"""Lecture 19: reference solutions for REINFORCE, PPO and GRPO."""

from collections.abc import Callable, Mapping
import functools
import math
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import optax

_Tree = TypeVar('_Tree')


# 19.1: REINFORCE and RLOO baseline estimator.
def exact_bandit_grad(
    logits: jax.typing.ArrayLike,
    action_rewards: jax.typing.ArrayLike,
) -> jax.Array:
  """Returns `grad_logits sum_a softmax(logits)_a * action_rewards_a`."""
  z0 = jnp.asarray(logits, dtype=jnp.float32)
  rewards = jnp.asarray(action_rewards, dtype=jnp.float32)
  return jax.grad(lambda z: jnp.sum(jax.nn.softmax(z) * rewards))(z0)


def rloo_advantages(rewards: jax.typing.ArrayLike) -> jax.Array:
  """Returns unbiased leave-one-out advantages `[B, G]` (`G >= 2`).

  Computes `b_i = (sum(r) - r_i) / (G - 1)` along the last axis and wraps
  `rewards - b_i` in `jax.lax.stop_gradient`. Reject `G < 2` with ValueError.
  """
  r = jnp.asarray(rewards, dtype=jnp.float32)
  if r.ndim < 1 or r.shape[-1] < 2:
    raise ValueError('rloo_advantages requires group size G >= 2')
  g = r.shape[-1]
  total = jnp.sum(r, axis=-1, keepdims=True)
  baseline = (total - r) / (g - 1)
  return jax.lax.stop_gradient(r - baseline)


def reinforce_surrogate(
    logprobs: jax.typing.ArrayLike,
    advantages: jax.typing.ArrayLike,
) -> jax.Array:
  """Returns `-mean(stop_gradient(advantages) * logprobs)` in float32."""
  adv = jax.lax.stop_gradient(jnp.asarray(advantages, dtype=jnp.float32))
  return -jnp.mean(adv * jnp.asarray(logprobs, dtype=jnp.float32))


def estimate_grad_variance(
    key: jax.Array,
    logits: jax.typing.ArrayLike,
    action_rewards: jax.typing.ArrayLike,
    group_size: int,
    num_trials: int,
    use_baseline: bool,
) -> tuple[jax.Array, jax.Array]:
  """Returns `(mean_grad, mean_var)` of reward-ascent estimates across trials.

  Samples `num_trials` independent groups of size `group_size` from
  `softmax(logits)`, negates the surrogate loss gradient to obtain each ascent
  estimate, and returns the mean gradient vector and mean coordinate variance.
  """
  if group_size < 1 or num_trials < 1:
    raise ValueError('group_size and num_trials must be positive')
  if use_baseline and group_size < 2:
    raise ValueError('group_size must be at least 2 when use_baseline is True')
  z0 = jnp.asarray(logits, dtype=jnp.float32)
  r_table = jnp.asarray(action_rewards, dtype=jnp.float32)

  def _trial(subkey: jax.Array) -> jax.Array:
    actions = jax.random.categorical(subkey, z0, shape=(group_size,))
    sampled = r_table[actions]
    adv = (
        rloo_advantages(sampled[None, :])[0]
        if use_baseline
        else jax.lax.stop_gradient(sampled)
    )

    def _loss(z: jax.Array) -> jax.Array:
      return reinforce_surrogate(jax.nn.log_softmax(z)[actions], adv)

    return -jax.grad(_loss)(z0)

  grads = jax.vmap(_trial)(jax.random.split(key, num_trials))
  return jnp.mean(grads, axis=0), jnp.mean(jnp.var(grads, axis=0))


def verify_baseline_unbiased(
    key: jax.Array,
    logits: jax.typing.ArrayLike,
    action_rewards: jax.typing.ArrayLike,
    group_size: int = 8,
    num_trials: int = 1000,
    shift: float = 1000.0,
) -> dict[str, float]:
  """Compares RLOO and raw REINFORCE gradient variance under a reward shift."""
  z0 = jnp.asarray(logits, dtype=jnp.float32)
  r = jnp.asarray(action_rewards, dtype=jnp.float32)
  r_shifted = r + shift
  exact = exact_bandit_grad(z0, r)

  mean_base, var_base = estimate_grad_variance(
      key, z0, r, group_size, num_trials, use_baseline=True
  )
  mean_base_s, var_base_s = estimate_grad_variance(
      key, z0, r_shifted, group_size, num_trials, use_baseline=True
  )
  _, var_raw = estimate_grad_variance(
      key, z0, r, group_size, num_trials, use_baseline=False
  )
  _, var_raw_s = estimate_grad_variance(
      key, z0, r_shifted, group_size, num_trials, use_baseline=False
  )
  return {
      'exact_max_err': float(jnp.max(jnp.abs(mean_base - exact))),
      'shifted_grad_max_diff': float(jnp.max(jnp.abs(mean_base_s - mean_base))),
      'baseline_var': float(var_base),
      'baseline_shifted_var': float(var_base_s),
      'raw_var': float(var_raw),
      'raw_shifted_var': float(var_raw_s),
  }


# 19.2: PPO clipped surrogate and clip-fraction telemetry.
def asymmetric_ppo_surrogate(
    logp_theta: jax.typing.ArrayLike,
    logp_old: jax.typing.ArrayLike,
    advantages: jax.typing.ArrayLike,
    mask: jax.typing.ArrayLike,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Computes masked PPO surrogate with clip-higher bounds `[1-eps_low, 1+eps_high]`."""
  if not (0.0 <= eps_low < 1.0) or eps_high < 0.0:
    raise ValueError('eps_low must be in [0, 1) and eps_high must be >= 0')
  lp_t = jnp.asarray(logp_theta, dtype=jnp.float32)
  lp_o = jax.lax.stop_gradient(jnp.asarray(logp_old, dtype=jnp.float32))
  adv = jax.lax.stop_gradient(jnp.asarray(advantages, dtype=jnp.float32))
  m = jnp.asarray(mask, dtype=jnp.float32)

  log_ratio = lp_t - lp_o
  ratio = jnp.exp(log_ratio)
  raw = ratio * adv
  low = 1.0 - eps_low
  high = 1.0 + eps_high
  clipped = jnp.clip(ratio, low, high) * adv
  surr = jnp.minimum(raw, clipped)

  active = jnp.maximum(jnp.sum(m), 1.0)
  loss = -jnp.sum(surr * m) / active
  was_clipped = (clipped < raw) & ((ratio < low) | (ratio > high))
  metrics = {
      'loss': loss,
      'clip_frac': jnp.sum(was_clipped.astype(jnp.float32) * m) / active,
      'ratio_mean': jnp.sum(ratio * m) / active,
      'approx_kl': jnp.sum((jnp.expm1(log_ratio) - log_ratio) * m) / active,
  }
  return loss, metrics


def ppo_clipped_surrogate(
    logp_theta: jax.typing.ArrayLike,
    logp_old: jax.typing.ArrayLike,
    advantages: jax.typing.ArrayLike,
    mask: jax.typing.ArrayLike,
    clip_eps: float = 0.2,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Computes masked PPO-Clip loss and telemetry.

  Returns `(loss, metrics)` with `loss`, `clip_frac` (active tokens where
  `|ratio - 1| > clip_eps` and the clipped branch is strictly smaller),
  `ratio_mean`, and `approx_kl` (`mean((ratio - 1) - log(ratio))`).
  """
  return asymmetric_ppo_surrogate(
      logp_theta, logp_old, advantages, mask, eps_low=clip_eps, eps_high=clip_eps
  )


def ppo_memory_bill_bytes(
    num_params: int,
    lora_frac: float | None = None,
    use_verifier: bool = False,
) -> dict[str, int | float]:
  """Compares RLHF-PPO vs GRPO-RLVR model-state memory in bytes.

  Full precision/AdamW defaults (16 bytes trainable, 2 bytes frozen BF16):
  `ppo_rlhf_bytes = 36 * N` (4 models; `34 * N` when `use_verifier=True`),
  `grpo_rlvr_bytes = 18 * N` (or `round(2 * N + 16 * lora_frac * N)` with LoRA,
  while LoRA PPO uses a shared frozen base plus actor and critic adapters, plus
  an extra `2 * N` reward model when `not use_verifier`).
  """
  if num_params < 0:
    raise ValueError('num_params must be nonnegative')
  if lora_frac is None:
    ppo = (34 if use_verifier else 36) * int(num_params)
    grpo = 18 * int(num_params)
  else:
    if lora_frac < 0.0:
      raise ValueError('lora_frac must be nonnegative')
    base_mult = 2 if use_verifier else 4
    ppo = int(round((base_mult + 32.0 * lora_frac) * num_params))
    grpo = int(round((2.0 + 16.0 * lora_frac) * num_params))
  return {
      'ppo_rlhf_bytes': ppo,
      'grpo_rlvr_bytes': grpo,
      'savings_bytes': ppo - grpo,
      'ratio': float(ppo / grpo) if grpo > 0 else 0.0,
  }


def verify_clip_zero_grad(clip_eps: float = 0.2) -> bool:
  """Returns True iff PPO-Clip zeroes only the two over-optimistic branches."""
  if not (0.0 < clip_eps < 0.9):
    raise ValueError('clip_eps must lie in (0, 0.9)')
  margin = 0.1
  r_high = 1.0 + clip_eps + margin
  r_low = 1.0 - clip_eps - margin

  def _grad_at(ratio: float, adv: float) -> float:
    fn = lambda lp: ppo_clipped_surrogate(
        jnp.array([lp], dtype=jnp.float32),
        jnp.array([0.0], dtype=jnp.float32),
        jnp.array([adv], dtype=jnp.float32),
        jnp.array([1.0], dtype=jnp.float32),
        clip_eps=clip_eps,
    )[0]
    return float(jax.grad(fn)(jnp.asarray(math.log(ratio), dtype=jnp.float32)))

  return (
      abs(_grad_at(r_high, 1.0)) == 0.0
      and abs(_grad_at(r_low, -1.0)) == 0.0
      and abs(_grad_at(r_low, 1.0)) > 0.0
      and abs(_grad_at(r_high, -1.0)) > 0.0
  )


# 19.3: GRPO group advantages, k3 KL and clipped loss.
def grpo_advantages(
    rewards: jax.typing.ArrayLike, eps: float = 1e-6
) -> jax.Array:
  """Returns group-standardized `[B, G]` advantages using `ddof=0`.

  All-equal rows return exact zeros. Wrapped in `jax.lax.stop_gradient`.
  """
  r = jnp.asarray(rewards, dtype=jnp.float32)
  centered = r - jnp.mean(r, axis=-1, keepdims=True)
  std = jnp.std(r, axis=-1, keepdims=True, ddof=0)
  tied = jnp.max(r, axis=-1, keepdims=True) == jnp.min(
      r, axis=-1, keepdims=True
  )
  return jax.lax.stop_gradient(jnp.where(tied, 0.0, centered / (std + eps)))


def schulman_k3_kl(
    logp_theta: jax.typing.ArrayLike,
    logp_ref: jax.typing.ArrayLike,
) -> jax.Array:
  """Computes unclipped `expm1(u) - u` for `u = stop_gradient(logp_ref) - logp_theta`."""
  ref = jax.lax.stop_gradient(jnp.asarray(logp_ref, dtype=jnp.float32))
  u = ref - jnp.asarray(logp_theta, dtype=jnp.float32)
  return jnp.expm1(u) - u


def grpo_loss(
    logp_theta: jax.typing.ArrayLike,
    logp_old: jax.typing.ArrayLike,
    logp_ref: jax.typing.ArrayLike,
    rewards: jax.typing.ArrayLike,
    mask: jax.typing.ArrayLike,
    clip_eps: float = 0.2,
    beta: float = 0.04,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Computes masked `[B, G, T]` GRPO loss (sequence-mean, token-mean).

  Returns `(loss, metrics)` with active-token `mean_kl` and `clip_frac`,
  `mean_reward`, and `zero_std_frac`.
  """
  if clip_eps < 0.0 or beta < 0.0:
    raise ValueError('clip_eps and beta must be nonnegative')
  r = jnp.asarray(rewards, dtype=jnp.float32)
  m = jnp.asarray(mask, dtype=jnp.float32)
  adv = grpo_advantages(r)[..., None]
  old = jax.lax.stop_gradient(jnp.asarray(logp_old, dtype=jnp.float32))
  ratio = jnp.exp(jnp.asarray(logp_theta, dtype=jnp.float32) - old)
  raw = ratio * adv
  clipped = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
  kl = schulman_k3_kl(logp_theta, logp_ref)
  per_tok = -jnp.minimum(raw, clipped) + beta * kl
  lengths = jnp.maximum(jnp.sum(m, axis=-1), 1.0)
  loss = jnp.mean(jnp.sum(per_tok * m, axis=-1) / lengths)
  active = jnp.maximum(jnp.sum(m), 1.0)
  metrics = {
      'mean_kl': jnp.sum(kl * m) / active,
      'clip_frac': jnp.sum((clipped < raw).astype(jnp.float32) * m) / active,
      'mean_reward': jnp.mean(r),
      'zero_std_frac': jnp.mean(
          (jnp.std(r, axis=-1, ddof=0) < 1e-6).astype(jnp.float32)
      ),
  }
  return loss, metrics


def verify_k3_unbiased_mc(
    key: jax.Array,
    probs_theta: jax.typing.ArrayLike,
    probs_ref: jax.typing.ArrayLike,
    num_samples: int = 50000,
) -> dict[str, float]:
  """Estimates Monte Carlo mean, std, and standard error for `k3` vs `k1`."""
  if num_samples < 1:
    raise ValueError('num_samples must be positive')
  p_t = jnp.asarray(probs_theta, dtype=jnp.float32)
  p_r = jnp.asarray(probs_ref, dtype=jnp.float32)
  log_pt = jnp.log(p_t)
  log_pr = jnp.log(p_r)
  draws = jax.random.categorical(key, log_pt, shape=(num_samples,))
  lp_t = log_pt[draws]
  lp_r = log_pr[draws]
  k3 = schulman_k3_kl(lp_t, lp_r)
  k1 = lp_t - lp_r
  exact_kl = jnp.sum(p_t * (log_pt - log_pr))
  k3_std = float(jnp.std(k3))
  k1_std = float(jnp.std(k1))
  root_n = math.sqrt(num_samples)
  return {
      'exact_kl': float(exact_kl),
      'k3_mean': float(jnp.mean(k3)),
      'k3_std': k3_std,
      'k3_se': k3_std / root_n,
      'k1_mean': float(jnp.mean(k1)),
      'k1_std': k1_std,
      'k1_se': k1_std / root_n,
  }


# 19.4: End-to-end GRPO loop, asymmetric clipping and Dr. GRPO.
def sample_group_rollouts(
    key: jax.Array,
    params: Any,
    prompt_ids: jax.typing.ArrayLike,
    group_size: int,
    max_new_tokens: int,
    step_logits_fn: Callable[[Any, jax.Array, jax.Array], jax.Array],
    eos_id: int,
    temperature: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
  """Samples `group_size` completions per prompt via `jax.lax.scan`.

  Calls `step_logits_fn(params, seq_ids, pos)` returning `[B * G, V]` logits,
  where `seq_ids` has static shape `[B * G, P + max_new_tokens]` and `pos` is
  the index of the latest valid token (`P - 1 + t`). Uses `jnp.argmax` when
  `temperature <= 0`. Returns `(gen_ids, gen_mask)` of shape
  `[B, G, max_new_tokens]`; includes the first `eos_id` in `gen_mask` and sets
  `gen_mask = 0` strictly after it.
  """
  prompts = jnp.asarray(prompt_ids)
  if prompts.ndim != 2 or prompts.shape[1] < 1:
    raise ValueError('prompt_ids must have shape [B, P] with P >= 1')
  if group_size < 1 or max_new_tokens < 1:
    raise ValueError('group_size and max_new_tokens must be positive')

  batch_size, prompt_len = prompts.shape
  bg = batch_size * group_size
  repeated = jnp.repeat(prompts, group_size, axis=0)
  buf = jnp.zeros(
      (bg, prompt_len + max_new_tokens), dtype=prompts.dtype
  ).at[:, :prompt_len].set(repeated)
  finished = jnp.zeros((bg,), dtype=bool)
  eos = jnp.asarray(eos_id, dtype=prompts.dtype)

  def _step(
      carry: tuple[jax.Array, jax.Array, jax.Array], t: jax.Array
  ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    cur_buf, cur_finished, cur_key = carry
    pos = prompt_len - 1 + t
    logits = jnp.asarray(
        step_logits_fn(params, cur_buf, pos), dtype=jnp.float32
    )
    keys = jax.random.split(cur_key, bg + 1)
    next_key = keys[0]
    row_keys = keys[1:]
    if temperature <= 0.0:
      next_tok = jnp.argmax(logits, axis=-1).astype(prompts.dtype)
    else:
      next_tok = jax.vmap(jax.random.categorical)(
          row_keys, logits / temperature
      ).astype(prompts.dtype)
    active = ~cur_finished
    emitted = jnp.where(cur_finished, eos, next_tok)
    new_finished = cur_finished | (next_tok == eos)
    new_buf = cur_buf.at[:, prompt_len + t].set(emitted)
    return (new_buf, new_finished, next_key), (emitted, active.astype(jnp.int32))

  _, (gen_ids_t, gen_mask_t) = jax.lax.scan(
      _step, (buf, finished, key), jnp.arange(max_new_tokens, dtype=jnp.int32)
  )
  gen_ids = jnp.transpose(gen_ids_t, (1, 0)).reshape(
      batch_size, group_size, max_new_tokens
  )
  gen_mask = jnp.transpose(gen_mask_t, (1, 0)).reshape(
      batch_size, group_size, max_new_tokens
  )
  return gen_ids, gen_mask


def token_entropy(
    logits: jax.typing.ArrayLike,
    mask: jax.typing.ArrayLike,
) -> jax.Array:
  """Returns mean Shannon entropy `-sum_v p_v log p_v` over active tokens."""
  log_p = jax.nn.log_softmax(jnp.asarray(logits, dtype=jnp.float32), axis=-1)
  probs = jnp.exp(log_p)
  ent = -jnp.sum(jnp.where(probs > 0.0, probs * log_p, 0.0), axis=-1)
  m = jnp.asarray(mask, dtype=jnp.float32)
  return jnp.sum(ent * m) / jnp.maximum(jnp.sum(m), 1.0)


@functools.partial(
    jax.jit,
    static_argnames=('forward_fn', 'tx', 'num_epochs', 'clip_eps', 'beta'),
)
def grpo_inner_updates(
    params: _Tree,
    opt_state: Any,
    rollout_batch: Mapping[str, jax.Array],
    forward_fn: Callable[[Any, jax.Array], jax.Array],
    tx: optax.GradientTransformation,
    num_epochs: int = 2,
    clip_eps: float = 0.2,
    beta: float = 0.04,
) -> tuple[_Tree, Any, dict[str, jax.Array]]:
  """Runs `num_epochs` GRPO gradient steps over one fixed rollout batch.

  Expects `rollout_batch` keys `ids` (`[B, G, P + T]`, `P >= 1`), `mask`
  (`[B, G, T]`), `logp_old` (`[B, G, T]`), `logp_ref` (`[B, G, T]`), and
  `rewards` (`[B, G]`). Returns `(new_params, new_opt_state, metrics)` where
  `metrics` contains final-epoch scalars plus `loss_by_epoch` and
  `clip_frac_by_epoch`.
  """
  if num_epochs < 1:
    raise ValueError('num_epochs must be at least 1')
  ids = rollout_batch['ids']
  mask = rollout_batch['mask']
  logp_old = rollout_batch['logp_old']
  logp_ref = rollout_batch['logp_ref']
  rewards = rollout_batch['rewards']
  b, g, t_full = ids.shape
  t_gen = mask.shape[-1]
  if t_gen < 1 or t_full <= t_gen:
    raise ValueError('ids length must exceed mask generation length')
  flat_ids = ids.reshape(b * g, t_full)
  targets = flat_ids[:, 1:, None]

  def _loss_fn(p: Any) -> tuple[jax.Array, dict[str, jax.Array]]:
    logits = forward_fn(p, flat_ids)
    log_p = jax.nn.log_softmax(
        logits[:, :-1, :].astype(jnp.float32), axis=-1
    )
    tok_lp = jnp.take_along_axis(log_p, targets, axis=-1).squeeze(-1)
    gen_lp = tok_lp[:, -t_gen:].reshape(b, g, t_gen)
    return grpo_loss(
        gen_lp,
        logp_old,
        logp_ref,
        rewards,
        mask,
        clip_eps=clip_eps,
        beta=beta,
    )

  def _epoch(
      carry: tuple[_Tree, Any], _: None
  ) -> tuple[tuple[_Tree, Any], dict[str, jax.Array]]:
    cur_params, cur_opt_state = carry
    (loss, metrics), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
        cur_params
    )
    updates, new_opt_state = tx.update(grads, cur_opt_state, cur_params)
    new_params = optax.apply_updates(cur_params, updates)
    step_metrics = {
        **metrics,
        'loss': loss,
        'grad_norm': optax.global_norm(grads),
    }
    return (new_params, new_opt_state), step_metrics

  (final_params, final_opt_state), stacked = jax.lax.scan(
      _epoch, (params, opt_state), None, length=num_epochs
  )
  out_metrics = {k: v[-1] for k, v in stacked.items()}
  out_metrics['loss_by_epoch'] = stacked['loss']
  out_metrics['clip_frac_by_epoch'] = stacked['clip_frac']
  return final_params, final_opt_state, out_metrics


def filter_zero_variance_groups(
    rewards: jax.typing.ArrayLike, eps: float = 1e-6
) -> tuple[jax.Array, jax.Array]:
  """Returns `(keep_mask[B], kept_count)` for rows with `std > eps`."""
  r = jnp.asarray(rewards, dtype=jnp.float32)
  keep = jnp.std(r, axis=-1, ddof=0) > eps
  return keep, jnp.sum(keep.astype(jnp.int32))


def dr_grpo_loss(
    logp_theta: jax.typing.ArrayLike,
    logp_old: jax.typing.ArrayLike,
    logp_ref: jax.typing.ArrayLike,
    rewards: jax.typing.ArrayLike,
    mask: jax.typing.ArrayLike,
    max_gen_len: int,
    clip_eps: float = 0.2,
    beta: float = 0.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Computes Dr. GRPO loss without `1/std` or `1/|y_i|` normalization.

  Uses centered advantages `r - mean(r)` and divides each completion's summed
  per-token loss by fixed `max_gen_len`. Returns `(loss, metrics)` as in
  `grpo_loss`.
  """
  if max_gen_len <= 0:
    raise ValueError('max_gen_len must be positive')
  if clip_eps < 0.0 or beta < 0.0:
    raise ValueError('clip_eps and beta must be nonnegative')
  r = jnp.asarray(rewards, dtype=jnp.float32)
  m = jnp.asarray(mask, dtype=jnp.float32)
  adv = jax.lax.stop_gradient(r - jnp.mean(r, axis=-1, keepdims=True))[..., None]
  old = jax.lax.stop_gradient(jnp.asarray(logp_old, dtype=jnp.float32))
  ratio = jnp.exp(jnp.asarray(logp_theta, dtype=jnp.float32) - old)
  raw = ratio * adv
  clipped = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
  kl = schulman_k3_kl(logp_theta, logp_ref)
  per_tok = -jnp.minimum(raw, clipped) + beta * kl
  loss = jnp.mean(jnp.sum(per_tok * m, axis=-1) / float(max_gen_len))
  active = jnp.maximum(jnp.sum(m), 1.0)
  metrics = {
      'mean_kl': jnp.sum(kl * m) / active,
      'clip_frac': jnp.sum((clipped < raw).astype(jnp.float32) * m) / active,
      'mean_reward': jnp.mean(r),
      'zero_std_frac': jnp.mean(
          (jnp.std(r, axis=-1, ddof=0) < 1e-6).astype(jnp.float32)
      ),
  }
  return loss, metrics


def length_by_correctness(
    gen_mask: jax.typing.ArrayLike,
    rewards: jax.typing.ArrayLike,
    threshold: float = 0.5,
) -> tuple[jax.Array, jax.Array]:
  """Returns `(mean_len_correct, mean_len_wrong)` across `[B, G]` rollouts."""
  lengths = jnp.sum(jnp.asarray(gen_mask, dtype=jnp.float32), axis=-1)
  correct = (jnp.asarray(rewards, dtype=jnp.float32) > threshold).astype(
      jnp.float32
  )
  wrong = 1.0 - correct
  mean_correct = jnp.sum(lengths * correct) / jnp.maximum(jnp.sum(correct), 1.0)
  mean_wrong = jnp.sum(lengths * wrong) / jnp.maximum(jnp.sum(wrong), 1.0)
  return mean_correct, mean_wrong
