"""Lecture 19: starter exercises for REINFORCE, PPO and GRPO."""

from collections.abc import Callable, Mapping
import functools
from typing import Any, TypeVar

import jax
import optax

_Tree = TypeVar('_Tree')


# 19.1: REINFORCE and RLOO baseline estimator.
def exact_bandit_grad(
    logits: jax.typing.ArrayLike,
    action_rewards: jax.typing.ArrayLike,
) -> jax.Array:
  """Returns `grad_logits sum_a softmax(logits)_a * action_rewards_a`."""
  raise NotImplementedError('exact_bandit_grad')


def rloo_advantages(rewards: jax.typing.ArrayLike) -> jax.Array:
  """Returns unbiased leave-one-out advantages `[B, G]` (`G >= 2`).

  Computes `b_i = (sum(r) - r_i) / (G - 1)` along the last axis and wraps
  `rewards - b_i` in `jax.lax.stop_gradient`. Reject `G < 2` with ValueError.
  """
  raise NotImplementedError('rloo_advantages')


def reinforce_surrogate(
    logprobs: jax.typing.ArrayLike,
    advantages: jax.typing.ArrayLike,
) -> jax.Array:
  """Returns `-mean(stop_gradient(advantages) * logprobs)` in float32."""
  raise NotImplementedError('reinforce_surrogate')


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
  raise NotImplementedError('estimate_grad_variance')


def verify_baseline_unbiased(
    key: jax.Array,
    logits: jax.typing.ArrayLike,
    action_rewards: jax.typing.ArrayLike,
    group_size: int = 8,
    num_trials: int = 1000,
    shift: float = 1000.0,
) -> dict[str, float]:
  """Compares RLOO and raw REINFORCE gradient variance under a reward shift."""
  raise NotImplementedError('verify_baseline_unbiased')


# 19.2: PPO clipped surrogate and clip-fraction telemetry.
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
  raise NotImplementedError('ppo_clipped_surrogate')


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
  raise NotImplementedError('ppo_memory_bill_bytes')


def verify_clip_zero_grad(clip_eps: float = 0.2) -> bool:
  """Returns True iff PPO-Clip zeroes only the two over-optimistic branches."""
  raise NotImplementedError('verify_clip_zero_grad')


# 19.3: GRPO group advantages, k3 KL and clipped loss.
def grpo_advantages(
    rewards: jax.typing.ArrayLike, eps: float = 1e-6
) -> jax.Array:
  """Returns group-standardized `[B, G]` advantages using `ddof=0`.

  All-equal rows return exact zeros. Wrapped in `jax.lax.stop_gradient`.
  """
  raise NotImplementedError('grpo_advantages')


def schulman_k3_kl(
    logp_theta: jax.typing.ArrayLike,
    logp_ref: jax.typing.ArrayLike,
) -> jax.Array:
  """Computes unclipped `expm1(u) - u` for `u = stop_gradient(logp_ref) - logp_theta`."""
  raise NotImplementedError('schulman_k3_kl')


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
  raise NotImplementedError('grpo_loss')


def verify_k3_unbiased_mc(
    key: jax.Array,
    probs_theta: jax.typing.ArrayLike,
    probs_ref: jax.typing.ArrayLike,
    num_samples: int = 50000,
) -> dict[str, float]:
  """Estimates Monte Carlo mean, std, and standard error for `k3` vs `k1`."""
  raise NotImplementedError('verify_k3_unbiased_mc')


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
  raise NotImplementedError('sample_group_rollouts')


def token_entropy(
    logits: jax.typing.ArrayLike,
    mask: jax.typing.ArrayLike,
) -> jax.Array:
  """Returns mean Shannon entropy `-sum_v p_v log p_v` over active tokens."""
  raise NotImplementedError('token_entropy')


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
  raise NotImplementedError('grpo_inner_updates')


def filter_zero_variance_groups(
    rewards: jax.typing.ArrayLike, eps: float = 1e-6
) -> tuple[jax.Array, jax.Array]:
  """Returns `(keep_mask[B], kept_count)` for rows with `std > eps`."""
  raise NotImplementedError('filter_zero_variance_groups')


def asymmetric_ppo_surrogate(
    logp_theta: jax.typing.ArrayLike,
    logp_old: jax.typing.ArrayLike,
    advantages: jax.typing.ArrayLike,
    mask: jax.typing.ArrayLike,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Computes masked PPO surrogate with clip-higher bounds `[1-eps_low, 1+eps_high]`."""
  raise NotImplementedError('asymmetric_ppo_surrogate')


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
  raise NotImplementedError('dr_grpo_loss')


def length_by_correctness(
    gen_mask: jax.typing.ArrayLike,
    rewards: jax.typing.ArrayLike,
    threshold: float = 0.5,
) -> tuple[jax.Array, jax.Array]:
  """Returns `(mean_len_correct, mean_len_wrong)` across `[B, G]` rollouts."""
  raise NotImplementedError('length_by_correctness')
