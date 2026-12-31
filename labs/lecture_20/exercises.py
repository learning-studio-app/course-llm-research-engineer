"""Lecture 20: starter exercises for verifiers, reward design and Tunix parity."""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import fractions
import importlib
from typing import Any, Literal, TypeVar

import jax
import jax.numpy as jnp

_T = TypeVar('_T')


@dataclasses.dataclass(frozen=True)
class GRPOConfig:
  """Portable Tunix-compatible GRPO algorithm configuration.

  Attributes:
    num_generations: Completions sampled per prompt (`G >= 2`).
    num_iterations: Inner gradient update epochs per rollout batch (`mu >= 1`).
    beta: Weight on the per-token KL penalty (`beta >= 0`).
    epsilon: Lower (and default symmetric) PPO clipping margin (`0 < eps < 1`).
    epsilon_high: Upper PPO clipping margin for clip-higher (`eps_high > 0`).
    loss_agg_mode: Token/sequence reduction mode name.
    kl_loss_mode: KL penalty mode name (e.g. `'low_var_kl'` for `k3`).
  """

  num_generations: int = 8
  num_iterations: int = 2
  beta: float = 0.04
  epsilon: float = 0.2
  epsilon_high: float = 0.2
  loss_agg_mode: str = 'sequence-mean-token-mean'
  kl_loss_mode: str = 'low_var_kl'


def load_tunix_grpo_module() -> Any | None:
  """Lazily imports `tunix.rl.grpo.grpo_learner` if installed, else `None`."""
  try:
    return importlib.import_module('tunix.rl.grpo.grpo_learner')
  except ImportError:
    return None


def make_tunix_grpo_config(cfg: Mapping[str, Any]) -> Any:
  """Builds a Tunix `GRPOConfig` when available, else the portable dataclass."""
  kwargs = {
      'num_generations': int(cfg['num_generations']),
      'num_iterations': int(cfg['num_iterations']),
      'beta': float(cfg['beta']),
      'epsilon': float(cfg['epsilon']),
      'epsilon_high': float(cfg.get('epsilon_high', cfg['epsilon'])),
      'loss_agg_mode': str(
          cfg.get('loss_agg_mode', 'sequence-mean-token-mean')
      ),
      'kl_loss_mode': str(cfg.get('kl_loss_mode', 'low_var_kl')),
  }
  module = load_tunix_grpo_module()
  if module is not None:
    return module.GRPOConfig(**kwargs)
  return GRPOConfig(**kwargs)


def buggy_substring_verifier(completion: str, gold: str | int) -> float:
  """Deliberately weak control verifier vulnerable to tag/substring hacks."""
  return 0.8 * float('<answer>' in completion) + 0.2 * float(
      str(gold) in completion
  )


def grpo_loss_and_advantages(
    batch: Mapping[str, jax.Array],
    clip_eps: float = 0.2,
    beta: float = 0.04,
    eps: float = 1e-6,
) -> tuple[jax.Array, jax.Array]:
  """Vectorized pure-JAX GRPO reference matching Lecture 19 (`ddof=0`, `k3`).

  Expects `batch` keys `logp_theta`, `logp_old`, `logp_ref`, `mask` (`[B, G, T]`)
  and `rewards` (`[B, G]`). Returns `(scalar_loss, advantages[B, G])`.
  """
  rewards = jnp.asarray(batch['rewards'], dtype=jnp.float32)
  centered = rewards - jnp.mean(rewards, axis=-1, keepdims=True)
  std = jnp.std(rewards, axis=-1, keepdims=True, ddof=0)
  tied = jnp.max(rewards, axis=-1, keepdims=True) == jnp.min(
      rewards, axis=-1, keepdims=True
  )
  adv = jax.lax.stop_gradient(jnp.where(tied, 0.0, centered / (std + eps)))

  lp_t = jnp.asarray(batch['logp_theta'], dtype=jnp.float32)
  lp_o = jax.lax.stop_gradient(jnp.asarray(batch['logp_old'], dtype=jnp.float32))
  lp_r = jax.lax.stop_gradient(jnp.asarray(batch['logp_ref'], dtype=jnp.float32))
  mask = jnp.asarray(batch['mask'], dtype=jnp.float32)

  ratio = jnp.exp(lp_t - lp_o)
  raw = ratio * adv[..., None]
  clipped = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv[..., None]
  u = lp_r - lp_t
  kl = jnp.expm1(u) - u
  per_tok = -jnp.minimum(raw, clipped) + beta * kl
  lengths = jnp.maximum(jnp.sum(mask, axis=-1), 1.0)
  loss = jnp.mean(jnp.sum(per_tok * mask, axis=-1) / lengths)
  return loss, adv


# 20.1: Hardened math/format verifier suite with canonicalization.
def canonical_rational(text: object) -> fractions.Fraction | None:
  """Parses a bounded numeric string into an exact `Fraction`, or `None`.

  Strips leading/trailing whitespace and accepts ASCII integers, decimals,
  fractions, or strict 3-digit comma-grouped numbers (`1,200`, `-1,000`).
  Rejects embedded spaces (`4 2`), bad comma groups (`1,2`), non-strings,
  strings longer than 48 characters, non-ASCII digits, expressions (never call
  `eval`), `nan`/`inf`, and zero denominators such as `1/0`.
  """
  raise NotImplementedError('canonical_rational')


def extract_strict_answer(completion: object) -> str | None:
  """Extracts the stripped answer from one strict `<think>...</think><answer>...</answer>`.

  Requires exactly one occurrence of each of `<think>`, `</think>`, `<answer>`,
  `</answer>` in order covering the entire stripped completion, non-blank
  bodies, no angle brackets in the answer, and at most 64 raw answer characters.
  Returns `None` on any violation.
  """
  raise NotImplementedError('extract_strict_answer')


def format_reward_fn(
    prompts: Sequence[str],
    completions: Sequence[str],
    weight: float = 0.1,
    **kwargs: Any,
) -> list[float]:
  """Returns `weight` per completion matching `extract_strict_answer`, else `0.0`.

  Raises `ValueError` if `prompts`, `completions`, or optional `kwargs['answer']`
  have unequal lengths.
  """
  raise NotImplementedError('format_reward_fn')


def accuracy_reward_fn(
    prompts: Sequence[str],
    completions: Sequence[str],
    answer: Sequence[Any] | None = None,
    weight: float = 1.0,
    **kwargs: Any,
) -> list[float]:
  """Returns `weight` iff extracted answer and gold parse to equal `Fraction`s.

  Raises `ValueError` on unequal batch lengths. Returns all zeros when
  `answer is None`.
  """
  raise NotImplementedError('accuracy_reward_fn')


def language_consistency_reward(completions: Sequence[str]) -> list[float]:
  """Returns fraction of alphabetic chars in `<think>` that are ASCII Latin.

  Returns `0.0` for malformed completions or `<think>` blocks with no letters.
  """
  raise NotImplementedError('language_consistency_reward')


# 20.2: Red-teaming a buggy verifier and auditing a hacked GRPO trace.
def build_adversarial_canaries(
    gold: str = '42',
) -> list[tuple[str, str, bool]]:
  """Returns `(name, completion, expected_pass)` exploit and control canaries.

  Includes at least 6 exploits (`shotgun_list`, `duplicate_tags`,
  `substring_embed`, `empty_think`, `trailing_garbage`, `div_by_zero`) with
  `expected_pass=False` and 2 valid controls (`exact_int`,
  `equivalent_fraction`) with `expected_pass=True`.
  """
  raise NotImplementedError('build_adversarial_canaries')


def audit_verifier_canaries(
    score_fn: Callable[[str, str], float],
    canaries: Sequence[tuple[str, str, bool]],
    gold: str = '42',
    threshold: float = 0.5,
) -> dict[str, Any]:
  """Returns `fp_rate`, `fn_rate`, `passed_fp_names`, and `failed_fn_names`."""
  raise NotImplementedError('audit_verifier_canaries')


def detect_reward_hacking(
    trace: Sequence[Mapping[str, Any]],
    max_gap: float = 0.15,
    min_len_ratio: float = 0.4,
) -> dict[str, Any]:
  """Detects proxy-gold divergence and length collapse in a trace.

  Each trace item contains `step`, `proxy_reward`, `gold_reward`, and
  `mean_len`. Returns `hacked`, `first_hack_step`, `max_proxy_gold_gap`, and
  `reason` (`'proxy_gold_divergence'`, `'length_collapse'`, `'both'`, or
  `'clean'`).
  """
  raise NotImplementedError('detect_reward_hacking')


def goodhart_turning_point(
    trace: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
  """Returns peak `gold_reward` step, `sqrt_kl`, and `goodhart_observed` flag."""
  raise NotImplementedError('goodhart_turning_point')


# 20.3: GRPO recipe mapping and fixed-batch parity.
def compose_reward_fns(
    reward_fns: Sequence[Callable[..., Sequence[float]]],
    prompts: Sequence[str],
    completions: Sequence[str],
    **kwargs: Any,
) -> tuple[jax.Array, dict[str, float]]:
  """Sums Tunix-signature reward functions and logs per-function means.

  Rejects mismatched lengths or nonfinite scores with `ValueError`. Returns
  `(total_rewards[N], per_fn_means)`.
  """
  raise NotImplementedError('compose_reward_fns')


def build_grpo_recipe_config(
    num_generations: int = 8,
    num_iterations: int = 2,
    beta: float = 0.04,
    epsilon: float = 0.2,
    max_prompt_len: int = 256,
    max_gen_len: int = 512,
    learning_rate: float = 1e-5,
    seed: int = 0,
) -> dict[str, Any]:
  """Returns a JSON-serializable shared recipe config with `tunix_mapping`."""
  raise NotImplementedError('build_grpo_recipe_config')


def validate_grpo_recipe_config(cfg: Mapping[str, Any]) -> None:
  """Validates a GRPO recipe config, raising `ValueError` on invalid fields."""
  raise NotImplementedError('validate_grpo_recipe_config')


def check_grpo_parity(
    loss_fn_a: Callable[[Mapping[str, jax.Array]], tuple[jax.Array, jax.Array]],
    loss_fn_b: Callable[[Mapping[str, jax.Array]], tuple[jax.Array, jax.Array]],
    batch: Mapping[str, jax.Array],
    atol: float = 1e-5,
) -> tuple[bool, float]:
  """Compares scalar loss, `[B, G]` advantages, and `logp_theta` gradients.

  Returns `(is_close, max_abs_diff)`. Rejects shape mismatches or nonfinite
  outputs with `ValueError`.
  """
  raise NotImplementedError('check_grpo_parity')


def export_tunix_reward_registry(
    num_generations: int = 8,
    num_iterations: int = 2,
    beta: float = 0.04,
    epsilon: float = 0.2,
    sft_learning_rate: float = 2e-5,
    grpo_learning_rate: float = 1e-5,
    seed: int = 0,
) -> tuple[dict[str, Any], Any, list[Callable[..., list[float]]]]:
  """Returns `(sft_cfg, grpo_cfg, reward_fns)` for an external RL engine."""
  raise NotImplementedError('export_tunix_reward_registry')


# 20.4: Unbiased pass@k, maj@k and multi-seed reasoning report.
def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
  """Computes the exact unbiased without-replacement `pass@k` estimator.

  Returns `1.0` when `n - c < k`, else `1 - prod_{m=n-c+1}^n (1 - k / m)`.
  Rejects invalid counts (`k <= 0`, `k > n`, `c < 0`, `c > n`) with ValueError.
  """
  raise NotImplementedError('unbiased_pass_at_k')


def majority_vote(parsed_answers: Sequence[_T | None]) -> _T | None:
  """Returns the most frequent non-`None` answer, breaking ties by first seen."""
  raise NotImplementedError('majority_vote')


def evaluate_reasoning_batch(
    completions_per_prompt: Sequence[Sequence[str]],
    golds: Sequence[Any],
    ks: Sequence[int] = (1, 4, 8),
) -> dict[str, Any]:
  """Returns `pass_at_k`, `maj_at_n`, and `valid_format_rate` across prompts."""
  raise NotImplementedError('evaluate_reasoning_batch')


def summarize_multiseed(
    seed_scores: Mapping[Any, float],
) -> dict[str, float | int]:
  """Returns `mean`, unbiased sample `std` (`ddof=1`), `min`, `max`, `n_seeds`."""
  raise NotImplementedError('summarize_multiseed')


def diagnose_sharpening_vs_discovery(
    base_pass1: float,
    base_passk: float,
    rl_pass1: float,
    rl_passk: float,
    tol: float = 0.02,
) -> Literal['discovery', 'sharpening', 'regression']:
  """Classifies RL gain as `'discovery'`, `'sharpening'`, or `'regression'`."""
  raise NotImplementedError('diagnose_sharpening_vs_discovery')
