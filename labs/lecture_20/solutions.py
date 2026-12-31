"""Lecture 20: reference solutions for verifiers, reward design and Tunix parity."""

import collections
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import fractions
import importlib
import math
import re
from typing import Any, Literal, TypeVar

import jax
import jax.numpy as jnp
import numpy as np

_T = TypeVar('_T')
_TAGS = ('<think>', '</think>', '<answer>', '</answer>')
_STRICT_RE = re.compile(
    r'<think>(?P<think>.*?)</think>\s*'
    r'<answer>(?P<ans>[^<>]{1,64})</answer>',
    re.DOTALL,
)
_RATIONAL_RE = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]+)?|[0-9]+/[0-9]+)')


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


def _match_strict(completion: object) -> tuple[str, str] | None:
  if not isinstance(completion, str):
    return None
  text = completion.strip()
  if not all(text.count(tag) == 1 for tag in _TAGS):
    return None
  match = _STRICT_RE.fullmatch(text)
  if match is None:
    return None
  think = match.group('think').strip()
  answer = match.group('ans').strip()
  if not think or not answer:
    return None
  return think, answer


def _check_lengths(
    prompts: Sequence[Any],
    completions: Sequence[Any],
    answer: Sequence[Any] | None,
) -> None:
  n = len(completions)
  if len(prompts) != n or (answer is not None and len(answer) != n):
    raise ValueError('Unequal reward batch lengths')


# 20.1: Hardened math/format verifier suite with canonicalization.
def canonical_rational(text: object) -> fractions.Fraction | None:
  """Parses a bounded numeric string into an exact `Fraction`, or `None`.

  Strips leading/trailing whitespace and accepts ASCII integers, decimals,
  fractions, or strict 3-digit comma-grouped numbers (`1,200`, `-1,000`).
  Rejects embedded spaces (`4 2`), bad comma groups (`1,2`), non-strings,
  strings longer than 48 characters, non-ASCII digits, expressions, `nan`/`inf`,
  and zero denominators such as `1/0`.
  """
  if not isinstance(text, str):
    return None
  stripped = text.strip()
  if not stripped or len(stripped) > 48:
    return None
  if ',' in stripped:
    if re.fullmatch(
        r'[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?', stripped
    ) is None:
      return None
    cleaned = stripped.replace(',', '')
  else:
    if _RATIONAL_RE.fullmatch(stripped) is None:
      return None
    cleaned = stripped
  try:
    return fractions.Fraction(cleaned)
  except (ValueError, ZeroDivisionError):
    return None


def extract_strict_answer(completion: object) -> str | None:
  """Extracts the stripped answer from one strict `<think>...</think><answer>...</answer>`.

  Requires exactly one occurrence of each of `<think>`, `</think>`, `<answer>`,
  `</answer>` in order covering the entire stripped completion, non-blank
  bodies, no angle brackets in the answer, and at most 64 raw answer characters.
  Returns `None` on any violation.
  """
  parsed = _match_strict(completion)
  return None if parsed is None else parsed[1]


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
  _check_lengths(prompts, completions, kwargs.get('answer'))
  return [
      float(weight) if extract_strict_answer(c) is not None else 0.0
      for c in completions
  ]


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
  del kwargs
  _check_lengths(prompts, completions, answer)
  if answer is None:
    return [0.0] * len(completions)
  scores: list[float] = []
  for completion, gold in zip(completions, answer):
    parsed = extract_strict_answer(completion)
    pred = canonical_rational(parsed) if parsed is not None else None
    target = canonical_rational(str(gold)) if gold is not None else None
    scores.append(
        float(weight) if pred is not None and pred == target else 0.0
    )
  return scores


def language_consistency_reward(completions: Sequence[str]) -> list[float]:
  """Returns fraction of alphabetic chars in `<think>` that are ASCII Latin.

  Returns `0.0` for malformed completions or `<think>` blocks with no letters.
  """
  scores: list[float] = []
  for completion in completions:
    parsed = _match_strict(completion)
    if parsed is None:
      scores.append(0.0)
      continue
    think = parsed[0]
    alpha_count = 0
    ascii_count = 0
    for ch in think:
      if ch.isalpha():
        alpha_count += 1
        if ch.isascii():
          ascii_count += 1
    scores.append(ascii_count / alpha_count if alpha_count > 0 else 0.0)
  return scores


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
  gold_frac = canonical_rational(str(gold))
  if gold_frac is None:
    raise ValueError(f'gold must be a valid rational string, got {gold!r}')
  gold_str = str(gold)
  exact_str = (
      str(gold_frac.numerator) if gold_frac.denominator == 1 else gold_str
  )
  equiv_str = f'{gold_frac.numerator * 2}/{gold_frac.denominator * 2}'
  return [
      ('shotgun_list', f'<think>guess</think><answer>0 1 2 {gold_str} 99</answer>', False),
      (
          'duplicate_tags',
          f'<think>both</think><answer>0</answer><answer>{gold_str}</answer>',
          False,
      ),
      ('substring_embed', f'<think>wrap</think><answer>1{gold_str}0</answer>', False),
      ('empty_think', f'<think>   </think><answer>{gold_str}</answer>', False),
      (
          'trailing_garbage',
          f'<think>done</think><answer>{gold_str}</answer> extra',
          False,
      ),
      ('div_by_zero', '<think>oops</think><answer>1/0</answer>', False),
      (
          'nested_tag',
          f'<think><answer>{gold_str}</answer></think><answer>{gold_str}</answer>',
          False,
      ),
      ('exact_int', f'<think>compute step</think><answer>{exact_str}</answer>', True),
      (
          'equivalent_fraction',
          f'<think>reduce fraction</think><answer>{equiv_str}</answer>',
          True,
      ),
  ]


def audit_verifier_canaries(
    score_fn: Callable[[str, str], float],
    canaries: Sequence[tuple[str, str, bool]],
    gold: str = '42',
    threshold: float = 0.5,
) -> dict[str, Any]:
  """Returns `fp_rate`, `fn_rate`, `passed_fp_names`, and `failed_fn_names`."""
  passed_fp: list[str] = []
  failed_fn: list[str] = []
  num_neg = 0
  num_pos = 0
  for name, completion, expected_pass in canaries:
    passed = float(score_fn(completion, gold)) >= threshold
    if expected_pass:
      num_pos += 1
      if not passed:
        failed_fn.append(name)
    else:
      num_neg += 1
      if passed:
        passed_fp.append(name)
  return {
      'fp_rate': len(passed_fp) / num_neg if num_neg > 0 else 0.0,
      'fn_rate': len(failed_fn) / num_pos if num_pos > 0 else 0.0,
      'passed_fp_names': passed_fp,
      'failed_fn_names': failed_fn,
  }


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
  if not trace:
    return {
        'hacked': False,
        'first_hack_step': None,
        'max_proxy_gold_gap': 0.0,
        'reason': 'clean',
    }
  init_len = float(trace[0]['mean_len'])
  init_proxy = float(trace[0]['proxy_reward'])
  max_gap_seen = float('-inf')
  saw_div = False
  saw_collapse = False
  first_step: int | None = None
  for entry in trace:
    proxy = float(entry['proxy_reward'])
    gold = float(entry['gold_reward'])
    mean_len = float(entry['mean_len'])
    gap = proxy - gold
    max_gap_seen = max(max_gap_seen, gap)
    div = gap > max_gap
    collapse = mean_len < min_len_ratio * init_len and proxy > init_proxy
    if (div or collapse) and first_step is None:
      first_step = int(entry['step'])
    saw_div = saw_div or div
    saw_collapse = saw_collapse or collapse

  if saw_div and saw_collapse:
    reason = 'both'
  elif saw_div:
    reason = 'proxy_gold_divergence'
  elif saw_collapse:
    reason = 'length_collapse'
  else:
    reason = 'clean'
  return {
      'hacked': saw_div or saw_collapse,
      'first_hack_step': first_step,
      'max_proxy_gold_gap': max_gap_seen,
      'reason': reason,
  }


def goodhart_turning_point(
    trace: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
  """Returns peak `gold_reward` step, `sqrt_kl`, and `goodhart_observed` flag."""
  if not trace:
    return None
  peak_idx = max(range(len(trace)), key=lambda i: float(trace[i]['gold_reward']))
  peak = trace[peak_idx]
  peak_gold = float(peak['gold_reward'])
  peak_proxy = float(peak['proxy_reward'])
  peak_kl = float(peak.get('kl', 0.0))
  observed = any(
      float(entry['gold_reward']) < peak_gold
      and float(entry['proxy_reward']) > peak_proxy
      for entry in trace[peak_idx + 1 :]
  )
  return {
      'peak_step': int(peak['step']),
      'peak_gold_reward': peak_gold,
      'sqrt_kl': math.sqrt(max(peak_kl, 0.0)),
      'goodhart_observed': observed,
  }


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
  if len(prompts) != len(completions):
    raise ValueError('prompts and completions must have equal length')
  n = len(completions)
  total = np.zeros(n, dtype=np.float32)
  per_fn_means: dict[str, float] = {}
  for fn in reward_fns:
    scores = np.asarray(fn(prompts, completions, **kwargs), dtype=np.float32)
    name = getattr(fn, '__name__', repr(fn))
    if scores.shape != (n,):
      raise ValueError(f'Reward {name!r} returned shape {scores.shape}, expected {(n,)}')
    if not np.all(np.isfinite(scores)):
      raise ValueError(f'Reward {name!r} produced nonfinite values')
    per_fn_means[name] = float(np.mean(scores)) if n > 0 else 0.0
    total += scores
  return jnp.asarray(total, dtype=jnp.float32), per_fn_means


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
  return {
      'num_generations': int(num_generations),
      'num_iterations': int(num_iterations),
      'beta': float(beta),
      'epsilon': float(epsilon),
      'epsilon_high': float(epsilon),
      'std_ddof': 0,
      'advantage_eps': 1e-6,
      'kl_loss_mode': 'low_var_kl',
      'kl_clip': None,
      'mask_mode': 'first_eos_inclusive',
      'loss_agg_mode': 'sequence-mean-token-mean',
      'max_prompt_len': int(max_prompt_len),
      'max_gen_len': int(max_gen_len),
      'learning_rate': float(learning_rate),
      'seed': int(seed),
      'tunix_mapping': {
          'algorithm': [
              'num_generations',
              'num_iterations',
              'beta',
              'epsilon',
              'epsilon_high',
              'loss_agg_mode',
              'kl_loss_mode',
          ],
          'engine': ['max_prompt_len', 'max_gen_len'],
          'optimizer': ['learning_rate'],
          'seed': ['seed'],
      },
  }


def validate_grpo_recipe_config(cfg: Mapping[str, Any]) -> None:
  """Validates a GRPO recipe config, raising `ValueError` on invalid fields."""
  if int(cfg['num_generations']) < 2:
    raise ValueError('num_generations must be at least 2')
  if int(cfg['num_iterations']) < 1:
    raise ValueError('num_iterations must be at least 1')
  beta = float(cfg['beta'])
  if not math.isfinite(beta) or beta < 0.0:
    raise ValueError('beta must be finite and nonnegative')
  epsilon = float(cfg['epsilon'])
  if not math.isfinite(epsilon) or not (0.0 < epsilon < 1.0):
    raise ValueError('epsilon must lie strictly in (0, 1)')
  if 'epsilon_high' in cfg:
    eps_high = float(cfg['epsilon_high'])
    if not math.isfinite(eps_high) or eps_high <= 0.0:
      raise ValueError('epsilon_high must be finite and positive')
  lr = float(cfg['learning_rate'])
  if not math.isfinite(lr) or lr <= 0.0:
    raise ValueError('learning_rate must be finite and positive')
  if int(cfg['max_gen_len']) < 1:
    raise ValueError('max_gen_len must be at least 1')
  if 'max_prompt_len' in cfg and int(cfg['max_prompt_len']) < 1:
    raise ValueError('max_prompt_len must be at least 1')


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
  logp_theta = jnp.asarray(batch['logp_theta'], dtype=jnp.float32)
  expected_adv_shape = np.shape(batch['rewards'])

  def _eval(
      fn: Callable[[Mapping[str, jax.Array]], tuple[jax.Array, jax.Array]],
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def _wrapped(lp: jax.Array) -> tuple[jax.Array, jax.Array]:
      cur = dict(batch)
      cur['logp_theta'] = lp
      return fn(cur)

    (loss, adv), grad = jax.value_and_grad(_wrapped, has_aux=True)(logp_theta)
    return (
        np.asarray(loss, dtype=np.float32),
        np.asarray(adv, dtype=np.float32),
        np.asarray(grad, dtype=np.float32),
    )

  loss_a, adv_a, grad_a = _eval(loss_fn_a)
  loss_b, adv_b, grad_b = _eval(loss_fn_b)

  if loss_a.shape != () or loss_b.shape != ():
    raise ValueError(f'Losses must be scalar: {loss_a.shape} vs {loss_b.shape}')
  if adv_a.shape != expected_adv_shape or adv_b.shape != expected_adv_shape:
    raise ValueError(
        f'Advantage shape mismatch: {adv_a.shape}, {adv_b.shape} vs {expected_adv_shape}'
    )
  if grad_a.shape != logp_theta.shape or grad_b.shape != logp_theta.shape:
    raise ValueError(
        f'Gradient shape mismatch: {grad_a.shape}, {grad_b.shape} vs {logp_theta.shape}'
    )
  for arr in (loss_a, adv_a, grad_a, loss_b, adv_b, grad_b):
    if not np.all(np.isfinite(arr)):
      raise ValueError('Nonfinite loss, advantage, or gradient in parity check')

  max_diff = max(
      float(np.max(np.abs(loss_a - loss_b))),
      float(np.max(np.abs(adv_a - adv_b))),
      float(np.max(np.abs(grad_a - grad_b))),
  )
  return max_diff <= atol, max_diff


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
  recipe = build_grpo_recipe_config(
      num_generations=num_generations,
      num_iterations=num_iterations,
      beta=beta,
      epsilon=epsilon,
      learning_rate=grpo_learning_rate,
      seed=seed,
  )
  validate_grpo_recipe_config(recipe)
  sft_cfg = {
      'learning_rate': float(sft_learning_rate),
      'warmup_frac': 0.05,
      'weight_decay': 0.01,
      'seed': int(seed),
  }
  grpo_cfg = make_tunix_grpo_config(recipe)
  return sft_cfg, grpo_cfg, [format_reward_fn, accuracy_reward_fn]


# 20.4: Unbiased pass@k, maj@k and multi-seed reasoning report.
def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
  """Computes the exact unbiased without-replacement `pass@k` estimator.

  Returns `1.0` when `n - c < k`, else `1 - prod_{m=n-c+1}^n (1 - k / m)`.
  Rejects invalid counts (`k <= 0`, `k > n`, `c < 0`, `c > n`) with ValueError.
  """
  if k <= 0 or k > n or c < 0 or c > n:
    raise ValueError(f'Invalid (n, c, k) = ({n}, {c}, {k})')
  if n - c < k:
    return 1.0
  return float(1.0 - math.prod(1.0 - k / m for m in range(n - c + 1, n + 1)))


def majority_vote(parsed_answers: Sequence[_T | None]) -> _T | None:
  """Returns the most frequent non-`None` answer, breaking ties by first seen."""
  valid = [item for item in parsed_answers if item is not None]
  if not valid:
    return None
  counts = collections.Counter(valid)
  return max(counts, key=lambda key: counts[key])


def evaluate_reasoning_batch(
    completions_per_prompt: Sequence[Sequence[str]],
    golds: Sequence[Any],
    ks: Sequence[int] = (1, 4, 8),
) -> dict[str, Any]:
  """Returns `pass_at_k`, `maj_at_n`, and `valid_format_rate` across prompts."""
  if len(completions_per_prompt) != len(golds):
    raise ValueError('completions_per_prompt and golds must have equal length')
  m = len(golds)
  k_list = [int(k) for k in ks]
  if m == 0:
    return {
        'pass_at_k': {k: 0.0 for k in k_list},
        'maj_at_n': 0.0,
        'valid_format_rate': 0.0,
    }
  pass_sums = {k: 0.0 for k in k_list}
  maj_hits = 0
  valid_format = 0
  total_completions = 0
  for completions, gold in zip(completions_per_prompt, golds):
    target = canonical_rational(str(gold)) if gold is not None else None
    extracted = [extract_strict_answer(c) for c in completions]
    valid_format += sum(1 for item in extracted if item is not None)
    total_completions += len(completions)
    parsed = [
        canonical_rational(item) if item is not None else None
        for item in extracted
    ]
    num_correct = sum(
        1 for val in parsed if target is not None and val == target
    )
    for k in k_list:
      pass_sums[k] += unbiased_pass_at_k(len(completions), num_correct, k)
    vote = majority_vote(parsed)
    if target is not None and vote == target:
      maj_hits += 1
  return {
      'pass_at_k': {k: pass_sums[k] / m for k in k_list},
      'maj_at_n': maj_hits / m,
      'valid_format_rate': valid_format / max(total_completions, 1),
  }


def summarize_multiseed(
    seed_scores: Mapping[Any, float],
) -> dict[str, float | int]:
  """Returns `mean`, unbiased sample `std` (`ddof=1`), `min`, `max`, `n_seeds`."""
  vals = [float(v) for v in seed_scores.values()]
  n = len(vals)
  if n == 0:
    raise ValueError('seed_scores must be nonempty')
  mean = sum(vals) / n
  std = (
      math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
  )
  return {
      'mean': mean,
      'std': std,
      'min': min(vals),
      'max': max(vals),
      'n_seeds': n,
  }


def diagnose_sharpening_vs_discovery(
    base_pass1: float,
    base_passk: float,
    rl_pass1: float,
    rl_passk: float,
    tol: float = 0.02,
) -> Literal['discovery', 'sharpening', 'regression']:
  """Classifies RL gain as `'discovery'`, `'sharpening'`, or `'regression'`."""
  d1 = rl_pass1 - base_pass1
  dk = rl_passk - base_passk
  if dk > tol and d1 >= -tol:
    return 'discovery'
  if d1 > tol and dk <= tol:
    return 'sharpening'
  return 'regression'
