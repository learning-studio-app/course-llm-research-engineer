"""Lecture 24: starter exercises for evaluation and reproducible capstones."""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
from typing import Any, Literal, TypeVar

import jax

Verdict = Literal['confirmed', 'did_not_replicate', 'inconclusive']
_State = TypeVar('_State')


@dataclasses.dataclass(frozen=True)
class RunConfig:
  """Immutable example experiment configuration (pass via dataclasses.asdict)."""

  track: str
  seed: int
  n_layers: int
  d_model: int
  use_mla: bool = False
  lr: float = 3e-4


def classify_mla_noninferiority(
    gqa_bytes: float,
    mla_bytes: float,
    ci_low: float,
    ci_high: float,
    min_compression: float = 3.0,
    max_loss_delta: float = 0.02,
) -> Verdict:
  """Separate joint decision rule for the MLA vs GQA noninferiority claim.

  Args:
    gqa_bytes: Baseline GQA KV-cache bytes per token.
    mla_bytes: MLA KV-cache bytes per token.
    ci_low: Lower bound of paired CI for (loss_MLA - loss_GQA) in nats.
    ci_high: Upper bound of paired CI for (loss_MLA - loss_GQA) in nats.
    min_compression: Required minimum gqa_bytes / mla_bytes ratio.
    max_loss_delta: Maximum allowed loss degradation in nats.
  """
  if gqa_bytes <= 0.0 or mla_bytes <= 0.0:
    raise ValueError('KV byte counts must be positive')
  if not (math.isfinite(ci_low) and math.isfinite(ci_high)) or ci_low > ci_high:
    raise ValueError('Expected finite interval with ci_low <= ci_high')
  ratio = gqa_bytes / mla_bytes
  if ratio >= min_compression and ci_high <= max_loss_delta:
    return 'confirmed'
  if ratio < min_compression or ci_low > max_loss_delta:
    return 'did_not_replicate'
  return 'inconclusive'


# ---------------------------------------------------------------------------
# 24.1: Contamination auditor, unbiased pass@k and paired bootstrap.
# ---------------------------------------------------------------------------
def normalize_text(text: str) -> str:
  """Lowercases text, replaces punctuation with spaces, collapses whitespace."""
  raise NotImplementedError('normalize_text')


def ngram_contamination_flags(
    eval_texts: Sequence[str], train_texts: Sequence[str], n: int = 13
) -> list[bool]:
  """Flags each eval item sharing a normalized word n-gram with train_texts.

  For an evaluation item shorter than n normalized words, checks exact
  normalized match against train_texts. Reject n < 1 with ValueError.
  """
  raise NotImplementedError('ngram_contamination_flags')


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
  """Returns unbiased pass@k = 1 - C(n - c, k) / C(n, k) without overflow.

  Return 1.0 whenever n - c < k. Reject k < 1, k > n, c < 0, or c > n with
  ValueError.
  """
  raise NotImplementedError('unbiased_pass_at_k')


def paired_bootstrap_ci(
    scores_a: jax.typing.ArrayLike,
    scores_b: jax.typing.ArrayLike,
    key: jax.Array,
    num_resamples: int = 2000,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
  """Returns (mean_diff, ci_low, ci_high) for b - a using shared indices."""
  raise NotImplementedError('paired_bootstrap_ci')


def split_clean_scores(
    scores: Sequence[float], is_contaminated: Sequence[bool]
) -> tuple[float | None, float | None, float | None, float]:
  """Returns (all_mean, clean_mean, contaminated_mean, contaminated_frac).

  Report None for the mean of any empty slice.
  """
  raise NotImplementedError('split_clean_scores')


def minhash_jaccard_flag(
    tokens_a: Sequence[str],
    tokens_b: Sequence[str],
    threshold: float = 0.8,
    num_perm: int = 128,
    seed: int = 0,
) -> tuple[bool, float]:
  """After-class stretch: returns (is_flagged, estimated_jaccard)."""
  raise NotImplementedError('minhash_jaccard_flag')


# ---------------------------------------------------------------------------
# 24.2: Experiment spec and multi-seed 6*N*D compute budgeter.
# ---------------------------------------------------------------------------
def training_run_flops(
    n_active: float,
    n_tokens: float,
    n_layers: int = 0,
    d_model: int = 0,
    seq_len: int = 0,
) -> float:
  """Returns 6 * n_active * n_tokens + 12 * n_layers * d_model * seq_len * D."""
  raise NotImplementedError('training_run_flops')


def chinchilla_config(
    flop_budget: float, tokens_per_param: float = 20.0
) -> tuple[float, float]:
  """Solves 6 * N * (r * N) = flop_budget for (n_params, n_tokens)."""
  raise NotImplementedError('chinchilla_config')


def campaign_budget(
    runs: Sequence[float],
    n_seeds: int,
    n_sweep_runs: int,
    reserve_frac: float,
    n_chips: int,
    peak_flops: float,
    mfu: float,
    dollar_per_chip_hr: float,
) -> dict[str, float]:
  """Returns nominal_flops, total_flops, wall_hours, chip_hours, total_cost_usd."""
  raise NotImplementedError('campaign_budget')


def check_isoflop_fairness(
    baseline_flops: float, method_flops: float, tol: float = 0.05
) -> tuple[bool, float]:
  """Returns (rel_diff <= tol, rel_diff) for positive baseline_flops."""
  raise NotImplementedError('check_isoflop_fairness')


def estimate_moe_vs_dense_parity(
    dense_params: int,
    moe_total_params: int,
    moe_active_params: int,
    bytes_per_elem: int = 2,
) -> dict[str, int | float]:
  """After-class stretch: compares active compute and weight memory ratios."""
  raise NotImplementedError('estimate_moe_vs_dense_parity')


# ---------------------------------------------------------------------------
# 24.3: Multi-seed configurations, step keys and ablation summaries.
# ---------------------------------------------------------------------------
def config_hash(cfg_dict: Mapping[str, Any]) -> str:
  """Returns the first 12 hex chars of SHA-256 over canonical compact JSON."""
  raise NotImplementedError('config_hash')


def deterministic_step_keys(
    seed: int, step: int, n_keys: int = 2
) -> jax.Array:
  """Folds step into jax.random.key(seed) and splits into n_keys streams."""
  raise NotImplementedError('deterministic_step_keys')


def expand_ablation_matrix(
    base_cfg: Mapping[str, Any],
    overrides_by_name: Mapping[str, Mapping[str, Any]],
    seeds: Sequence[int],
) -> list[tuple[str, dict[str, Any], str]]:
  """Returns list of (run_name, cfg, run_hash) for baseline and overrides.

  Uses f'{name}_s{seed}' for run_name, inserts 'seed' into a fresh config dict
  before hashing, and never mutates base_cfg. Rejects a duplicate 'baseline'
  key in overrides_by_name with ValueError.
  """
  raise NotImplementedError('expand_ablation_matrix')


def is_single_variable_ablation(
    base_cfg: Mapping[str, Any], abl_cfg: Mapping[str, Any]
) -> bool:
  """Returns True iff exactly one non-'seed' key differs between configs."""
  raise NotImplementedError('is_single_variable_ablation')


def aggregate_seeds(
    values: Sequence[float],
) -> tuple[float, float, float, float, float]:
  """Returns (mean, sample_std, se, vmin, vmax) with ddof=1 (len >= 2)."""
  raise NotImplementedError('aggregate_seeds')


def verify_resume_parity(
    init_state: _State,
    step_fn: Callable[[_State, int, jax.Array], _State],
    seed: int,
    split_step: int,
    total_steps: int,
    n_keys: int = 2,
    atol: float = 1e-6,
) -> tuple[bool, float]:
  """After-class stretch: compares split-and-restored vs uninterrupted run."""
  raise NotImplementedError('verify_resume_parity')


# ---------------------------------------------------------------------------
# 24.4: Report artifact generator and discrepancy verdict audit.
# ---------------------------------------------------------------------------
def classify_claim_verdict(
    ci_low: float,
    ci_high: float,
    higher_is_better: bool = True,
    min_effect: float = 0.0,
) -> Verdict:
  """Classifies a superiority CI into confirmed / did_not_replicate / inconclusive.

  When higher_is_better is False, flips (ci_low, ci_high) to
  (-ci_high, -ci_low) first. Returns 'confirmed' if ci_low > min_effect,
  'did_not_replicate' if ci_high < 0.0, and 'inconclusive' otherwise.
  """
  raise NotImplementedError('classify_claim_verdict')


def format_results_summary(
    grouped_metrics: Mapping[str, Sequence[float]],
) -> str:
  """Formats a Markdown table with config, seeds, mean +/- std, SE, [min, max]."""
  raise NotImplementedError('format_results_summary')


def compute_cost_report(
    final_runs: Sequence[Mapping[str, float]],
    debug_runs: Sequence[Mapping[str, float]],
) -> dict[str, float]:
  """Reports final, debug, and total chip-hours, FLOPs, and cost_usd separately."""
  raise NotImplementedError('compute_cost_report')


def render_capstone_report_md(
    meta: Mapping[str, Any],
    results_md: str,
    verdict: str,
    cost_md: str,
    discrepancies: Sequence[str],
) -> str:
  """Renders the six-section capstone Markdown report with config_hash & git_sha."""
  raise NotImplementedError('render_capstone_report_md')


def build_error_taxonomy_counts(labels: Sequence[str]) -> dict[str, int]:
  """After-class stretch: counts stripped error labels sorted by (-count, name)."""
  raise NotImplementedError('build_error_taxonomy_counts')
