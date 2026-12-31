"""Lecture 24: reference solutions for evaluation and reproducible capstones."""

import collections
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import hashlib
import io
import json
import math
import re
from typing import Any, Literal, TypeVar

import jax
import jax.numpy as jnp
import numpy as np

Verdict = Literal['confirmed', 'did_not_replicate', 'inconclusive']
_State = TypeVar('_State')
_MISSING = object()
_PUNCT_RE = re.compile(r'[^\w\s]|_')
_MINHASH_PRIME = (1 << 31) - 1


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
  """Separate joint decision rule for the MLA vs GQA noninferiority claim."""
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
  cleaned = _PUNCT_RE.sub(' ', text.lower())
  return ' '.join(cleaned.split())


def ngram_contamination_flags(
    eval_texts: Sequence[str], train_texts: Sequence[str], n: int = 13
) -> list[bool]:
  """Flags each eval item sharing a normalized word n-gram with train_texts."""
  if n < 1:
    raise ValueError('n must be at least 1')
  train_exact: set[str] = set()
  train_ngrams: set[tuple[str, ...]] = set()
  for text in train_texts:
    norm = normalize_text(text)
    train_exact.add(norm)
    words = norm.split()
    for i in range(len(words) - n + 1):
      train_ngrams.add(tuple(words[i : i + n]))

  flags: list[bool] = []
  for text in eval_texts:
    norm = normalize_text(text)
    words = norm.split()
    if len(words) < n:
      flags.append(norm in train_exact)
    else:
      flags.append(
          any(tuple(words[i : i + n]) in train_ngrams for i in range(len(words) - n + 1))
      )
  return flags


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
  """Returns unbiased pass@k = 1 - C(n - c, k) / C(n, k) without overflow."""
  if k < 1 or k > n or c < 0 or c > n:
    raise ValueError(f'Invalid (n={n}, c={c}, k={k})')
  if n - c < k:
    return 1.0
  return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def paired_bootstrap_ci(
    scores_a: jax.typing.ArrayLike,
    scores_b: jax.typing.ArrayLike,
    key: jax.Array,
    num_resamples: int = 2000,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
  """Returns (mean_diff, ci_low, ci_high) for b - a using shared indices."""
  a = jnp.asarray(scores_a, dtype=jnp.float32)
  b = jnp.asarray(scores_b, dtype=jnp.float32)
  if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape or a.shape[0] < 1:
    raise ValueError('scores_a and scores_b must be nonempty matching 1D arrays')
  if num_resamples < 1 or not 0.0 < alpha < 1.0:
    raise ValueError('num_resamples must be >= 1 and alpha in (0, 1)')
  diffs = b - a
  mean_diff = float(jnp.mean(diffs))
  m = a.shape[0]
  idx = jax.random.randint(key, (num_resamples, m), 0, m)
  boot_means = jnp.mean(diffs[idx], axis=1)
  ci_low = float(jnp.quantile(boot_means, alpha / 2.0))
  ci_high = float(jnp.quantile(boot_means, 1.0 - alpha / 2.0))
  return mean_diff, ci_low, ci_high


def split_clean_scores(
    scores: Sequence[float], is_contaminated: Sequence[bool]
) -> tuple[float | None, float | None, float | None, float]:
  """Returns (all_mean, clean_mean, contaminated_mean, contaminated_frac)."""
  if len(scores) != len(is_contaminated):
    raise ValueError('scores and is_contaminated must have equal length')
  if not scores:
    return None, None, None, 0.0
  vals = [float(s) for s in scores]
  clean = [v for v, flag in zip(vals, is_contaminated) if not flag]
  contam = [v for v, flag in zip(vals, is_contaminated) if flag]
  return (
      sum(vals) / len(vals),
      sum(clean) / len(clean) if clean else None,
      sum(contam) / len(contam) if contam else None,
      len(contam) / len(vals),
  )


def minhash_jaccard_flag(
    tokens_a: Sequence[str],
    tokens_b: Sequence[str],
    threshold: float = 0.8,
    num_perm: int = 128,
    seed: int = 0,
) -> tuple[bool, float]:
  """After-class stretch: returns (is_flagged, estimated_jaccard)."""
  if not 0.0 <= threshold <= 1.0 or num_perm < 1:
    raise ValueError('threshold must be in [0, 1] and num_perm >= 1')
  set_a = set(tokens_a)
  set_b = set(tokens_b)
  if not set_a and not set_b:
    return 1.0 >= threshold, 1.0
  if not set_a or not set_b:
    return 0.0 >= threshold, 0.0

  rng = np.random.default_rng(seed)
  a = rng.integers(1, _MINHASH_PRIME, size=(1, num_perm), dtype=np.int64)
  b = rng.integers(0, _MINHASH_PRIME, size=(1, num_perm), dtype=np.int64)

  def _signature(items: set[str]) -> np.ndarray:
    hashed = np.array(
        [
            int.from_bytes(
                hashlib.blake2b(tok.encode('utf-8'), digest_size=8).digest(),
                'little',
            )
            % _MINHASH_PRIME
            for tok in sorted(items)
        ],
        dtype=np.int64,
    )[:, None]
    return np.min((hashed * a + b) % _MINHASH_PRIME, axis=0)

  est = float(np.mean(_signature(set_a) == _signature(set_b)))
  return est >= threshold, est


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
  if min(n_active, n_tokens, n_layers, d_model, seq_len) < 0:
    raise ValueError('All counts and dimensions must be nonnegative')
  return float(
      6.0 * n_active * n_tokens
      + 12.0 * n_layers * d_model * seq_len * n_tokens
  )


def chinchilla_config(
    flop_budget: float, tokens_per_param: float = 20.0
) -> tuple[float, float]:
  """Solves 6 * N * (r * N) = flop_budget for (n_params, n_tokens)."""
  if flop_budget <= 0.0 or tokens_per_param <= 0.0:
    raise ValueError('flop_budget and tokens_per_param must be positive')
  n_params = math.sqrt(flop_budget / (6.0 * tokens_per_param))
  return n_params, tokens_per_param * n_params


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
  if not runs or any(r < 0.0 for r in runs):
    raise ValueError('runs must be nonempty with nonnegative FLOP counts')
  if min(n_seeds, n_sweep_runs, reserve_frac, dollar_per_chip_hr) < 0:
    raise ValueError('Counts, reserve_frac, and cost rate must be nonnegative')
  if n_chips < 1 or peak_flops <= 0.0 or not 0.0 < mfu <= 1.0:
    raise ValueError('n_chips >= 1, peak_flops > 0, and mfu in (0, 1] required')
  nominal = float(sum(runs) * n_seeds + runs[0] * n_sweep_runs)
  total = nominal * (1.0 + reserve_frac)
  wall_hours = total / (n_chips * peak_flops * mfu * 3600.0)
  chip_hours = wall_hours * n_chips
  return {
      'nominal_flops': nominal,
      'total_flops': total,
      'wall_hours': wall_hours,
      'chip_hours': chip_hours,
      'total_cost_usd': chip_hours * dollar_per_chip_hr,
  }


def check_isoflop_fairness(
    baseline_flops: float, method_flops: float, tol: float = 0.05
) -> tuple[bool, float]:
  """Returns (rel_diff <= tol, rel_diff) for positive baseline_flops."""
  if baseline_flops <= 0.0 or method_flops < 0.0 or tol < 0.0:
    raise ValueError('baseline_flops must be > 0; method_flops and tol >= 0')
  rel_diff = abs(method_flops - baseline_flops) / baseline_flops
  return rel_diff <= tol, rel_diff


def estimate_moe_vs_dense_parity(
    dense_params: int,
    moe_total_params: int,
    moe_active_params: int,
    bytes_per_elem: int = 2,
) -> dict[str, int | float]:
  """After-class stretch: compares active compute and weight memory ratios."""
  if min(dense_params, moe_total_params, moe_active_params, bytes_per_elem) < 1:
    raise ValueError('Parameter counts and bytes_per_elem must be positive')
  return {
      'active_flop_ratio': moe_active_params / dense_params,
      'dense_weight_bytes': dense_params * bytes_per_elem,
      'moe_weight_bytes': moe_total_params * bytes_per_elem,
      'memory_ratio': moe_total_params / dense_params,
  }


# ---------------------------------------------------------------------------
# 24.3: Multi-seed configurations, step keys and ablation summaries.
# ---------------------------------------------------------------------------
def config_hash(cfg_dict: Mapping[str, Any]) -> str:
  """Returns the first 12 hex chars of SHA-256 over canonical compact JSON."""
  blob = json.dumps(dict(cfg_dict), sort_keys=True, separators=(',', ':'))
  return hashlib.sha256(blob.encode('utf-8')).hexdigest()[:12]


def deterministic_step_keys(
    seed: int, step: int, n_keys: int = 2
) -> jax.Array:
  """Folds step into jax.random.key(seed) and splits into n_keys streams."""
  if n_keys < 1:
    raise ValueError('n_keys must be at least 1')
  root = jax.random.fold_in(jax.random.key(seed), step)
  return jax.random.split(root, n_keys)


def expand_ablation_matrix(
    base_cfg: Mapping[str, Any],
    overrides_by_name: Mapping[str, Mapping[str, Any]],
    seeds: Sequence[int],
) -> list[tuple[str, dict[str, Any], str]]:
  """Returns list of (run_name, cfg, run_hash) for baseline and overrides."""
  if 'baseline' in overrides_by_name:
    raise ValueError('Do not include baseline in overrides_by_name')
  variants: list[tuple[str, Mapping[str, Any]]] = [('baseline', {})]
  variants.extend(overrides_by_name.items())
  rows: list[tuple[str, dict[str, Any], str]] = []
  for name, overrides in variants:
    for seed in seeds:
      cfg = {**base_cfg, **overrides, 'seed': seed}
      rows.append((f'{name}_s{seed}', cfg, config_hash(cfg)))
  return rows


def is_single_variable_ablation(
    base_cfg: Mapping[str, Any], abl_cfg: Mapping[str, Any]
) -> bool:
  """Returns True iff exactly one non-'seed' key differs between configs."""
  keys = (set(base_cfg) | set(abl_cfg)) - {'seed'}
  diffs = sum(
      1 for k in keys if base_cfg.get(k, _MISSING) != abl_cfg.get(k, _MISSING)
  )
  return diffs == 1


def aggregate_seeds(
    values: Sequence[float],
) -> tuple[float, float, float, float, float]:
  """Returns (mean, sample_std, se, vmin, vmax) with ddof=1 (len >= 2)."""
  if len(values) < 2:
    raise ValueError('Need at least two seed values')
  vals = [float(v) for v in values]
  n = len(vals)
  mean = sum(vals) / n
  variance = sum((v - mean) ** 2 for v in vals) / (n - 1)
  std = math.sqrt(variance)
  return mean, std, std / math.sqrt(n), min(vals), max(vals)


def _roundtrip_checkpoint(tree: Any) -> Any:
  """Serializes and restores a pytree through an in-memory `.npz` archive."""
  leaves, treedef = jax.tree_util.tree_flatten(tree)
  payload: dict[str, np.ndarray] = {}
  meta: list[tuple[str, Any]] = []
  for i, leaf in enumerate(leaves):
    key_name = f'leaf_{i}'
    if isinstance(leaf, jax.Array):
      if leaf.dtype == jnp.bfloat16:
        raw_u16 = jax.lax.bitcast_convert_type(leaf, jnp.uint16)
        payload[key_name] = np.asarray(raw_u16)
        meta.append(('jax_bf16', leaf.shape))
      else:
        payload[key_name] = np.asarray(leaf)
        meta.append(('jax', leaf.dtype))
    elif isinstance(leaf, np.ndarray):
      payload[key_name] = leaf
      meta.append(('np', leaf.dtype))
    elif isinstance(leaf, (bool, int, float, np.generic)):
      payload[key_name] = np.asarray(leaf)
      meta.append(('scalar', type(leaf)))
    else:
      meta.append(('other', leaf))
  buf = io.BytesIO()
  np.savez(buf, allow_pickle=False, **payload)
  buf.seek(0)
  restored_leaves: list[Any] = []
  with np.load(buf, allow_pickle=False) as archive:
    for i, (kind, info) in enumerate(meta):
      key_name = f'leaf_{i}'
      if kind == 'jax_bf16':
        raw = jnp.asarray(archive[key_name], dtype=jnp.uint16)
        restored_leaves.append(
            jax.lax.bitcast_convert_type(raw, jnp.bfloat16).reshape(info)
        )
      elif kind == 'jax':
        restored_leaves.append(jnp.asarray(archive[key_name], dtype=info))
      elif kind == 'np':
        restored_leaves.append(
            np.array(archive[key_name], dtype=info, copy=True)
        )
      elif kind == 'scalar':
        restored_leaves.append(info(archive[key_name].item()))
      else:
        restored_leaves.append(info)
  return jax.tree_util.tree_unflatten(treedef, restored_leaves)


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
  if not 0 <= split_step <= total_steps or atol < 0.0:
    raise ValueError('Require 0 <= split_step <= total_steps and atol >= 0')

  state_full = _roundtrip_checkpoint(init_state)
  for step in range(total_steps):
    state_full = step_fn(
        state_full, step, deterministic_step_keys(seed, step, n_keys)
    )

  state_part = _roundtrip_checkpoint(init_state)
  for step in range(split_step):
    state_part = step_fn(
        state_part, step, deterministic_step_keys(seed, step, n_keys)
    )
  state_part = _roundtrip_checkpoint(state_part)
  for step in range(split_step, total_steps):
    state_part = step_fn(
        state_part, step, deterministic_step_keys(seed, step, n_keys)
    )

  leaves_full, treedef_full = jax.tree_util.tree_flatten(state_full)
  leaves_part, treedef_part = jax.tree_util.tree_flatten(state_part)
  if treedef_full != treedef_part:
    return False, float('inf')

  max_diff = 0.0
  for a, b in zip(leaves_full, leaves_part):
    val_a = (
        a.astype(jnp.float32)
        if isinstance(a, jax.Array) and a.dtype == jnp.bfloat16
        else a
    )
    val_b = (
        b.astype(jnp.float32)
        if isinstance(b, jax.Array) and b.dtype == jnp.bfloat16
        else b
    )
    arr_a = np.asarray(val_a, dtype=np.float64)
    arr_b = np.asarray(val_b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
      return False, float('inf')
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
      return False, float('nan')
    if arr_a.size > 0:
      diff = float(np.max(np.abs(arr_a - arr_b)))
      if diff > max_diff:
        max_diff = diff
  return math.isfinite(max_diff) and max_diff <= atol, max_diff


# ---------------------------------------------------------------------------
# 24.4: Report artifact generator and discrepancy verdict audit.
# ---------------------------------------------------------------------------
def classify_claim_verdict(
    ci_low: float,
    ci_high: float,
    higher_is_better: bool = True,
    min_effect: float = 0.0,
) -> Verdict:
  """Classifies a superiority CI into confirmed / did_not_replicate / inconclusive."""
  if not (math.isfinite(ci_low) and math.isfinite(ci_high)) or ci_low > ci_high:
    raise ValueError('Expected finite interval with ci_low <= ci_high')
  if not math.isfinite(min_effect) or min_effect < 0.0:
    raise ValueError('min_effect must be finite and nonnegative')
  low, high = (ci_low, ci_high) if higher_is_better else (-ci_high, -ci_low)
  if low > min_effect:
    return 'confirmed'
  if high < 0.0:
    return 'did_not_replicate'
  return 'inconclusive'


def format_results_summary(
    grouped_metrics: Mapping[str, Sequence[float]],
) -> str:
  """Formats a Markdown table with config, seeds, mean +/- std, SE, [min, max]."""
  lines = [
      '| Config | Seeds | Mean ± Std | SE | [Min, Max] |',
      '| :--- | :---: | :---: | :---: | :---: |',
  ]
  for name, vals in grouped_metrics.items():
    mean, std, se, vmin, vmax = aggregate_seeds(vals)
    lines.append(
        f'| {name} | {len(vals)} | {mean:.4f} ± {std:.4f} | '
        f'{se:.4f} | [{vmin:.4f}, {vmax:.4f}] |'
    )
  return '\n'.join(lines)


def compute_cost_report(
    final_runs: Sequence[Mapping[str, float]],
    debug_runs: Sequence[Mapping[str, float]],
) -> dict[str, float]:
  """Reports final, debug, and total chip-hours, FLOPs, and cost_usd separately."""

  def _sum(records: Sequence[Mapping[str, float]], field: str) -> float:
    return float(sum(float(rec.get(field, 0.0)) for rec in records))

  final_ch = _sum(final_runs, 'chip_hours')
  debug_ch = _sum(debug_runs, 'chip_hours')
  final_flops = _sum(final_runs, 'flops')
  debug_flops = _sum(debug_runs, 'flops')
  final_usd = _sum(final_runs, 'cost_usd')
  debug_usd = _sum(debug_runs, 'cost_usd')
  return {
      'final_chip_hours': final_ch,
      'debug_chip_hours': debug_ch,
      'total_chip_hours': final_ch + debug_ch,
      'final_flops': final_flops,
      'debug_flops': debug_flops,
      'total_flops': final_flops + debug_flops,
      'final_cost_usd': final_usd,
      'debug_cost_usd': debug_usd,
      'total_cost_usd': final_usd + debug_usd,
  }


def render_capstone_report_md(
    meta: Mapping[str, Any],
    results_md: str,
    verdict: str,
    cost_md: str,
    discrepancies: Sequence[str],
) -> str:
  """Renders the six-section capstone Markdown report with config_hash & git_sha."""
  for required in ('config_hash', 'git_sha'):
    if required not in meta or not str(meta[required]):
      raise ValueError(f'meta must include non-empty {required!r}')
  title = str(meta.get('title', 'Capstone Reproduction Report'))
  claim = str(meta.get('claim', 'See experiment specification.'))
  method = str(meta.get('method', 'Single-variable controlled comparison.'))
  error_notes = str(meta.get('error_analysis', 'No disagreements analyzed yet.'))
  data_status = str(meta.get('data_status', 'example'))
  disc_block = (
      '\n'.join(f'- {item}' for item in discrepancies)
      if discrepancies
      else '- None recorded.'
  )
  return '\n'.join([
      f'# {title}',
      '',
      f'- **config_hash:** `{meta["config_hash"]}`',
      f'- **git_sha:** `{meta["git_sha"]}`',
      f'- **data_status:** `{data_status}`',
      '',
      '## 1. Claim & Scope',
      claim,
      '',
      '## 2. Method & Controls',
      method,
      '',
      '## 3. Main Results',
      f'**Verdict:** `{verdict}`',
      '',
      results_md,
      '',
      '## 4. Error Analysis',
      error_notes,
      '',
      '## 5. Compute & Cost',
      cost_md,
      '',
      '## 6. Discrepancy Log',
      disc_block,
      '',
  ])


def build_error_taxonomy_counts(labels: Sequence[str]) -> dict[str, int]:
  """After-class stretch: counts stripped error labels sorted by (-count, name)."""
  counts = collections.Counter(lbl.strip() for lbl in labels if lbl.strip())
  return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
