"""Lecture 9: reference solutions for the hardware roofline and profiling lab."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
import statistics
import time
from typing import Any, Literal, NamedTuple

import jax


# 9.1: Accelerator specs, tile-padding waste and GPU wave quantization.
class HardwareSpec(NamedTuple):
  """Ideal single-chip limits, in decimal SI units.

  Attributes:
    peak_flops_per_s: Dense BF16 (or target dtype) FLOPs per second.
    hbm_bw_bytes_per_s: HBM bytes per second.
  """

  peak_flops_per_s: float
  hbm_bw_bytes_per_s: float


H100_SXM = HardwareSpec(989e12, 3.35e12)
TPU_V5P = HardwareSpec(459e12, 2.765e12)


@dataclass(frozen=True)
class ModelConfig:
  """Minimal Transformer block geometry used by the roofline analyzer.

  Matches the Lecture 7 frozen `ModelConfig` field names.
  """

  d_model: int = 384
  n_q_heads: int = 8
  n_kv_heads: int = 2
  d_ff: int = 1024
  n_layers: int = 6

  @property
  def head_dim(self) -> int:
    return self.d_model // self.n_q_heads


def _pad_up(size: int, tile: int) -> int:
  return ((size + tile - 1) // tile) * tile


def ridge_point_flops_per_byte(spec: HardwareSpec) -> float:
  """Returns peak FLOP/s divided by HBM bandwidth in bytes/s.

  Reject nonfinite or nonpositive rates with ValueError.
  """
  peak = spec.peak_flops_per_s
  bw = spec.hbm_bw_bytes_per_s
  if not (math.isfinite(peak) and math.isfinite(bw)) or peak <= 0 or bw <= 0:
    raise ValueError('Hardware rates must be finite and strictly positive')
  return peak / bw


def padded_gemm_efficiency(
    m: int,
    n: int,
    k: int,
    tile_m: int = 128,
    tile_n: int = 128,
    tile_k: int = 128,
) -> float:
  """Returns (m * n * k) / (pad(m) * pad(n) * pad(k)) for tile alignment.

  Round each dimension up to a multiple of its tile size using integer ceiling
  division. Reject nonpositive dimensions or tile sizes with ValueError.
  """
  if min(m, n, k, tile_m, tile_n, tile_k) <= 0:
    raise ValueError('Dimensions and tile sizes must be positive')
  padded = _pad_up(m, tile_m) * _pad_up(n, tile_n) * _pad_up(k, tile_k)
  return (m * n * k) / padded


def tpu_padded_shape(
    shape: Sequence[int], sublanes: int = 8, lanes: int = 128
) -> tuple[int, ...]:
  """Pads the minor axes of `shape` for TPU (sublanes, lanes) tiling.

  For rank >= 2, pad axis -2 to a multiple of `sublanes` and axis -1 to a
  multiple of `lanes`, leaving leading axes unchanged. For rank 1, pad the
  single axis to a multiple of `lanes`. Reject empty shapes, negative sizes,
  or nonpositive tile dimensions with ValueError.
  """
  if not shape:
    raise ValueError('shape must be nonempty')
  if min(sublanes, lanes) <= 0 or any(dim < 0 for dim in shape):
    raise ValueError('Expected nonnegative dims and positive tile sizes')
  dims = list(shape)
  dims[-1] = _pad_up(dims[-1], lanes)
  if len(dims) >= 2:
    dims[-2] = _pad_up(dims[-2], sublanes)
  return tuple(dims)


def gpu_wave_efficiency(
    num_blocks: int, num_sms: int = 132, blocks_per_sm: int = 1
) -> float:
  """Returns num_blocks / (ceil(num_blocks / wave_cap) * wave_cap).

  Here `wave_cap = num_sms * blocks_per_sm`. Reject nonpositive inputs with
  ValueError.
  """
  if min(num_blocks, num_sms, blocks_per_sm) <= 0:
    raise ValueError('num_blocks, num_sms and blocks_per_sm must be positive')
  wave_cap = num_sms * blocks_per_sm
  waves = math.ceil(num_blocks / wave_cap)
  return num_blocks / (waves * wave_cap)


# 9.2: Per-op roofline analyzer for a full Transformer block.
Regime = Literal['MEMORY_BOUND', 'COMPUTE_BOUND']


def critical_batch_tokens(
    spec: HardwareSpec, bytes_per_elem: int = 2
) -> float:
  """Returns (bytes_per_elem / 2.0) * ridge_point_flops_per_byte(spec).

  Represents the large-K, N asymptotic token batch size at which a linear
  projection reaches the compute roof. Reject nonpositive `bytes_per_elem`.
  """
  if bytes_per_elem <= 0:
    raise ValueError('bytes_per_elem must be positive')
  return (bytes_per_elem / 2.0) * ridge_point_flops_per_byte(spec)


def attention_score_intensity(
    seq_len: int, head_dim: int, bytes_per_elem: int = 2
) -> float:
  """Returns ideal FLOPs/byte for single-head S = Q @ K^T.

  Counts (2 * L^2 * d_h) / (bytes_per_elem * (2 * L * d_h + L^2)). Reject
  nonpositive arguments with ValueError.
  """
  if min(seq_len, head_dim, bytes_per_elem) <= 0:
    raise ValueError('seq_len, head_dim and bytes_per_elem must be positive')
  flops = 2.0 * seq_len * seq_len * head_dim
  total_bytes = bytes_per_elem * (2.0 * seq_len * head_dim + seq_len * seq_len)
  return flops / total_bytes


def elementwise_intensity(
    num_reads: int,
    num_writes: int,
    flops_per_elem: float,
    bytes_per_elem: int = 2,
) -> float:
  """Returns flops_per_elem / ((num_reads + num_writes) * bytes_per_elem).

  Reject negative counts or FLOPs, zero total accesses, or nonpositive
  `bytes_per_elem` with ValueError.
  """
  if (
      num_reads < 0
      or num_writes < 0
      or num_reads + num_writes == 0
      or not math.isfinite(flops_per_elem)
      or flops_per_elem < 0
      or bytes_per_elem <= 0
  ):
    raise ValueError('Invalid elementwise counts, FLOPs or byte width')
  return flops_per_elem / ((num_reads + num_writes) * bytes_per_elem)


def _roofline_row(
    name: str, flops: float, total_bytes: float, spec: HardwareSpec
) -> dict[str, Any]:
  intensity = flops / total_bytes
  t_math_s = flops / spec.peak_flops_per_s
  t_mem_s = total_bytes / spec.hbm_bw_bytes_per_s
  regime: Regime = 'MEMORY_BOUND' if t_mem_s > t_math_s else 'COMPUTE_BOUND'
  return {
      'name': name,
      'flops': float(flops),
      'bytes': float(total_bytes),
      'intensity': float(intensity),
      't_math_s': float(t_math_s),
      't_mem_s': float(t_mem_s),
      't_bound_s': float(max(t_math_s, t_mem_s)),
      'regime': regime,
  }


def block_roofline_report(
    cfg: ModelConfig,
    batch_size: int,
    seq_len: int,
    spec: HardwareSpec,
    bytes_per_elem: int = 2,
) -> list[dict[str, Any]]:
  """Returns per-op roofline dicts for one forward Transformer block.

  Emits nine entries in order: `qkv_proj`, `attn_scores`, `attn_softmax`,
  `attn_value`, `out_proj`, `mlp_gate_up`, `mlp_act`, `mlp_down`, and
  `rmsnorm_pair`. Each dict has keys `name`, `flops`, `bytes`, `intensity`,
  `t_math_s`, `t_mem_s`, `t_bound_s`, and `regime` (`'MEMORY_BOUND'` or
  `'COMPUTE_BOUND'`).
  """
  ridge_point_flops_per_byte(spec)
  if min(batch_size, seq_len, bytes_per_elem) <= 0:
    raise ValueError('batch_size, seq_len and bytes_per_elem must be positive')
  tokens = batch_size * seq_len
  d_model = cfg.d_model
  head_dim = cfg.head_dim
  q_width = cfg.n_q_heads * head_dim
  qkv_width = (cfg.n_q_heads + 2 * cfg.n_kv_heads) * head_dim
  d_ff = cfg.d_ff
  b = bytes_per_elem

  def gemm_row(name: str, m: int, k: int, n: int) -> dict[str, Any]:
    return _roofline_row(name, 2.0 * m * k * n, b * (m * k + k * n + m * n), spec)

  attn_heads = batch_size * cfg.n_q_heads
  attn_gemm_flops = attn_heads * 2.0 * seq_len * seq_len * head_dim
  attn_gemm_bytes = attn_heads * b * (2.0 * seq_len * head_dim + seq_len * seq_len)
  attn_elems = attn_heads * seq_len * seq_len
  mlp_elems = tokens * d_ff
  norm_elems = tokens * d_model

  return [
      gemm_row('qkv_proj', tokens, d_model, qkv_width),
      _roofline_row('attn_scores', attn_gemm_flops, attn_gemm_bytes, spec),
      _roofline_row('attn_softmax', 5.0 * attn_elems, 2.0 * b * attn_elems, spec),
      _roofline_row('attn_value', attn_gemm_flops, attn_gemm_bytes, spec),
      gemm_row('out_proj', tokens, q_width, d_model),
      gemm_row('mlp_gate_up', tokens, d_model, 2 * d_ff),
      _roofline_row('mlp_act', 4.0 * mlp_elems, 3.0 * b * mlp_elems, spec),
      gemm_row('mlp_down', tokens, d_ff, d_model),
      _roofline_row('rmsnorm_pair', 2.0 * 4.0 * norm_elems, 2.0 * 2.0 * b * norm_elems, spec),
  ]


def gqa_kv_proj_intensity(
    cfg: ModelConfig,
    batch_size: int,
    seq_len: int,
    bytes_per_elem: int = 2,
) -> float:
  """Returns arithmetic intensity of one GQA `wk` or `wv` projection.

  Models `[B * L, d_model] @ [d_model, n_kv_heads * head_dim]`, reading both
  inputs once and writing the output once.
  """
  if min(batch_size, seq_len, bytes_per_elem) <= 0:
    raise ValueError('batch_size, seq_len and bytes_per_elem must be positive')
  m = batch_size * seq_len
  k = cfg.d_model
  n = cfg.n_kv_heads * cfg.head_dim
  if min(k, n) <= 0:
    raise ValueError('Projection dimensions must be positive')
  return (2.0 * m * k * n) / (bytes_per_elem * (m * k + k * n + m * n))


# 9.3: HLO cost extraction and honest benchmarking.
def count_hlo_fusions(hlo_text: str) -> int:
  """Counts non-comment HLO lines containing `fusion(`.

  Ignore lines whose stripped text starts with `//`.
  """
  return sum(
      1
      for line in hlo_text.splitlines()
      if not line.lstrip().startswith('//') and 'fusion(' in line
  )


def compile_stats(
    fn: Callable[..., Any],
    *example_args: Any,
    static_argnums: Sequence[int] | int = (),
) -> dict[str, float | int]:
  """Lowers and compiles `jax.jit(fn)` and returns static XLA statistics.

  Returns a dict with keys `flops`, `bytes_accessed` (floats, 0.0 if absent),
  `temp_bytes`, `arg_bytes`, `output_bytes` (ints, 0 if memory analysis is
  unavailable), and `hlo_fusion_count` (int).
  """
  compiled = jax.jit(fn, static_argnums=static_argnums).lower(*example_args).compile()
  raw_cost = compiled.cost_analysis()
  if isinstance(raw_cost, list):
    cost: Mapping[str, Any] = raw_cost[0] if raw_cost else {}
  elif isinstance(raw_cost, Mapping):
    cost = raw_cost
  else:
    cost = {}
  flops = float(cost.get('flops', 0.0) or 0.0)
  bytes_accessed = float(cost.get('bytes accessed', 0.0) or 0.0)

  mem = compiled.memory_analysis()
  temp_bytes = int(getattr(mem, 'temp_size_in_bytes', 0) or 0) if mem is not None else 0
  arg_bytes = int(getattr(mem, 'argument_size_in_bytes', 0) or 0) if mem is not None else 0
  output_bytes = int(getattr(mem, 'output_size_in_bytes', 0) or 0) if mem is not None else 0

  hlo_text = compiled.as_text() or ''
  return {
      'flops': flops,
      'bytes_accessed': bytes_accessed,
      'temp_bytes': temp_bytes,
      'arg_bytes': arg_bytes,
      'output_bytes': output_bytes,
      'hlo_fusion_count': count_hlo_fusions(hlo_text),
  }


def benchmark_median_s(
    fn: Callable[..., Any],
    *args: Any,
    warmup: int = 3,
    iters: int = 9,
) -> float:
  """Times `fn(*args)` with warmup and `jax.block_until_ready`.

  Runs `warmup` untimed calls, then `iters` timed calls using
  `time.perf_counter()`, calling `jax.block_until_ready` on every output.
  Returns the median timed duration in seconds. Reject `warmup < 0` or
  `iters < 1` with ValueError.
  """
  if warmup < 0 or iters < 1:
    raise ValueError('Expected warmup >= 0 and iters >= 1')
  for _ in range(warmup):
    jax.block_until_ready(fn(*args))
  times = []
  for _ in range(iters):
    start = time.perf_counter()
    jax.block_until_ready(fn(*args))
    times.append(time.perf_counter() - start)
  return float(statistics.median(times))


def compare_eager_vs_fused(
    fn: Callable[..., Any],
    *args: Any,
    warmup: int = 2,
    iters: int = 7,
) -> dict[str, float]:
  """Compares eager `fn` against `jax.jit(fn)` via `benchmark_median_s`.

  Returns `{'eager_s': ..., 'jit_s': ..., 'speedup': eager_s / jit_s}`.
  """
  eager_s = benchmark_median_s(fn, *args, warmup=warmup, iters=iters)
  jitted = jax.jit(fn)
  jit_s = benchmark_median_s(jitted, *args, warmup=max(1, warmup), iters=iters)
  return {
      'eager_s': eager_s,
      'jit_s': jit_s,
      'speedup': eager_s / jit_s,
  }


def check_no_recompile(
    fn: Callable[..., Any], *args: Any, calls: int = 3
) -> int:
  """Asserts that `jax.jit(fn)` traces only once across repeated equal calls.

  Returns the observed trace count (`1`). Raises AssertionError if `fn` traces
  more than once, and ValueError if `calls < 1`.
  """
  if calls < 1:
    raise ValueError('calls must be at least 1')
  traces = 0

  @jax.jit
  def wrapped(*xs: Any) -> Any:
    nonlocal traces
    traces += 1
    return fn(*xs)

  for _ in range(calls):
    jax.block_until_ready(wrapped(*args))
  if traces != 1:
    raise AssertionError(f'Expected 1 trace across {calls} calls, got {traces}')
  return traces


# 9.4: MFU estimator and roofline gap decomposition.
def model_step_flops(
    n_params: float | int,
    batch_size: int,
    seq_len: int,
    n_layers: int = 0,
    d_model: int = 0,
    include_attn: bool = True,
    causal: bool = True,
) -> float:
  """Returns minimum training FLOPs for one step.

  Computes `6 * n_params * (batch_size * seq_len)` plus, when `include_attn`
  is True, `(0.5 if causal else 1.0) * 12 * n_layers * batch_size * seq_len^2
  * d_model`. Reject negative arguments with ValueError.
  """
  if min(n_params, batch_size, seq_len, n_layers, d_model) < 0:
    raise ValueError('All counts and dimensions must be nonnegative')
  linear = 6.0 * float(n_params) * (batch_size * seq_len)
  if not include_attn:
    return linear
  factor = 0.5 if causal else 1.0
  attn = factor * 12.0 * n_layers * batch_size * (seq_len ** 2) * d_model
  return linear + attn


def compute_mfu(
    model_flops: float,
    step_time_s: float,
    spec: HardwareSpec,
    num_chips: int = 1,
) -> float:
  """Returns model_flops / (step_time_s * num_chips * spec.peak_flops_per_s).

  Reject negative `model_flops`, nonpositive `step_time_s` or `num_chips`, or
  invalid `spec` with ValueError.
  """
  ridge_point_flops_per_byte(spec)
  if (
      not math.isfinite(model_flops)
      or model_flops < 0
      or not math.isfinite(step_time_s)
      or step_time_s <= 0
      or num_chips <= 0
  ):
    raise ValueError('Invalid FLOPs, step_time_s or num_chips')
  return model_flops / (step_time_s * num_chips * spec.peak_flops_per_s)


def compute_hfu(
    model_flops: float,
    step_time_s: float,
    spec: HardwareSpec,
    remat_extra_flops: float = 0.0,
    num_chips: int = 1,
) -> float:
  """Returns (model_flops + remat_extra_flops) / (step_time * chips * peak).

  Reject negative `remat_extra_flops` or invalid inputs with ValueError.
  """
  if not math.isfinite(remat_extra_flops) or remat_extra_flops < 0:
    raise ValueError('remat_extra_flops must be finite and nonnegative')
  return compute_mfu(
      model_flops + remat_extra_flops, step_time_s, spec, num_chips=num_chips
  )


def decompose_step_gap(
    step_time_s: float,
    t_ideal_compute_s: float,
    t_mem_overhead_s: float,
    t_remat_s: float = 0.0,
    t_comm_s: float = 0.0,
) -> dict[str, float]:
  """Decomposes `step_time_s` into compute, memory, remat, comm and residual.

  Sets `t_residual_s = max(0.0, step_time_s - sum_of_four_buckets)` and returns
  both raw seconds (`t_ideal_compute_s`, `t_mem_overhead_s`, `t_remat_s`,
  `t_comm_s`, `t_residual_s`) and fractions (`frac_ideal_compute`,
  `frac_mem_overhead`, `frac_remat`, `frac_comm`, `frac_residual`) summing to
  1.0. Reject nonpositive `step_time_s` or negative/nonfinite bucket times.
  """
  buckets = (t_ideal_compute_s, t_mem_overhead_s, t_remat_s, t_comm_s)
  if (
      not math.isfinite(step_time_s)
      or step_time_s <= 0
      or not all(math.isfinite(v) and v >= 0 for v in buckets)
  ):
    raise ValueError('Expected positive step_time_s and nonnegative buckets')
  accounted = sum(buckets)
  t_residual_s = max(0.0, step_time_s - accounted)
  denom = accounted + t_residual_s
  return {
      't_ideal_compute_s': float(t_ideal_compute_s),
      't_mem_overhead_s': float(t_mem_overhead_s),
      't_remat_s': float(t_remat_s),
      't_comm_s': float(t_comm_s),
      't_residual_s': float(t_residual_s),
      'frac_ideal_compute': float(t_ideal_compute_s / denom),
      'frac_mem_overhead': float(t_mem_overhead_s / denom),
      'frac_remat': float(t_remat_s / denom),
      'frac_comm': float(t_comm_s / denom),
      'frac_residual': float(t_residual_s / denom),
  }


def format_roofline_markdown(
    rows: Sequence[Mapping[str, Any]], gap: Mapping[str, float]
) -> str:
  """Formats per-op roofline rows and a gap decomposition as Markdown tables."""
  lines = [
      '| Op | FLOPs | Bytes | Intensity (FLOP/B) | Bound (s) | Regime |',
      '|---|---:|---:|---:|---:|---|',
  ]
  for row in rows:
    lines.append(
        f"| {row['name']} | {row['flops']:.3e} | {row['bytes']:.3e} | "
        f"{row['intensity']:.2f} | {row['t_bound_s']:.3e} | {row['regime']} |"
    )
  lines.extend([
      '',
      '| Bucket | Seconds | Fraction |',
      '|---|---:|---:|',
  ])
  for label, t_key, f_key in (
      ('ideal_compute', 't_ideal_compute_s', 'frac_ideal_compute'),
      ('mem_overhead', 't_mem_overhead_s', 'frac_mem_overhead'),
      ('remat', 't_remat_s', 'frac_remat'),
      ('comm', 't_comm_s', 'frac_comm'),
      ('residual', 't_residual_s', 'frac_residual'),
  ):
    lines.append(
        f'| {label} | {gap[t_key]:.6f} | {gap[f_key]:.4f} |'
    )
  return '\n'.join(lines)
