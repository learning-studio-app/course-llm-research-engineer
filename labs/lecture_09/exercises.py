"""Lecture 9: starter exercises for the hardware roofline and profiling lab."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple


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


def ridge_point_flops_per_byte(spec: HardwareSpec) -> float:
  """Returns peak FLOP/s divided by HBM bandwidth in bytes/s.

  Reject nonfinite or nonpositive rates with ValueError.
  """
  raise NotImplementedError('ridge_point_flops_per_byte')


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
  raise NotImplementedError('padded_gemm_efficiency')


def tpu_padded_shape(
    shape: Sequence[int], sublanes: int = 8, lanes: int = 128
) -> tuple[int, ...]:
  """Pads the minor axes of `shape` for TPU (sublanes, lanes) tiling.

  For rank >= 2, pad axis -2 to a multiple of `sublanes` and axis -1 to a
  multiple of `lanes`, leaving leading axes unchanged. For rank 1, pad the
  single axis to a multiple of `lanes`. Reject empty shapes, negative sizes,
  or nonpositive tile dimensions with ValueError.
  """
  raise NotImplementedError('tpu_padded_shape')


def gpu_wave_efficiency(
    num_blocks: int, num_sms: int = 132, blocks_per_sm: int = 1
) -> float:
  """Returns num_blocks / (ceil(num_blocks / wave_cap) * wave_cap).

  Here `wave_cap = num_sms * blocks_per_sm`. Reject nonpositive inputs with
  ValueError.
  """
  raise NotImplementedError('gpu_wave_efficiency')


# 9.2: Per-op roofline analyzer for a full Transformer block.
Regime = Literal['MEMORY_BOUND', 'COMPUTE_BOUND']


def critical_batch_tokens(
    spec: HardwareSpec, bytes_per_elem: int = 2
) -> float:
  """Returns (bytes_per_elem / 2.0) * ridge_point_flops_per_byte(spec).

  Represents the large-K, N asymptotic token batch size at which a linear
  projection reaches the compute roof. Reject nonpositive `bytes_per_elem`.
  """
  raise NotImplementedError('critical_batch_tokens')


def attention_score_intensity(
    seq_len: int, head_dim: int, bytes_per_elem: int = 2
) -> float:
  """Returns ideal FLOPs/byte for single-head S = Q @ K^T.

  Counts (2 * L^2 * d_h) / (bytes_per_elem * (2 * L * d_h + L^2)). Reject
  nonpositive arguments with ValueError.
  """
  raise NotImplementedError('attention_score_intensity')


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
  raise NotImplementedError('elementwise_intensity')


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
  raise NotImplementedError('block_roofline_report')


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
  raise NotImplementedError('gqa_kv_proj_intensity')


# 9.3: HLO cost extraction and honest benchmarking.
def count_hlo_fusions(hlo_text: str) -> int:
  """Counts non-comment HLO lines containing `fusion(`.

  Ignore lines whose stripped text starts with `//`.
  """
  raise NotImplementedError('count_hlo_fusions')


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
  raise NotImplementedError('compile_stats')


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
  raise NotImplementedError('benchmark_median_s')


def compare_eager_vs_fused(
    fn: Callable[..., Any],
    *args: Any,
    warmup: int = 2,
    iters: int = 7,
) -> dict[str, float]:
  """Compares eager `fn` against `jax.jit(fn)` via `benchmark_median_s`.

  Returns `{'eager_s': ..., 'jit_s': ..., 'speedup': eager_s / jit_s}`.
  """
  raise NotImplementedError('compare_eager_vs_fused')


def check_no_recompile(
    fn: Callable[..., Any], *args: Any, calls: int = 3
) -> int:
  """Asserts that `jax.jit(fn)` traces only once across repeated equal calls.

  Returns the observed trace count (`1`). Raises AssertionError if `fn` traces
  more than once, and ValueError if `calls < 1`.
  """
  raise NotImplementedError('check_no_recompile')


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
  raise NotImplementedError('model_step_flops')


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
  raise NotImplementedError('compute_mfu')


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
  raise NotImplementedError('compute_hfu')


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
  raise NotImplementedError('decompose_step_gap')


def format_roofline_markdown(
    rows: Sequence[Mapping[str, Any]], gap: Mapping[str, float]
) -> str:
  """Formats per-op roofline rows and a gap decomposition as Markdown tables."""
  raise NotImplementedError('format_roofline_markdown')
