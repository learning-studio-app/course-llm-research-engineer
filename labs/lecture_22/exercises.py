"""Lecture 22: starter exercises for speculative decoding and quantization."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, NamedTuple, TypeVar

import jax
import jax.numpy as jnp

_Tree = TypeVar('_Tree')

# Attention and MLP projection keys matching the Lecture 7 model pytree.
PROJECTION_KEYS = frozenset(
    {'wq', 'wk', 'wv', 'wo', 'w_gate', 'w_up', 'w_down'}
)


class KVCache(NamedTuple):
  """Static-shape single-sequence (or batched) KV cache."""

  k: jax.Array
  v: jax.Array
  pos: jax.Array


class QuantizedWeight(NamedTuple):
  """Unpacked symmetric int8 tensor paired with float32 group scales."""

  q: jax.Array
  scales: jax.Array


class QuantModelSpec(NamedTuple):
  """Analytical model specification for quantized/speculative rooflines."""

  n_params: int
  n_layers: int
  n_q: int
  n_kv: int
  d_head: int


class QuantHardware(NamedTuple):
  """Single-chip HBM bandwidth and capacity."""

  hbm_bw: float
  hbm_bytes: int


class SpecQuantConfig(NamedTuple):
  """Joint quantization and speculative-decoding candidate configuration."""

  name: str
  w_bits: int
  kv_bits: int
  compute_peak_flops: float
  group_size: int | None = 128
  gamma: int = 0
  alpha: float = 0.0
  draft_itl_s: float = 0.0
  draft_weight_bytes: int = 0
  draft_kv_bytes_per_tok: int = 0
  n_chips: int = 1
  ppl_delta: float = 0.0
  ppl_source: Literal['measured', 'example'] = 'example'


class CandidateResult(NamedTuple):
  """Modeled serving metrics paired with perplexity provenance."""

  name: str
  itl_s: float
  tok_per_s: float
  chip_sec_per_tok: float
  total_hbm_bytes: float
  b_crit: float
  ppl_delta: float
  ppl_source: Literal['measured', 'example']


# ---------------------------------------------------------------------------
# 22.1: Accept/resample rule and speculative speedup analytics.
# ---------------------------------------------------------------------------
def residual_distribution(p: jax.Array, q: jax.Array) -> jax.Array:
  """Returns normalized max(0, p - q) in float32; falls back to p when Z == 0."""
  raise NotImplementedError('residual_distribution')


def verify_draft_tokens(
    draft_ids: jax.Array,
    p_probs: jax.Array,
    q_probs: jax.Array,
    u_draws: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Verifies gamma drafts with strict `<` and returns (n_acc, next_dist).

  Args:
    draft_ids: Integer draft token IDs of shape [gamma].
    p_probs: Target distributions of shape [gamma + 1, V].
    q_probs: Draft distributions of shape [gamma, V].
    u_draws: Uniform draws in [0, 1) of shape [gamma].
  """
  raise NotImplementedError('verify_draft_tokens')


def expected_tokens_per_step(alpha: float, gamma: int) -> float:
  """Returns (1 - alpha^(gamma + 1)) / (1 - alpha), or gamma + 1 at alpha=1."""
  raise NotImplementedError('expected_tokens_per_step')


def speculative_speedup(
    alpha: float, gamma: int, cost_ratio: float, verify_ratio: float = 1.0
) -> float:
  """Returns idealized E[#tokens] / (gamma * cost_ratio + verify_ratio)."""
  raise NotImplementedError('speculative_speedup')


def optimal_gamma(
    alpha: float, cost_ratio: float, max_gamma: int = 16
) -> int:
  """Returns integer gamma in [0, max_gamma] maximizing speculative_speedup."""
  raise NotImplementedError('optimal_gamma')


def verify_marginal_exactness(
    p: jax.Array, q: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """After-class stretch: returns (emitted_dist, max_abs_error) vs target p."""
  raise NotImplementedError('verify_marginal_exactness')


# ---------------------------------------------------------------------------
# 22.2: Speculative decoding loop with KV rollback and parity test.
# ---------------------------------------------------------------------------
ModelFn = Callable[[jax.Array, Any], tuple[jax.Array, Any]]


def speculative_round(
    target_fn: ModelFn,
    draft_fn: ModelFn,
    t_cache: Any,
    d_cache: Any,
    last_tok: int | jax.Array,
    key: jax.Array,
    gamma: int,
    temperature: float = 1.0,
) -> tuple[jax.Array, jax.Array, Any, Any]:
  """Runs one speculative round for gamma >= 1 with lax.cond draft catch-up.

  Drafts gamma tokens with jax.lax.scan, verifies [last_tok, *drafts] in one
  target_fn call, calls draft_fn on drafts[-1] only when n_acc == gamma via
  jax.lax.cond, and rewinds both cache cursors to t_cache.pos + 1 + n_acc.
  Returns (emitted_tokens[gamma + 1] padded with -1, n_acc, t_cache, d_cache).
  """
  raise NotImplementedError('speculative_round')


def speculative_generate(
    target_fn: ModelFn,
    draft_fn: ModelFn,
    prompt_ids: jax.typing.ArrayLike,
    max_new_tokens: int,
    gamma: int,
    key: jax.Array,
    temperature: float = 1.0,
    *,
    t_cache: Any = None,
    d_cache: Any = None,
) -> tuple[jax.Array, float, int]:
  """Generates max_new_tokens and returns (tokens, accept_rate, target_calls).

  Prefills both caches through prompt_ids[:-1] (excluded from target_calls),
  verifies cache capacity for a full final round when caches have axis-2 length,
  supports gamma == 0 via ordinary decoding, and truncates to max_new_tokens.
  """
  raise NotImplementedError('speculative_generate')


def chi_squared_parity_test(
    spec_counts: jax.typing.ArrayLike, target_probs: jax.typing.ArrayLike
) -> tuple[float, int]:
  """Computes Pearson's chi-squared statistic and df with pre-count bin pooling.

  Raises ValueError on any positive count where target_probs == 0, omits other
  zero-probability bins, pools positive bins with E_i < 5 (merging into the
  largest remaining bin, lowest index on ties, if pooled E < 5), and raises
  ValueError if fewer than two usable pooled bins remain.
  """
  raise NotImplementedError('chi_squared_parity_test')


def ngram_prompt_lookup_drafter(
    history: Sequence[int], n: int, gamma: int
) -> list[int]:
  """After-class stretch: proposes up to gamma tokens after latest n-gram hit."""
  raise NotImplementedError('ngram_prompt_lookup_drafter')


# ---------------------------------------------------------------------------
# 22.3: Symmetric and group-wise INT8/INT4 quantization and STE.
# ---------------------------------------------------------------------------
def quantize_symmetric(
    w: jax.Array, bits: int, group_size: int | None = None
) -> tuple[jax.Array, jax.Array]:
  """Quantizes w[in_dim, out_dim] into (int8 q, float32 scales[in//g, out])."""
  raise NotImplementedError('quantize_symmetric')


def dequantize_symmetric(
    q: jax.Array, scales: jax.Array, dtype: jax.typing.DTypeLike = jnp.float32
) -> jax.Array:
  """Reconstructs w_hat matching q.shape from int8 q and group scales."""
  raise NotImplementedError('dequantize_symmetric')


def fake_quant_ste(
    w: jax.Array, bits: int, group_size: int | None = None
) -> jax.Array:
  """Applies w + stop_gradient(w_hat - w) with identity gradient w.r.t. w."""
  raise NotImplementedError('fake_quant_ste')


def quantize_linear_pytree(
    params: _Tree, bits: int, group_size: int | None = 128
) -> Any:
  """Quantizes 2D and stacked 3D projection leaves matching PROJECTION_KEYS.

  Replaces matched leaves with QuantizedWeight(q, scales). Skips embeddings,
  output head, biases and norm gains (including stacked gains).
  """
  raise NotImplementedError('quantize_linear_pytree')


def effective_bits_per_weight(
    bits: int,
    group_size: int | None,
    scale_bits: int = 16,
    symmetric: bool = True,
) -> float:
  """Returns effective storage bits/weight including scale (and zero-point)."""
  raise NotImplementedError('effective_bits_per_weight')


def smoothquant_scale(
    activations: jax.Array, weights: jax.Array, alpha: float = 0.5
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """After-class stretch: returns (scale, scaled_activations, scaled_weights)."""
  raise NotImplementedError('smoothquant_scale')


# ---------------------------------------------------------------------------
# 22.4: Quality-latency-memory Pareto table and recommender.
# ---------------------------------------------------------------------------
def quantized_decode_step(
    model: QuantModelSpec,
    hw: QuantHardware,
    w_bits: int,
    kv_bits: int,
    compute_peak_flops: float,
    batch: int,
    seq_len: int,
    group_size: int | None = 128,
) -> tuple[float, float, float, float]:
  """Returns (itl_s, tok_per_s, total_hbm_bytes, b_crit) for one decode step."""
  raise NotImplementedError('quantized_decode_step')


def joint_spec_quant_metrics(
    model: QuantModelSpec,
    hw: QuantHardware,
    cfg: SpecQuantConfig,
    batch: int,
    seq_len: int,
) -> CandidateResult:
  """Models joint quantization + speculative decoding including draft catch-up."""
  raise NotImplementedError('joint_spec_quant_metrics')


def recommend_config(
    candidates: Sequence[CandidateResult],
    max_itl_s: float,
    max_hbm_bytes: float,
    max_ppl_delta: float,
) -> CandidateResult | None:
  """Returns lowest chip_sec_per_tok candidate meeting all three SLO caps."""
  raise NotImplementedError('recommend_config')


def sensitivity_per_layer_table(
    weights_by_layer: Mapping[str, jax.Array],
    activations_by_layer: Mapping[str, jax.Array],
    bits: int,
    group_size: int | None = None,
) -> list[dict[str, Any]]:
  """After-class stretch: ranks layers by relative output Frobenius error."""
  raise NotImplementedError('sensitivity_per_layer_table')
