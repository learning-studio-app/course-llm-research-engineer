"""Lecture 7: starter exercises for RMSNorm, RoPE, SwiGLU and GQA."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax

MATRIX_KEYS: frozenset[str] = frozenset({
    'wq',
    'wk',
    'wv',
    'wo',
    'w_up',
    'w_down',
    'w_gate',
})


@dataclass(frozen=True)
class ModelConfig:
  """Frozen v2 Transformer configuration shared across ablations and scaling."""

  vocab_size: int = 8192
  d_model: int = 384
  n_layers: int = 6
  n_q_heads: int = 8
  n_kv_heads: int = 2
  d_ff: int = 1024
  max_seq_len: int = 512
  norm: str = 'rmsnorm'
  qk_norm: bool = True
  pos_enc: str = 'rope'
  rope_base: float = 10000.0
  mlp: str = 'swiglu'
  use_bias: bool = False
  tie_weights: bool = True
  eps: float = 1e-6

  @property
  def head_dim(self) -> int:
    return self.d_model // self.n_q_heads


# 7.1: fp32-safe RMSNorm and QK-Norm.
def rms_norm(x: jax.Array, gamma: jax.Array, eps: float = 1e-6) -> jax.Array:
  """Applies RMSNorm over the last axis using float32 accumulation.

  Compute inv_rms = jax.lax.rsqrt(mean(x32**2, axis=-1, keepdims=True) + eps),
  multiply by x32, cast back to x.dtype, then multiply by gamma.
  """
  raise NotImplementedError('rms_norm')


def apply_qk_norm(
    q: jax.Array,
    k: jax.Array,
    q_norm_g: jax.Array,
    k_norm_g: jax.Array,
    eps: float = 1e-6,
) -> tuple[jax.Array, jax.Array]:
  """Applies rms_norm across the last axis of q and k with shared head gains."""
  raise NotImplementedError('apply_qk_norm')


def pre_norm_residual(
    x: jax.Array,
    gamma: jax.Array,
    sublayer_fn: Callable[[jax.Array], jax.Array],
    eps: float = 1e-6,
) -> jax.Array:
  """Returns x + sublayer_fn(rms_norm(x, gamma, eps))."""
  raise NotImplementedError('pre_norm_residual')


def sandwich_norm_residual(
    x: jax.Array,
    pre_gamma: jax.Array,
    post_gamma: jax.Array,
    sublayer_fn: Callable[[jax.Array], jax.Array],
    eps: float = 1e-6,
) -> jax.Array:
  """Returns x + rms_norm(sublayer_fn(rms_norm(x, pre_gamma, eps)), post_gamma, eps)."""
  raise NotImplementedError('sandwich_norm_residual')


# 7.2: RoPE frequencies, rotation and relative-offset invariance.
def rope_cos_sin(
    positions: jax.Array, head_dim: int, base: float = 10000.0
) -> tuple[jax.Array, jax.Array]:
  """Returns float32 (cos, sin) of shape (*positions.shape, head_dim // 2).

  Compute inv_freq = base ** (-arange(0, head_dim, 2) / head_dim) in float32.
  Raise ValueError if head_dim is not a positive even integer.
  """
  raise NotImplementedError('rope_cos_sin')


def apply_rope_half_split(
    x: jax.Array, cos: jax.Array, sin: jax.Array
) -> jax.Array:
  """Rotates half-split pairs (x[..., i], x[..., i + d_h // 2]) in float32.

  x has shape (B, H, L, d_h); cos and sin have shape (L, d_h // 2) or
  (B, L, d_h // 2). Cast the output back to x.dtype.
  """
  raise NotImplementedError('apply_rope_half_split')


def apply_rope_interleaved(
    x: jax.Array, cos: jax.Array, sin: jax.Array
) -> jax.Array:
  """Rotates adjacent pairs (x[..., 2i], x[..., 2i + 1]) in float32.

  x has shape (B, H, L, d_h); cos and sin have shape (L, d_h // 2) or
  (B, L, d_h // 2). Cast the output back to x.dtype.
  """
  raise NotImplementedError('apply_rope_interleaved')


def rope_long_range_decay_probe(
    offsets: jax.Array,
    head_dim: int = 64,
    bases: Sequence[float] = (10000.0, 500000.0),
) -> dict[float, jax.Array]:
  """Measures dot(R_0 1, R_offset 1) across offsets for each RoPE base.

  Returns:
    Dict mapping float(base) to a 1D float32 array of dot products matching
    offsets.shape.
  """
  raise NotImplementedError('rope_long_range_decay_probe')


# 7.3: SwiGLU MLP and parameter-parity sizing.
def swiglu_hidden_dim(d_model: int, multiple_of: int = 256) -> int:
  """Returns ceil((8 * d_model / 3) / multiple_of) * multiple_of via ints.

  Raise ValueError if d_model or multiple_of is nonpositive.
  """
  raise NotImplementedError('swiglu_hidden_dim')


def swiglu_mlp(
    x: jax.Array, w_gate: jax.Array, w_up: jax.Array, w_down: jax.Array
) -> jax.Array:
  """Returns (jax.nn.silu(x @ w_gate) * (x @ w_up)) @ w_down."""
  raise NotImplementedError('swiglu_mlp')


def swiglu_mlp_fused(
    x: jax.Array, w_gate_up: jax.Array, w_down: jax.Array
) -> jax.Array:
  """Fused-GEMM SwiGLU where w_gate_up = concat([w_gate, w_up], axis=-1)."""
  raise NotImplementedError('swiglu_mlp_fused')


def mlp_param_and_flop_report(
    d_model: int, multiple_of: int = 256, n_tokens: int = 1
) -> dict[str, int | float]:
  """Compares bias-free 4*d_model GELU MLP and SwiGLU params and forward FLOPs.

  Returns:
    Dict with keys 'swiglu_d_ff', 'gelu_params', 'swiglu_params', 'gelu_flops',
    'swiglu_flops' and 'param_ratio'.
  """
  raise NotImplementedError('mlp_param_and_flop_report')


# 7.4: Grouped-query attention and the v2 block.
def gqa_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    causal: bool = True,
    scale: float | None = None,
) -> jax.Array:
  """Zero-copy grouped-query attention using reshaped Q and einsum broadcast.

  Args:
    q: Query tensor of shape (B, n_q, L, d_h).
    k: Key tensor of shape (B, n_kv, S, d_h), with n_q % n_kv == 0.
    v: Value tensor of shape (B, n_kv, S, d_h).
    causal: Apply a lower-triangular causal mask (assumes L == S).
    scale: Score scale; defaults to d_h ** -0.5.

  Returns:
    Attention output of shape (B, n_q, L, d_h) in q.dtype.
  """
  raise NotImplementedError('gqa_attention')


def kv_cache_bytes(
    batch_size: int,
    seq_len: int,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    bytes_per_elem: int = 2,
) -> int:
  """Returns exact Python int KV-cache bytes across K, V and all layers."""
  raise NotImplementedError('kv_cache_bytes')


def modern_block_params(
    d_model: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    d_ff: int,
    qk_norm: bool = True,
) -> int:
  """Returns exact parameter count of one bias-free RMSNorm+GQA+SwiGLU block."""
  raise NotImplementedError('modern_block_params')


def modern_block_forward(
    block_params: Mapping[str, jax.Array],
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    cfg: ModelConfig,
    scale: float | None = None,
) -> jax.Array:
  """Runs one un-stacked v2 block slice on x of shape (B, L, d_model)."""
  raise NotImplementedError('modern_block_forward')


def iso_param_d_ff_for_gqa(
    d_model: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    base_d_ff: int,
) -> int:
  """Returns d_ff keeping modern_block_params constant when shrinking n_kv_heads."""
  raise NotImplementedError('iso_param_d_ff_for_gqa')


def run_ablation_ladder(
    steps: int = 10, seed: int = 0
) -> list[dict[str, Any]]:
  """Trains a tiny 5-rung cumulative ablation ladder (GPT-2 -> modern block).

  Rungs: 'baseline_gpt2', 'plus_rmsnorm', 'plus_rope', 'plus_swiglu',
  'plus_gqa'.

  Returns:
    List of dicts with keys 'name', 'block_params' and 'final_loss'.
  """
  raise NotImplementedError('run_ablation_ladder')
