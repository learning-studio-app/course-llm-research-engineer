"""Lecture 11: reference solutions for Pallas kernels (CPU interpret=True)."""

from collections.abc import Mapping, Sequence
import functools
import math
import statistics
import time
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

try:
  from jax import pallas as pl
except ImportError:
  from jax.experimental import pallas as pl  # type: ignore[no-redef]


class HardwareSpec(NamedTuple):
  """Ideal single-chip limits, in decimal SI units (matches Lecture 9).

  Attributes:
    peak_flops_per_s: Dense BF16 FLOPs per second.
    hbm_bw_bytes_per_s: HBM bytes per second.
  """

  peak_flops_per_s: float
  hbm_bw_bytes_per_s: float


H100_SXM = HardwareSpec(989e12, 3.35e12)
TPU_V5P = HardwareSpec(459e12, 2.765e12)


# 11.1: First Pallas kernels with interpret=True.
def _add_vectors_kernel(x_ref: Any, y_ref: Any, o_ref: Any) -> None:
  o_ref[...] = x_ref[...] + y_ref[...]


def add_vectors_pallas(
    x: jax.Array,
    y: jax.Array,
    block_size: int = 128,
    interpret: bool = True,
) -> jax.Array:
  """Computes elementwise `x + y` for 1D arrays divisible by `block_size`.

  Use `pl.pallas_call` with `grid=(n // block_size,)` and
  `pl.BlockSpec(block_shape=(block_size,), index_map=lambda i: (i,))`.
  Reject mismatched shapes, non-1D inputs, or non-divisible sizes with
  ValueError.
  """
  if x.ndim != 1 or x.shape != y.shape:
    raise ValueError('Expected matching 1D arrays')
  n = x.shape[0]
  if block_size <= 0 or n == 0 or n % block_size != 0:
    raise ValueError('Length must be positive and divisible by block_size')
  spec = pl.BlockSpec(block_shape=(block_size,), index_map=lambda i: (i,))
  return pl.pallas_call(
      _add_vectors_kernel,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      grid=(n // block_size,),
      in_specs=[spec, spec],
      out_specs=spec,
      interpret=interpret,
  )(x, y)


def _swiglu_kernel(gate_ref: Any, up_ref: Any, o_ref: Any) -> None:
  g = gate_ref[...].astype(jnp.float32)
  u = up_ref[...].astype(jnp.float32)
  o_ref[...] = (jax.nn.silu(g) * u).astype(o_ref.dtype)


def fused_swiglu_pallas(
    gate: jax.Array,
    up: jax.Array,
    block_m: int = 8,
    block_n: int = 128,
    interpret: bool = True,
) -> jax.Array:
  """Computes `silu(gate) * up` in one 2D tiled Pallas kernel.

  Promote `gate` and `up` to `float32` inside the kernel, compute
  `jax.nn.silu(gate) * up`, and cast back to `gate.dtype`. Reject non-2D,
  mismatched, or non-divisible inputs with ValueError.
  """
  if gate.ndim != 2 or gate.shape != up.shape:
    raise ValueError('Expected matching 2D gate and up arrays')
  m, n = gate.shape
  if (
      block_m <= 0
      or block_n <= 0
      or m == 0
      or n == 0
      or m % block_m != 0
      or n % block_n != 0
  ):
    raise ValueError('Shape must be positive and divisible by (block_m, block_n)')
  spec = pl.BlockSpec(block_shape=(block_m, block_n), index_map=lambda i, j: (i, j))
  return pl.pallas_call(
      _swiglu_kernel,
      out_shape=jax.ShapeDtypeStruct(gate.shape, gate.dtype),
      grid=(m // block_m, n // block_n),
      in_specs=[spec, spec],
      out_specs=spec,
      interpret=interpret,
  )(gate, up)


def _rmsnorm_kernel(x_ref: Any, w_ref: Any, o_ref: Any, *, eps: float) -> None:
  x = x_ref[...].astype(jnp.float32)
  w = w_ref[...].astype(jnp.float32)
  mean_sq = jnp.mean(x * x, axis=-1, keepdims=True)
  y = x * jax.lax.rsqrt(mean_sq + eps) * w[None, :]
  o_ref[...] = y.astype(o_ref.dtype)


def rmsnorm_pallas(
    x: jax.Array,
    w: jax.Array,
    block_m: int = 8,
    eps: float = 1e-6,
    interpret: bool = True,
) -> jax.Array:
  """Computes row-wise RMSNorm over 2D `x[M, D]` and 1D `w[D]`.

  Keep `w` loop-invariant (`pl.BlockSpec(block_shape=(D,), index_map=lambda i:
  (0,))`), accumulate mean-square in `float32`, multiply by `rsqrt(ms + eps)`
  and `w`, and cast back to `x.dtype`. Reject invalid shapes or `M % block_m
  != 0` with ValueError.
  """
  if x.ndim != 2 or w.ndim != 1 or x.shape[1] != w.shape[0]:
    raise ValueError('Expected x[M, D] and w[D] with matching D')
  m, d = x.shape
  if block_m <= 0 or m == 0 or d == 0 or m % block_m != 0:
    raise ValueError('M must be positive and divisible by block_m')
  return pl.pallas_call(
      functools.partial(_rmsnorm_kernel, eps=float(eps)),
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      grid=(m // block_m,),
      in_specs=[
          pl.BlockSpec(block_shape=(block_m, d), index_map=lambda i: (i, 0)),
          pl.BlockSpec(block_shape=(d,), index_map=lambda i: (0,)),
      ],
      out_specs=pl.BlockSpec(
          block_shape=(block_m, d), index_map=lambda i: (i, 0)
      ),
      interpret=interpret,
  )(x, w)


# 11.2: Blocked matmul kernel in Pallas and scratchpad sizing.
def _matmul_kernel(x_ref: Any, y_ref: Any, o_ref: Any) -> None:
  @pl.when(pl.program_id(2) == 0)
  def _init():
    o_ref[...] = jnp.zeros(o_ref.shape, dtype=o_ref.dtype)

  o_ref[...] = o_ref[...] + jnp.dot(
      x_ref[...], y_ref[...], preferred_element_type=jnp.float32
  )


def matmul_pallas(
    x: jax.Array,
    y: jax.Array,
    bm: int = 16,
    bn: int = 16,
    bk: int = 16,
    interpret: bool = True,
) -> jax.Array:
  """Computes `x @ y` for `x[M, K]` and `y[K, N]` on a 3D reduction grid.

  Use `grid=(M // bm, N // bn, K // bk)` with `out_shape` in `float32` and an
  output `BlockSpec` independent of `k` (`index_map=lambda i, j, k: (i, j)`).
  Zero `o_ref` with `@pl.when(pl.program_id(2) == 0)`, accumulate
  `jnp.dot(x_ref[...], y_ref[...], preferred_element_type=jnp.float32)`, and
  cast the result back to `x.dtype` outside `pallas_call`.
  """
  if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[0]:
    raise ValueError('Expected x[M, K] and y[K, N] with matching K')
  m, k = x.shape
  _, n = y.shape
  if (
      min(bm, bn, bk, m, n, k) <= 0
      or m % bm != 0
      or n % bn != 0
      or k % bk != 0
  ):
    raise ValueError('Matrix dims must be positive and divisible by (bm, bn, bk)')
  out_f32 = pl.pallas_call(
      _matmul_kernel,
      out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
      grid=(m // bm, n // bn, k // bk),
      in_specs=[
          pl.BlockSpec(block_shape=(bm, bk), index_map=lambda i, j, kk: (i, kk)),
          pl.BlockSpec(block_shape=(bk, bn), index_map=lambda i, j, kk: (kk, j)),
      ],
      out_specs=pl.BlockSpec(
          block_shape=(bm, bn), index_map=lambda i, j, kk: (i, j)
      ),
      interpret=interpret,
  )(x, y)
  return out_f32.astype(x.dtype)


def matmul_scratchpad_bytes(
    bm: int,
    bn: int,
    bk: int,
    input_bytes: int = 2,
    accum_bytes: int = 4,
    double_buffer_inputs: bool = True,
) -> int:
  """Returns on-chip scratchpad bytes for one `(bm, bn, bk)` matmul tile.

  Computes `buf * (bm * bk + bk * bn) * input_bytes + bm * bn * accum_bytes`
  where `buf = 2` if `double_buffer_inputs` else `1`. Reject nonpositive inputs.
  """
  if min(bm, bn, bk, input_bytes, accum_bytes) <= 0:
    raise ValueError('Tile dimensions and byte widths must be positive')
  buf = 2 if double_buffer_inputs else 1
  return buf * (bm * bk + bk * bn) * input_bytes + bm * bn * accum_bytes


def tile_pipeline_compute_bound(
    bm: int,
    bn: int,
    bk: int,
    spec: HardwareSpec,
    input_bytes: int = 2,
) -> bool:
  """Returns True when one k-step's compute time >= its DMA transfer time.

  Compares `(2 * bm * bn * bk) / spec.peak_flops_per_s` against
  `((bm * bk + bk * bn) * input_bytes) / spec.hbm_bw_bytes_per_s`.
  """
  if min(bm, bn, bk, input_bytes) <= 0:
    raise ValueError('Tile dimensions and input_bytes must be positive')
  if spec.peak_flops_per_s <= 0 or spec.hbm_bw_bytes_per_s <= 0:
    raise ValueError('Hardware rates must be positive')
  t_math = (2.0 * bm * bn * bk) / spec.peak_flops_per_s
  t_dma = ((bm * bk + bk * bn) * input_bytes) / spec.hbm_bw_bytes_per_s
  return bool(t_math >= t_dma)


def choose_best_matmul_tile(
    sram_bytes: int,
    candidates: Sequence[tuple[int, int, int]],
    input_bytes: int = 2,
    accum_bytes: int = 4,
    double_buffer_inputs: bool = True,
) -> tuple[int, int, int] | None:
  """Returns the largest-volume `(bm, bn, bk)` candidate fitting `sram_bytes`.

  Uses `matmul_scratchpad_bytes` to check capacity, returning `None` if no
  candidate fits. Reject negative `sram_bytes` with ValueError.
  """
  if sram_bytes < 0:
    raise ValueError('sram_bytes must be nonnegative')
  fitting = []
  for tile in candidates:
    bm, bn, bk = tile
    used = matmul_scratchpad_bytes(
        bm,
        bn,
        bk,
        input_bytes=input_bytes,
        accum_bytes=accum_bytes,
        double_buffer_inputs=double_buffer_inputs,
    )
    if used <= sram_bytes:
      fitting.append((bm * bn * bk, used, tile))
  if not fitting:
    return None
  return max(fitting)[2]


# 11.3: Pallas FlashAttention forward kernel.
def _flash_fwd_kernel(
    q_ref: Any,
    k_ref: Any,
    v_ref: Any,
    o_ref: Any,
    lse_ref: Any,
    acc_ref: Any,
    m_ref: Any,
    l_ref: Any,
    *,
    block_q: int,
    block_k: int,
    n_kv: int,
    causal: bool,
    scale: float,
) -> None:
  i, j = pl.program_id(0), pl.program_id(1)

  @pl.when(j == 0)
  def _init():
    acc_ref[...] = jnp.zeros(acc_ref.shape, dtype=jnp.float32)
    m_ref[...] = jnp.full(m_ref.shape, -jnp.inf, dtype=jnp.float32)
    l_ref[...] = jnp.zeros(l_ref.shape, dtype=jnp.float32)

  should_run = (j * block_k < (i + 1) * block_q) if causal else True

  @pl.when(should_run)
  def _body():
    q_i = q_ref[...].astype(jnp.float32)
    k_j = k_ref[...].astype(jnp.float32)
    v_j = v_ref[...].astype(jnp.float32)
    s_ij = jnp.dot(q_i, k_j.T, preferred_element_type=jnp.float32) * scale
    if causal:
      q_pos = i * block_q + jnp.arange(block_q)[:, None]
      k_pos = j * block_k + jnp.arange(block_k)[None, :]
      s_ij = jnp.where(k_pos <= q_pos, s_ij, -jnp.inf)
    m_prev = m_ref[...]
    l_prev = l_ref[...]
    m_new = jnp.maximum(m_prev, jnp.max(s_ij, axis=-1, keepdims=True))
    valid = m_new != -jnp.inf
    safe_m = jnp.where(valid, m_new, 0.0)
    alpha = jnp.where(valid, jnp.exp(m_prev - safe_m), 0.0)
    p_tilde = jnp.where(valid, jnp.exp(s_ij - safe_m), 0.0)
    l_ref[...] = alpha * l_prev + jnp.sum(p_tilde, axis=-1, keepdims=True)
    acc_ref[...] = alpha * acc_ref[...] + jnp.dot(
        p_tilde, v_j, preferred_element_type=jnp.float32
    )
    m_ref[...] = m_new

  @pl.when(j == n_kv - 1)
  def _finalize():
    o_ref[...] = (acc_ref[...] / l_ref[...]).astype(o_ref.dtype)
    lse_ref[...] = m_ref[...] + jnp.log(l_ref[...])


def flash_pallas_fwd_head(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    block_q: int = 32,
    block_k: int = 32,
    causal: bool = True,
    scale: float | None = None,
    interpret: bool = True,
) -> tuple[jax.Array, jax.Array]:
  """Single-head Pallas FlashAttention forward pass for `[L, d_h]` inputs.

  Run `pl.pallas_call` on `grid=(L // block_q, L // block_k)`. Keep `q_ref`
  invariant to `j`. Store running `float32` `acc` as `(block_q, d_h)` and
  `m`, `l` as `(block_q, 1)` columns in `j`-invariant output buffers (so the
  kernel is portable under `interpret=True`). Initialize on `j == 0`, skip
  strictly upper causal tiles (`j * block_k >= (i + 1) * block_q`) with
  `@pl.when`, and write `out = acc / l` and `lse = m + log(l)` on
  `j == n_kv - 1`. Return `(out[L, d_h], lse[L])`, dropping the state buffers.
  """
  if q.ndim != 2 or q.shape != k.shape or q.shape != v.shape:
    raise ValueError('Expected matching 2D q, k, v of shape [L, d_h]')
  seq_len, head_dim = q.shape
  if (
      block_q <= 0
      or block_k <= 0
      or seq_len == 0
      or seq_len % block_q != 0
      or seq_len % block_k != 0
  ):
    raise ValueError('seq_len must be positive and divisible by block_q/block_k')
  n_q = seq_len // block_q
  n_kv = seq_len // block_k
  scale_val = float(head_dim ** -0.5 if scale is None else scale)
  q_spec = pl.BlockSpec(block_shape=(block_q, head_dim), index_map=lambda i, j: (i, 0))
  kv_spec = pl.BlockSpec(block_shape=(block_k, head_dim), index_map=lambda i, j: (j, 0))
  col_spec = pl.BlockSpec(block_shape=(block_q, 1), index_map=lambda i, j: (i, 0))
  kernel = functools.partial(
      _flash_fwd_kernel,
      block_q=block_q,
      block_k=block_k,
      n_kv=n_kv,
      causal=causal,
      scale=scale_val,
  )
  out, lse_col, _, _, _ = pl.pallas_call(
      kernel,
      out_shape=(
          jax.ShapeDtypeStruct((seq_len, head_dim), q.dtype),
          jax.ShapeDtypeStruct((seq_len, 1), jnp.float32),
          jax.ShapeDtypeStruct((seq_len, head_dim), jnp.float32),
          jax.ShapeDtypeStruct((seq_len, 1), jnp.float32),
          jax.ShapeDtypeStruct((seq_len, 1), jnp.float32),
      ),
      grid=(n_q, n_kv),
      in_specs=(q_spec, kv_spec, kv_spec),
      out_specs=(q_spec, col_spec, q_spec, col_spec, col_spec),
      interpret=interpret,
  )(q, k, v)
  return out, jnp.squeeze(lse_col, axis=-1)


def flash_pallas_fwd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    block_q: int = 32,
    block_k: int = 32,
    causal: bool = True,
    scale: float | None = None,
    interpret: bool = True,
) -> tuple[jax.Array, jax.Array]:
  """Batched Pallas FlashAttention forward pass for `[B, H, L, d_h]` inputs.

  Vmaps `flash_pallas_fwd_head` over batch `B` and head `H`. Returns
  `(out[B, H, L, d_h], lse[B, H, L])`.
  """
  head_fn = functools.partial(
      flash_pallas_fwd_head,
      block_q=block_q,
      block_k=block_k,
      causal=causal,
      scale=scale,
      interpret=interpret,
  )
  return jax.vmap(jax.vmap(head_fn))(q, k, v)


def flash_pallas_fwd_gqa(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    block_q: int = 32,
    block_k: int = 32,
    causal: bool = True,
    scale: float | None = None,
    interpret: bool = True,
) -> tuple[jax.Array, jax.Array]:
  """Grouped-query Pallas FlashAttention forward pass for `H_kv <= H_q`.

  Accepts `q[B, H_q, L, d_h]` and `k, v[B, H_kv, L, d_h]` with `H_q % H_kv == 0`
  without duplicating `k` or `v`. Returns `(out[B, H_q, L, d_h], lse[B, H_q, L])`.
  """
  batch, h_q, seq_len, head_dim = q.shape
  h_kv = k.shape[1]
  if h_kv <= 0 or h_q % h_kv != 0:
    raise ValueError('n_q_heads must be divisible by positive n_kv_heads')
  group = h_q // h_kv
  q_grouped = q.reshape(batch, h_kv, group, seq_len, head_dim)
  head_fn = functools.partial(
      flash_pallas_fwd_head,
      block_q=block_q,
      block_k=block_k,
      causal=causal,
      scale=scale,
      interpret=interpret,
  )
  group_fn = jax.vmap(head_fn, in_axes=(0, None, None))
  out, lse = jax.vmap(jax.vmap(group_fn))(q_grouped, k, v)
  return out.reshape(batch, h_q, seq_len, head_dim), lse.reshape(
      batch, h_q, seq_len
  )


# Provided standalone helper from Lecture 10 for Exercise 11.4.
def flash_bwd_head(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    out: jax.Array,
    lse: jax.Array,
    do: jax.Array,
    block_q: int = 32,
    block_k: int = 32,
    causal: bool = True,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Provided Lecture 10 single-head recomputing backward helper."""
  seq_len, head_dim = q.shape
  scale_val = head_dim ** -0.5 if scale is None else scale
  n_q = seq_len // block_q
  n_kv = seq_len // block_k
  d_vec = jnp.sum(do.astype(jnp.float32) * out.astype(jnp.float32), axis=-1)
  q_blocks = q.reshape(n_q, block_q, head_dim)
  do_blocks = do.reshape(n_q, block_q, head_dim)
  lse_blocks = lse.astype(jnp.float32).reshape(n_q, block_q)
  d_blocks = d_vec.reshape(n_q, block_q)
  k_blocks = k.reshape(n_kv, block_k, head_dim)
  v_blocks = v.reshape(n_kv, block_k, head_dim)
  q_idx = jnp.arange(n_q)

  def kv_step(dq_blocks: jax.Array, j: jax.Array):
    k_j, v_j = k_blocks[j], v_blocks[j]
    k_pos = j * block_k + jnp.arange(block_k)[None, :]

    def q_step(carry: tuple[jax.Array, jax.Array, jax.Array], i: jax.Array):
      dk_j, dv_j, dq_acc = carry
      q_i, do_i = q_blocks[i], do_blocks[i]
      lse_i, d_i = lse_blocks[i], d_blocks[i]
      s_ij = (
          jnp.einsum('qd,kd->qk', q_i, k_j, preferred_element_type=jnp.float32)
          * scale_val
      )
      if causal:
        q_pos = i * block_q + jnp.arange(block_q)[:, None]
        mask = k_pos <= q_pos
        p_ij = jnp.where(
            mask, jnp.exp(jnp.where(mask, s_ij - lse_i[:, None], -jnp.inf)), 0.0
        )
      else:
        p_ij = jnp.exp(s_ij - lse_i[:, None])
      dv_j = dv_j + jnp.einsum(
          'qk,qd->kd', p_ij, do_i, preferred_element_type=jnp.float32
      )
      dp_ij = jnp.einsum(
          'qd,kd->qk', do_i, v_j, preferred_element_type=jnp.float32
      )
      ds_ij = p_ij * (dp_ij - d_i[:, None])
      dq_acc = dq_acc.at[i].add(
          jnp.einsum('qk,kd->qd', ds_ij, k_j, preferred_element_type=jnp.float32)
          * scale_val
      )
      dk_j = (
          dk_j
          + jnp.einsum(
              'qk,qd->kd', ds_ij, q_i, preferred_element_type=jnp.float32
          )
          * scale_val
      )
      return (dk_j, dv_j, dq_acc), None

    init_kv = (
        jnp.zeros((block_k, head_dim), dtype=jnp.float32),
        jnp.zeros((block_k, head_dim), dtype=jnp.float32),
        dq_blocks,
    )
    (dk_j, dv_j, dq_blocks), _ = jax.lax.scan(q_step, init_kv, q_idx)
    return dq_blocks, (dk_j, dv_j)

  init_dq = jnp.zeros((n_q, block_q, head_dim), dtype=jnp.float32)
  dq_blocks, (dk_blocks, dv_blocks) = jax.lax.scan(
      kv_step, init_dq, jnp.arange(n_kv)
  )
  return (
      dq_blocks.reshape(seq_len, head_dim).astype(q.dtype),
      dk_blocks.reshape(seq_len, head_dim).astype(k.dtype),
      dv_blocks.reshape(seq_len, head_dim).astype(v.dtype),
  )


# 11.4: Wiring jax.custom_vjp and roofline verification.
@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7))
def flash_pallas_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    block_q: int = 32,
    block_k: int = 32,
    causal: bool = True,
    scale: float | None = None,
    interpret: bool = True,
) -> jax.Array:
  """Pallas FlashAttention wrapped in `@jax.custom_vjp`.

  Decorate with `@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5,
  6, 7))`. `_fwd` calls `flash_pallas_fwd` and saves `(q, k, v, out, lse)`.
  `_bwd` vmaps `flash_bwd_head` over `(B, H)`. Returns only `out[B, H, L, d_h]`.
  """
  out, _ = flash_pallas_fwd(q, k, v, block_q, block_k, causal, scale, interpret)
  return out


def _flash_pallas_attention_fwd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    block_q: int,
    block_k: int,
    causal: bool,
    scale: float | None,
    interpret: bool,
):
  out, lse = flash_pallas_fwd(
      q, k, v, block_q, block_k, causal, scale, interpret
  )
  return out, (q, k, v, out, lse)


def _flash_pallas_attention_bwd(
    block_q: int,
    block_k: int,
    causal: bool,
    scale: float | None,
    interpret: bool,
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    do: jax.Array,
):
  del interpret
  q, k, v, out, lse = res
  bwd_fn = functools.partial(
      flash_bwd_head,
      block_q=block_q,
      block_k=block_k,
      causal=causal,
      scale=scale,
  )
  return jax.vmap(jax.vmap(bwd_fn))(q, k, v, out, lse, do)


flash_pallas_attention.defvjp(
    _flash_pallas_attention_fwd, _flash_pallas_attention_bwd
)


def flash_kernel_tflops(
    batch: int,
    heads: int,
    seq_len: int,
    head_dim: int,
    elapsed_s: float,
    causal: bool = True,
) -> float:
  """Returns achieved forward attention TFLOP/s.

  Computes `(4 * B * H * L^2 * d_h * (0.5 if causal else 1.0)) / (elapsed_s *
  1e12)`. Reject nonpositive arguments with ValueError.
  """
  if (
      min(batch, heads, seq_len, head_dim) <= 0
      or not math.isfinite(elapsed_s)
      or elapsed_s <= 0
  ):
    raise ValueError('All dimensions and elapsed_s must be positive')
  factor = 0.5 if causal else 1.0
  flops = 4.0 * batch * heads * (seq_len ** 2) * head_dim * factor
  return flops / (elapsed_s * 1e12)


def check_tpu_tile_alignment(
    block_shape: Sequence[int | None], sublanes: int = 8, lanes: int = 128
) -> bool:
  """Returns True if the last two non-None dims are multiples of (8, 128).

  Ignores squeezed `None` entries when locating the last two dimensions.
  Returns False if fewer than two non-None dimensions remain or either is
  nonpositive or unaligned.
  """
  if min(sublanes, lanes) <= 0:
    raise ValueError('sublanes and lanes must be positive')
  dims = [d for d in block_shape if d is not None]
  if len(dims) < 2:
    return False
  return (
      dims[-2] > 0
      and dims[-1] > 0
      and dims[-2] % sublanes == 0
      and dims[-1] % lanes == 0
  )


def _reference_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    causal: bool,
    scale: float | None,
) -> jax.Array:
  scale_val = q.shape[-1] ** -0.5 if scale is None else scale
  scores = (
      jnp.einsum('bhqd,bhkd->bhqk', q, k, preferred_element_type=jnp.float32)
      * scale_val
  )
  if causal:
    mask = jnp.tril(jnp.ones((q.shape[-2], q.shape[-2]), dtype=jnp.bool_))
    scores = jnp.where(mask[None, None], scores, -jnp.inf)
  weights = jax.nn.softmax(scores, axis=-1)
  return jnp.einsum(
      'bhqk,bhkd->bhqd', weights, v, preferred_element_type=jnp.float32
  ).astype(q.dtype)


def _median_s(fn, warmup: int, iters: int) -> float:
  for _ in range(warmup):
    jax.block_until_ready(fn())
  times = []
  for _ in range(iters):
    t0 = time.perf_counter()
    jax.block_until_ready(fn())
    times.append(time.perf_counter() - t0)
  return float(statistics.median(times))


def benchmark_flash_vs_pallas(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    block_q: int = 32,
    block_k: int = 32,
    causal: bool = True,
    scale: float | None = None,
    interpret: bool = True,
    warmup: int = 1,
    iters: int = 3,
) -> Mapping[str, float]:
  """Benchmarks jitted reference attention against `flash_pallas_fwd`.

  Uses `jax.block_until_ready` and median wall-clock duration, returning
  `{'reference_s': ..., 'pallas_s': ..., 'speedup': reference_s / pallas_s}`.
  (Meaningful speedups appear only on a compiled accelerator backend.)
  """
  if warmup < 0 or iters < 1:
    raise ValueError('Expected warmup >= 0 and iters >= 1')
  ref_jit = jax.jit(lambda a, b, c: _reference_attention(a, b, c, causal, scale))
  pl_jit = jax.jit(
      lambda a, b, c: flash_pallas_fwd(
          a, b, c, block_q, block_k, causal, scale, interpret
      )
  )
  ref_s = _median_s(lambda: ref_jit(q, k, v), max(1, warmup), iters)
  pl_s = _median_s(lambda: pl_jit(q, k, v), max(1, warmup), iters)
  return {'reference_s': ref_s, 'pallas_s': pl_s, 'speedup': ref_s / pl_s}
