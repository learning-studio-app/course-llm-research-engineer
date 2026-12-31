"""Lecture 11: starter exercises for Pallas kernels (CPU interpret=True)."""

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp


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
  raise NotImplementedError('add_vectors_pallas')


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
  raise NotImplementedError('fused_swiglu_pallas')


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
  raise NotImplementedError('rmsnorm_pallas')


# 11.2: Blocked matmul kernel in Pallas and scratchpad sizing.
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
  raise NotImplementedError('matmul_pallas')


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
  raise NotImplementedError('matmul_scratchpad_bytes')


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
  raise NotImplementedError('tile_pipeline_compute_bound')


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
  raise NotImplementedError('choose_best_matmul_tile')


# 11.3: Pallas FlashAttention forward kernel.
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
  raise NotImplementedError('flash_pallas_fwd_head')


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
  raise NotImplementedError('flash_pallas_fwd')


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
  raise NotImplementedError('flash_pallas_fwd_gqa')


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
  raise NotImplementedError('flash_pallas_attention')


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
  raise NotImplementedError('flash_kernel_tflops')


def check_tpu_tile_alignment(
    block_shape: Sequence[int | None], sublanes: int = 8, lanes: int = 128
) -> bool:
  """Returns True if the last two non-None dims are multiples of (8, 128).

  Ignores squeezed `None` entries when locating the last two dimensions.
  Returns False if fewer than two non-None dimensions remain or either is
  nonpositive or unaligned.
  """
  raise NotImplementedError('check_tpu_tile_alignment')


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
  raise NotImplementedError('benchmark_flash_vs_pallas')
