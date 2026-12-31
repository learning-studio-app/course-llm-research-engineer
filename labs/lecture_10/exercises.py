"""Lecture 10: starter exercises for FlashAttention and online softmax."""

import jax

OnlineState = tuple[jax.Array, jax.Array, jax.Array]


# 10.1: Streaming online softmax and exact log-sum-exp.
def online_softmax_update(
    m_prev: jax.Array,
    l_prev: jax.Array,
    acc_prev: jax.Array,
    x_block: jax.Array,
    v_block: jax.Array,
) -> OnlineState:
  """Performs one unnormalized online-softmax merge over a single block.

  Merges `x_block` (`[B_r, B_c]`) and `v_block` (`[B_c, d]`) into running
  `float32` state `(m_prev[B_r], l_prev[B_r], acc_prev[B_r, d])`. Guard
  `exp(m_prev - m_new)` and `exp(x_block - m_new)` when `m_new == -jnp.inf`
  so all-masked blocks never emit NaN. Returns `(m_new, l_new, acc_new)` in
  `float32`.
  """
  raise NotImplementedError('online_softmax_update')


def online_weighted_sum(
    x: jax.Array, v: jax.Array, block_size: int
) -> tuple[jax.Array, jax.Array]:
  """Computes `(softmax(x, axis=-1) @ v, logsumexp(x, axis=-1))` in blocks.

  Splits the last axis of `x` (`[M, N]`) and first axis of `v` (`[N, d]`) into
  chunks of `block_size`, folds with `jax.lax.scan` calling
  `online_softmax_update`, and divides `acc / l[:, None]` once at the end.
  Reject non-divisible `N` or invalid shapes/block_size with ValueError.
  """
  raise NotImplementedError('online_weighted_sum')


def online_logsumexp(x: jax.Array, block_size: int) -> jax.Array:
  """Computes exact row-wise log-sum-exp over `x` (`[M, N]`) in blocks."""
  raise NotImplementedError('online_logsumexp')


def merge_online_states(
    state_a: OnlineState, state_b: OnlineState
) -> OnlineState:
  """Associatively merges two `(m, l, acc)` online-softmax states in float32.

  Both states share the same row count `B_r` and value width `d`, with
  `m[B_r]`, `l[B_r]`, `acc[B_r, d]`. Guard against `m_new == -jnp.inf`.
  """
  raise NotImplementedError('merge_online_states')


# 10.2: Exact tiled forward attention in pure JAX.
def reference_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    causal: bool = True,
    scale: float | None = None,
) -> jax.Array:
  """Computes exact `softmax((q @ k^T) * scale) @ v` for `[B, H, L, d_h]`.

  Computes scores and softmax in `float32` and casts the output back to
  `q.dtype`. When `scale` is None, defaults to `head_dim ** -0.5`.
  """
  raise NotImplementedError('reference_attention')


def flash_fwd_head(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    block_q: int = 32,
    block_k: int = 32,
    causal: bool = True,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Single-head FA-2 tiled forward pass for `[L, d_h]` inputs.

  Uses outer `jax.vmap` over query blocks of size `block_q` and inner
  `jax.lax.scan` over KV blocks of size `block_k`, reusing
  `online_softmax_update`. Assumes `L` is divisible by `block_q` and `block_k`.
  Returns `(out[L, d_h], lse[L])` with `out.dtype == q.dtype` and `lse` in
  `float32`.
  """
  raise NotImplementedError('flash_fwd_head')


def flash_fwd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    block_q: int = 32,
    block_k: int = 32,
    causal: bool = True,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Batched FA-2 tiled forward pass for `[B, H, L, d_h]` inputs.

  Applies `flash_fwd_head` across batch `B` and head `H` with `jax.vmap`.
  Returns `(out[B, H, L, d_h], lse[B, H, L])`.
  """
  raise NotImplementedError('flash_fwd')


def flash_fwd_gqa(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    block_q: int = 32,
    block_k: int = 32,
    causal: bool = True,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Grouped-query tiled forward pass without duplicating `k` or `v`.

  Accepts `q[B, H_q, L, d_h]` and `k, v[B, H_kv, L, d_h]` where `H_q` is a
  multiple of `H_kv`. Reshapes `q` to `[B, H_kv, H_q // H_kv, L, d_h]` and
  vmaps over the query-head group sharing each KV head. Returns `(out, lse)`
  of shapes `[B, H_q, L, d_h]` and `[B, H_q, L]`.
  """
  raise NotImplementedError('flash_fwd_gqa')


# 10.3: Recomputing backward pass with jax.custom_vjp.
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
  """Single-head recomputing backward pass for `[L, d_h]` tensors.

  Precomputes `d_vec = sum(do * out, axis=-1)` in `float32`, then runs an outer
  `jax.lax.scan` over KV blocks `j` and an inner `jax.lax.scan` over Q blocks
  `i`, recomputing `s_ij` and `p_ij = exp(s_ij - lse_i[:, None])` per tile.
  Returns `(dq, dk, dv)` cast back to `(q.dtype, k.dtype, v.dtype)`.
  """
  raise NotImplementedError('flash_bwd_head')


def flash_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    block_q: int = 32,
    block_k: int = 32,
    causal: bool = True,
    scale: float | None = None,
) -> jax.Array:
  """Exact tiled attention with a recomputing `jax.custom_vjp`.

  Decorate with `@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6))`
  and register `_fwd` (returning `out, (q, k, v, out, lse)`) and `_bwd`
  (returning `(dq, dk, dv)` via vmapped `flash_bwd_head`). Returns only `out`
  of shape `[B, H, L, d_h]`.
  """
  raise NotImplementedError('flash_attention')


def flash_attention_with_bias(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    block_q: int = 32,
    block_k: int = 32,
    causal: bool = True,
    scale: float | None = None,
) -> jax.Array:
  """Exact tiled attention with an additive score `bias` and `custom_vjp`.

  `bias` is broadcastable to `[B, H, L, L]` and added to scaled `q @ k^T`
  before causal masking and softmax. Supports gradients w.r.t. `(q, k, v, bias)`.
  """
  raise NotImplementedError('flash_attention_with_bias')


# 10.4: IO-cost calculator, SRAM sizing and causal block skipping.
def flash_block_sizes(
    sram_bytes: int, head_dim: int, bytes_per_elem: int = 2
) -> tuple[int, int]:
  """Returns `(b_r, b_c)` SRAM block sizes following Dao et al.

  Sets `m_elems = sram_bytes // bytes_per_elem`,
  `b_c = max(1, ceil(m_elems / (4 * head_dim)))`, and
  `b_r = min(b_c, head_dim)`. Reject nonpositive arguments with ValueError.
  """
  raise NotImplementedError('flash_block_sizes')


def standard_attn_hbm_bytes(
    seq_len: int, head_dim: int, bytes_per_elem: int = 2
) -> int:
  """Returns single-head forward HBM bytes for standard attention.

  Counts `(4 * L * d_h + 4 * L^2) * bytes_per_elem` (Q, K, V, O once plus four
  passes over L x L for S and P). Reject nonpositive arguments with ValueError.
  """
  raise NotImplementedError('standard_attn_hbm_bytes')


def flash_attn_hbm_bytes(
    seq_len: int, head_dim: int, b_r: int, b_c: int, bytes_per_elem: int = 2
) -> int:
  """Returns single-head FA-2 forward HBM bytes.

  Counts Q read once, O written once, K and V read `T_r = ceil(L / b_r)` times
  at `bytes_per_elem`, plus fp32 `lse` written once (`4 * L` bytes). Reject
  nonpositive arguments with ValueError.
  """
  raise NotImplementedError('flash_attn_hbm_bytes')


def causal_tile_counts(
    seq_len: int, block_q: int, block_k: int
) -> tuple[int, int, int]:
  """Counts `(full_valid, diagonal_masked, skipped)` causal tiles.

  Across `0 <= i < ceil(L / block_q)` and `0 <= j < ceil(L / block_k)`:
  - `skipped`: `j * block_k >= (i + 1) * block_q`
  - `full_valid`: `(j + 1) * block_k - 1 <= i * block_q`
  - `diagonal_masked`: otherwise.
  Reject nonpositive arguments with ValueError.
  """
  raise NotImplementedError('causal_tile_counts')


def flash_training_flop_ratio(include_recompute: bool = True) -> float:
  """Returns FlashAttention vs standard training attention matmul FLOP ratio.

  Standard attention runs 12 * L^2 * d_h matmul FLOPs (4 fwd + 8 bwd);
  recomputing S adds 2 * L^2 * d_h in backward (14 / 12 when `include_recompute`
  is True, else 1.0).
  """
  raise NotImplementedError('flash_training_flop_ratio')
