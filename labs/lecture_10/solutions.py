"""Lecture 10: reference solutions for FlashAttention and online softmax."""

import functools
import math

import jax
import jax.numpy as jnp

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
  m_prev_f32 = m_prev.astype(jnp.float32)
  l_prev_f32 = l_prev.astype(jnp.float32)
  acc_prev_f32 = acc_prev.astype(jnp.float32)
  x_f32 = x_block.astype(jnp.float32)
  v_f32 = v_block.astype(jnp.float32)

  m_new = jnp.maximum(m_prev_f32, jnp.max(x_f32, axis=-1))
  valid = m_new != -jnp.inf
  safe_m = jnp.where(valid, m_new, 0.0)
  alpha = jnp.where(valid, jnp.exp(m_prev_f32 - safe_m), 0.0)
  p_tilde = jnp.where(valid[:, None], jnp.exp(x_f32 - safe_m[:, None]), 0.0)
  l_new = alpha * l_prev_f32 + jnp.sum(p_tilde, axis=-1)
  acc_new = alpha[:, None] * acc_prev_f32 + jnp.einsum(
      'qk,kd->qd', p_tilde, v_f32, preferred_element_type=jnp.float32
  )
  return m_new, l_new, acc_new


def online_weighted_sum(
    x: jax.Array, v: jax.Array, block_size: int
) -> tuple[jax.Array, jax.Array]:
  """Computes `(softmax(x, axis=-1) @ v, logsumexp(x, axis=-1))` in blocks.

  Splits the last axis of `x` (`[M, N]`) and first axis of `v` (`[N, d]`) into
  chunks of `block_size`, folds with `jax.lax.scan` calling
  `online_softmax_update`, and divides `acc / l[:, None]` once at the end.
  Reject non-divisible `N` or invalid shapes/block_size with ValueError.
  """
  if x.ndim != 2 or v.ndim != 2 or x.shape[1] != v.shape[0]:
    raise ValueError('Expected x[M, N] and v[N, d] with matching N')
  rows, cols = x.shape
  width = v.shape[1]
  if block_size <= 0 or cols == 0 or cols % block_size != 0:
    raise ValueError('N must be positive and divisible by positive block_size')
  n_blocks = cols // block_size
  x_blocks = jnp.swapaxes(x.reshape(rows, n_blocks, block_size), 0, 1)
  v_blocks = v.reshape(n_blocks, block_size, width)

  init = (
      jnp.full((rows,), -jnp.inf, dtype=jnp.float32),
      jnp.zeros((rows,), dtype=jnp.float32),
      jnp.zeros((rows, width), dtype=jnp.float32),
  )

  def step(carry: OnlineState, block: tuple[jax.Array, jax.Array]):
    xb, vb = block
    return online_softmax_update(*carry, xb, vb), None

  (m_f, l_f, acc_f), _ = jax.lax.scan(step, init, (x_blocks, v_blocks))
  return acc_f / l_f[:, None], m_f + jnp.log(l_f)


def online_logsumexp(x: jax.Array, block_size: int) -> jax.Array:
  """Computes exact row-wise log-sum-exp over `x` (`[M, N]`) in blocks."""
  if x.ndim != 2:
    raise ValueError('Expected 2D x[M, N]')
  dummy_v = jnp.zeros((x.shape[1], 1), dtype=jnp.float32)
  _, lse = online_weighted_sum(x, dummy_v, block_size)
  return lse


def merge_online_states(
    state_a: OnlineState, state_b: OnlineState
) -> OnlineState:
  """Associatively merges two `(m, l, acc)` online-softmax states in float32.

  Both states share the same row count `B_r` and value width `d`, with
  `m[B_r]`, `l[B_r]`, `acc[B_r, d]`. Guard against `m_new == -jnp.inf`.
  """
  m_a, l_a, acc_a = (t.astype(jnp.float32) for t in state_a)
  m_b, l_b, acc_b = (t.astype(jnp.float32) for t in state_b)
  m_new = jnp.maximum(m_a, m_b)
  valid = m_new != -jnp.inf
  safe_m = jnp.where(valid, m_new, 0.0)
  w_a = jnp.where(valid, jnp.exp(m_a - safe_m), 0.0)
  w_b = jnp.where(valid, jnp.exp(m_b - safe_m), 0.0)
  l_new = w_a * l_a + w_b * l_b
  acc_new = w_a[:, None] * acc_a + w_b[:, None] * acc_b
  return m_new, l_new, acc_new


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
  head_dim = q.shape[-1]
  scale_val = head_dim ** -0.5 if scale is None else scale
  scores = (
      jnp.einsum('bhqd,bhkd->bhqk', q, k, preferred_element_type=jnp.float32)
      * scale_val
  )
  if causal:
    seq_len = q.shape[-2]
    mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
    scores = jnp.where(mask[None, None, :, :], scores, -jnp.inf)
  weights = jax.nn.softmax(scores, axis=-1)
  out = jnp.einsum(
      'bhqk,bhkd->bhqd', weights, v, preferred_element_type=jnp.float32
  )
  return out.astype(q.dtype)


def _check_head_tiles(seq_len: int, block_q: int, block_k: int) -> None:
  if (
      block_q <= 0
      or block_k <= 0
      or seq_len == 0
      or seq_len % block_q != 0
      or seq_len % block_k != 0
  ):
    raise ValueError('seq_len must be positive and divisible by block_q/block_k')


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
  if q.ndim != 2 or q.shape != k.shape or q.shape != v.shape:
    raise ValueError('Expected matching 2D q, k, v of shape [L, d_h]')
  seq_len, head_dim = q.shape
  _check_head_tiles(seq_len, block_q, block_k)
  scale_val = head_dim ** -0.5 if scale is None else scale
  n_q = seq_len // block_q
  n_kv = seq_len // block_k

  q_blocks = q.reshape(n_q, block_q, head_dim)
  k_blocks = k.reshape(n_kv, block_k, head_dim)
  v_blocks = v.reshape(n_kv, block_k, head_dim)
  kv_idx = jnp.arange(n_kv)

  def process_q_block(i: jax.Array) -> tuple[jax.Array, jax.Array]:
    q_i = q_blocks[i]
    q_pos = i * block_q + jnp.arange(block_q)[:, None]

    def kv_step(carry: OnlineState, j: jax.Array):
      k_j, v_j = k_blocks[j], v_blocks[j]
      s_ij = (
          jnp.einsum('qd,kd->qk', q_i, k_j, preferred_element_type=jnp.float32)
          * scale_val
      )
      if causal:
        k_pos = j * block_k + jnp.arange(block_k)[None, :]
        s_ij = jnp.where(k_pos <= q_pos, s_ij, -jnp.inf)
      return online_softmax_update(*carry, s_ij, v_j), None

    init = (
        jnp.full((block_q,), -jnp.inf, dtype=jnp.float32),
        jnp.zeros((block_q,), dtype=jnp.float32),
        jnp.zeros((block_q, head_dim), dtype=jnp.float32),
    )
    (m_f, l_f, acc_f), _ = jax.lax.scan(kv_step, init, kv_idx)
    return (acc_f / l_f[:, None]).astype(q.dtype), m_f + jnp.log(l_f)

  o_blocks, lse_blocks = jax.vmap(process_q_block)(jnp.arange(n_q))
  return o_blocks.reshape(seq_len, head_dim), lse_blocks.reshape(seq_len)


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
  head_fn = functools.partial(
      flash_fwd_head,
      block_q=block_q,
      block_k=block_k,
      causal=causal,
      scale=scale,
  )
  return jax.vmap(jax.vmap(head_fn))(q, k, v)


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
  batch, h_q, seq_len, head_dim = q.shape
  h_kv = k.shape[1]
  if h_kv <= 0 or h_q % h_kv != 0:
    raise ValueError('n_q_heads must be divisible by positive n_kv_heads')
  group = h_q // h_kv
  q_grouped = q.reshape(batch, h_kv, group, seq_len, head_dim)
  head_fn = functools.partial(
      flash_fwd_head,
      block_q=block_q,
      block_k=block_k,
      causal=causal,
      scale=scale,
  )
  group_fn = jax.vmap(head_fn, in_axes=(0, None, None))
  out, lse = jax.vmap(jax.vmap(group_fn))(q_grouped, k, v)
  return out.reshape(batch, h_q, seq_len, head_dim), lse.reshape(
      batch, h_q, seq_len
  )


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
  seq_len, head_dim = q.shape
  _check_head_tiles(seq_len, block_q, block_k)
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
        safe_diff = jnp.where(mask, s_ij - lse_i[:, None], -jnp.inf)
        p_ij = jnp.where(mask, jnp.exp(safe_diff), 0.0)
      else:
        p_ij = jnp.exp(s_ij - lse_i[:, None])

      dv_j = dv_j + jnp.einsum(
          'qk,qd->kd', p_ij, do_i, preferred_element_type=jnp.float32
      )
      dp_ij = jnp.einsum(
          'qd,kd->qk', do_i, v_j, preferred_element_type=jnp.float32
      )
      ds_ij = p_ij * (dp_ij - d_i[:, None])
      dq_i = (
          jnp.einsum('qk,kd->qd', ds_ij, k_j, preferred_element_type=jnp.float32)
          * scale_val
      )
      dq_acc = dq_acc.at[i].add(dq_i)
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


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6))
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
  out, _ = flash_fwd(q, k, v, block_q, block_k, causal, scale)
  return out


def _flash_attention_fwd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    block_q: int,
    block_k: int,
    causal: bool,
    scale: float | None,
):
  out, lse = flash_fwd(q, k, v, block_q, block_k, causal, scale)
  return out, (q, k, v, out, lse)


def _flash_attention_bwd(
    block_q: int,
    block_k: int,
    causal: bool,
    scale: float | None,
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    do: jax.Array,
):
  q, k, v, out, lse = res
  bwd_fn = functools.partial(
      flash_bwd_head,
      block_q=block_q,
      block_k=block_k,
      causal=causal,
      scale=scale,
  )
  return jax.vmap(jax.vmap(bwd_fn))(q, k, v, out, lse, do)


flash_attention.defvjp(_flash_attention_fwd, _flash_attention_bwd)


def _flash_fwd_head_bias(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    block_q: int,
    block_k: int,
    causal: bool,
    scale: float | None,
) -> tuple[jax.Array, jax.Array]:
  seq_len, head_dim = q.shape
  _check_head_tiles(seq_len, block_q, block_k)
  scale_val = head_dim ** -0.5 if scale is None else scale
  n_q = seq_len // block_q
  n_kv = seq_len // block_k
  q_blocks = q.reshape(n_q, block_q, head_dim)
  k_blocks = k.reshape(n_kv, block_k, head_dim)
  v_blocks = v.reshape(n_kv, block_k, head_dim)
  b_blocks = jnp.swapaxes(bias.reshape(n_q, block_q, n_kv, block_k), 1, 2)
  kv_idx = jnp.arange(n_kv)

  def process_q_block(i: jax.Array) -> tuple[jax.Array, jax.Array]:
    q_i = q_blocks[i]
    q_pos = i * block_q + jnp.arange(block_q)[:, None]

    def kv_step(carry: OnlineState, j: jax.Array):
      s_ij = (
          jnp.einsum(
              'qd,kd->qk', q_i, k_blocks[j], preferred_element_type=jnp.float32
          )
          * scale_val
          + b_blocks[i, j].astype(jnp.float32)
      )
      if causal:
        k_pos = j * block_k + jnp.arange(block_k)[None, :]
        s_ij = jnp.where(k_pos <= q_pos, s_ij, -jnp.inf)
      return online_softmax_update(*carry, s_ij, v_blocks[j]), None

    init = (
        jnp.full((block_q,), -jnp.inf, dtype=jnp.float32),
        jnp.zeros((block_q,), dtype=jnp.float32),
        jnp.zeros((block_q, head_dim), dtype=jnp.float32),
    )
    (m_f, l_f, acc_f), _ = jax.lax.scan(kv_step, init, kv_idx)
    return (acc_f / l_f[:, None]).astype(q.dtype), m_f + jnp.log(l_f)

  o_blocks, lse_blocks = jax.vmap(process_q_block)(jnp.arange(n_q))
  return o_blocks.reshape(seq_len, head_dim), lse_blocks.reshape(seq_len)


def _flash_bwd_head_bias(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    out: jax.Array,
    lse: jax.Array,
    do: jax.Array,
    block_q: int,
    block_k: int,
    causal: bool,
    scale: float | None,
):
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
  b_blocks = jnp.swapaxes(bias.reshape(n_q, block_q, n_kv, block_k), 1, 2)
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
          + b_blocks[i, j].astype(jnp.float32)
      )
      if causal:
        q_pos = i * block_q + jnp.arange(block_q)[:, None]
        mask = k_pos <= q_pos
        safe_diff = jnp.where(mask, s_ij - lse_i[:, None], -jnp.inf)
        p_ij = jnp.where(mask, jnp.exp(safe_diff), 0.0)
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
      return (dk_j, dv_j, dq_acc), ds_ij

    init_kv = (
        jnp.zeros((block_k, head_dim), dtype=jnp.float32),
        jnp.zeros((block_k, head_dim), dtype=jnp.float32),
        dq_blocks,
    )
    (dk_j, dv_j, dq_blocks), ds_col = jax.lax.scan(q_step, init_kv, q_idx)
    return dq_blocks, (dk_j, dv_j, ds_col)

  init_dq = jnp.zeros((n_q, block_q, head_dim), dtype=jnp.float32)
  dq_blocks, (dk_blocks, dv_blocks, ds_grid) = jax.lax.scan(
      kv_step, init_dq, jnp.arange(n_kv)
  )
  # ds_grid has shape (n_kv, n_q, block_q, block_k) -> (L, L).
  dbias = jnp.transpose(ds_grid, (1, 2, 0, 3)).reshape(seq_len, seq_len)
  return (
      dq_blocks.reshape(seq_len, head_dim).astype(q.dtype),
      dk_blocks.reshape(seq_len, head_dim).astype(k.dtype),
      dv_blocks.reshape(seq_len, head_dim).astype(v.dtype),
      dbias,
  )


def _reduce_to_shape(grad: jax.Array, target_shape: tuple[int, ...]) -> jax.Array:
  extra = grad.ndim - len(target_shape)
  if extra > 0:
    grad = jnp.sum(grad, axis=tuple(range(extra)))
  keep = tuple(i for i, dim in enumerate(target_shape) if dim == 1 and grad.shape[i] != 1)
  if keep:
    grad = jnp.sum(grad, axis=keep, keepdims=True)
  return grad


@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6, 7))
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
  out, _ = _flash_attention_with_bias_fwd(
      q, k, v, bias, block_q, block_k, causal, scale
  )
  return out


def _flash_attention_with_bias_fwd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    block_q: int,
    block_k: int,
    causal: bool,
    scale: float | None,
):
  bias_full = jnp.broadcast_to(
      bias, (q.shape[0], q.shape[1], q.shape[2], q.shape[2])
  )
  fn = functools.partial(
      _flash_fwd_head_bias,
      block_q=block_q,
      block_k=block_k,
      causal=causal,
      scale=scale,
  )
  out, lse = jax.vmap(jax.vmap(fn))(q, k, v, bias_full)
  return out, (q, k, v, bias, out, lse)


def _flash_attention_with_bias_bwd(
    block_q: int,
    block_k: int,
    causal: bool,
    scale: float | None,
    res,
    do: jax.Array,
):
  q, k, v, bias, out, lse = res
  bias_full = jnp.broadcast_to(
      bias, (q.shape[0], q.shape[1], q.shape[2], q.shape[2])
  )
  fn = functools.partial(
      _flash_bwd_head_bias,
      block_q=block_q,
      block_k=block_k,
      causal=causal,
      scale=scale,
  )
  dq, dk, dv, dbias_full = jax.vmap(jax.vmap(fn))(
      q, k, v, bias_full, out, lse, do
  )
  return dq, dk, dv, _reduce_to_shape(dbias_full, bias.shape).astype(bias.dtype)


flash_attention_with_bias.defvjp(
    _flash_attention_with_bias_fwd, _flash_attention_with_bias_bwd
)


# 10.4: IO-cost calculator, SRAM sizing and causal block skipping.
def flash_block_sizes(
    sram_bytes: int, head_dim: int, bytes_per_elem: int = 2
) -> tuple[int, int]:
  """Returns `(b_r, b_c)` SRAM block sizes following Dao et al.

  Sets `m_elems = sram_bytes // bytes_per_elem`,
  `b_c = max(1, ceil(m_elems / (4 * head_dim)))`, and
  `b_r = min(b_c, head_dim)`. Reject nonpositive arguments with ValueError.
  """
  if min(sram_bytes, head_dim, bytes_per_elem) <= 0:
    raise ValueError('sram_bytes, head_dim and bytes_per_elem must be positive')
  m_elems = sram_bytes // bytes_per_elem
  b_c = max(1, math.ceil(m_elems / (4 * head_dim)))
  b_r = min(b_c, head_dim)
  return b_r, b_c


def standard_attn_hbm_bytes(
    seq_len: int, head_dim: int, bytes_per_elem: int = 2
) -> int:
  """Returns single-head forward HBM bytes for standard attention.

  Counts `(4 * L * d_h + 4 * L^2) * bytes_per_elem` (Q, K, V, O once plus four
  passes over L x L for S and P). Reject nonpositive arguments with ValueError.
  """
  if min(seq_len, head_dim, bytes_per_elem) <= 0:
    raise ValueError('seq_len, head_dim and bytes_per_elem must be positive')
  return (4 * seq_len * head_dim + 4 * seq_len * seq_len) * bytes_per_elem


def flash_attn_hbm_bytes(
    seq_len: int, head_dim: int, b_r: int, b_c: int, bytes_per_elem: int = 2
) -> int:
  """Returns single-head FA-2 forward HBM bytes.

  Counts Q read once, O written once, K and V read `T_r = ceil(L / b_r)` times
  at `bytes_per_elem`, plus fp32 `lse` written once (`4 * L` bytes). Reject
  nonpositive arguments with ValueError.
  """
  if min(seq_len, head_dim, b_r, b_c, bytes_per_elem) <= 0:
    raise ValueError('All dimensions and byte widths must be positive')
  t_r = math.ceil(seq_len / b_r)
  return (2 * seq_len * head_dim + 2 * t_r * seq_len * head_dim) * bytes_per_elem + 4 * seq_len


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
  if min(seq_len, block_q, block_k) <= 0:
    raise ValueError('seq_len, block_q and block_k must be positive')
  n_q = math.ceil(seq_len / block_q)
  n_kv = math.ceil(seq_len / block_k)
  full_valid = 0
  diagonal_masked = 0
  skipped = 0
  for i in range(n_q):
    for j in range(n_kv):
      if j * block_k >= (i + 1) * block_q:
        skipped += 1
      elif (j + 1) * block_k - 1 <= i * block_q:
        full_valid += 1
      else:
        diagonal_masked += 1
  return full_valid, diagonal_masked, skipped


def flash_training_flop_ratio(include_recompute: bool = True) -> float:
  """Returns FlashAttention vs standard training attention matmul FLOP ratio.

  Standard attention runs 12 * L^2 * d_h matmul FLOPs (4 fwd + 8 bwd);
  recomputing S adds 2 * L^2 * d_h in backward (14 / 12 when `include_recompute`
  is True, else 1.0).
  """
  return 14.0 / 12.0 if include_recompute else 1.0
