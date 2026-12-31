"""Lecture 21: reference solutions for high-throughput inference I."""

from collections.abc import Mapping, Sequence
import dataclasses
import hashlib
import math
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


# ---------------------------------------------------------------------------
# Provided reference scaffolding (matches Lecture 7 model schema).
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class ModelConfig:
  """Minimal decoder-only Transformer configuration."""

  vocab_size: int = 64
  d_model: int = 32
  n_layers: int = 2
  n_q_heads: int = 4
  n_kv_heads: int = 2
  d_ff: int = 64
  max_seq_len: int = 64
  qk_norm: bool = True
  rope_base: float = 10000.0
  tie_weights: bool = True
  eps: float = 1e-6

  @property
  def head_dim(self) -> int:
    return self.d_model // self.n_q_heads


class KVCache(NamedTuple):
  """Static-shape KV cache pytree.

  Attributes:
    k: Cached rotated keys of shape [n_layers, batch, max_len, n_kv, head_dim].
    v: Cached unrotated values of shape [n_layers, batch, max_len, n_kv, d_h].
    pos: Scalar int32 write cursor (number of committed tokens).
  """

  k: jax.Array
  v: jax.Array
  pos: jax.Array


def rms_norm(
    x: jax.Array, weight: jax.Array, eps: float = 1e-6
) -> jax.Array:
  """Applies RMSNorm along the trailing dimension."""
  x_f = x.astype(jnp.float32)
  inv_rms = jax.lax.rsqrt(
      jnp.mean(jnp.square(x_f), axis=-1, keepdims=True) + eps
  )
  return (x_f * inv_rms).astype(x.dtype) * weight


def rope_cos_sin(
    positions: jax.Array, head_dim: int, base: float = 10000.0
) -> tuple[jax.Array, jax.Array]:
  """Computes float32 RoPE cos/sin tables of shape [..., head_dim // 2]."""
  if head_dim % 2 != 0:
    raise ValueError('head_dim must be even')
  idx = jnp.arange(0, head_dim, 2, dtype=jnp.float32)
  inv_freq = base ** (-idx / head_dim)
  angles = positions.astype(jnp.float32)[..., None] * inv_freq
  return jnp.cos(angles), jnp.sin(angles)


def apply_rope_half_split(
    x: jax.Array, cos: jax.Array, sin: jax.Array
) -> jax.Array:
  """Applies half-split RoPE to x of shape [B, H, S, head_dim]."""
  x1, x2 = jnp.split(x.astype(jnp.float32), 2, axis=-1)
  c = cos[None, None, :, :]
  s = sin[None, None, :, :]
  out = jnp.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)
  return out.astype(x.dtype)


def init_model_params(
    key: jax.Array,
    cfg: ModelConfig,
    dtype: jax.typing.DTypeLike = jnp.float32,
) -> dict[str, Any]:
  """Initializes a tiny Lecture 7-schema parameter pytree."""
  d_h = cfg.head_dim
  keys = jax.random.split(key, 9)
  scale = 1.0 / math.sqrt(cfg.d_model)
  blocks: dict[str, jax.Array] = {
      'norm1_g': jnp.ones((cfg.n_layers, cfg.d_model), dtype=dtype),
      'norm2_g': jnp.ones((cfg.n_layers, cfg.d_model), dtype=dtype),
      'wq': (
          jax.random.normal(
              keys[1], (cfg.n_layers, cfg.d_model, cfg.n_q_heads * d_h)
          )
          * scale
      ).astype(dtype),
      'wk': (
          jax.random.normal(
              keys[2], (cfg.n_layers, cfg.d_model, cfg.n_kv_heads * d_h)
          )
          * scale
      ).astype(dtype),
      'wv': (
          jax.random.normal(
              keys[3], (cfg.n_layers, cfg.d_model, cfg.n_kv_heads * d_h)
          )
          * scale
      ).astype(dtype),
      'wo': (
          jax.random.normal(keys[4], (cfg.n_layers, cfg.d_model, cfg.d_model))
          * scale
      ).astype(dtype),
      'w_gate': (
          jax.random.normal(keys[5], (cfg.n_layers, cfg.d_model, cfg.d_ff))
          * scale
      ).astype(dtype),
      'w_up': (
          jax.random.normal(keys[6], (cfg.n_layers, cfg.d_model, cfg.d_ff))
          * scale
      ).astype(dtype),
      'w_down': (
          jax.random.normal(keys[7], (cfg.n_layers, cfg.d_ff, cfg.d_model))
          * (1.0 / math.sqrt(cfg.d_ff))
      ).astype(dtype),
  }
  if cfg.qk_norm:
    blocks['q_norm_g'] = jnp.ones((cfg.n_layers, d_h), dtype=dtype)
    blocks['k_norm_g'] = jnp.ones((cfg.n_layers, d_h), dtype=dtype)
  params: dict[str, Any] = {
      'wte': (
          jax.random.normal(keys[0], (cfg.vocab_size, cfg.d_model)) * scale
      ).astype(dtype),
      'blocks': blocks,
      'norm_f_g': jnp.ones((cfg.d_model,), dtype=dtype),
  }
  if not cfg.tie_weights:
    params['lm_head'] = (
        jax.random.normal(keys[8], (cfg.d_model, cfg.vocab_size)) * scale
    ).astype(dtype)
  return params


def uncached_forward(
    params: Mapping[str, Any], token_ids: jax.Array, cfg: ModelConfig
) -> jax.Array:
  """Reference uncached causal forward pass returning [B, S, vocab_size]."""
  batch, seq_len = token_ids.shape
  d_h = cfg.head_dim
  group = cfg.n_q_heads // cfg.n_kv_heads
  x = params['wte'][token_ids]
  positions = jnp.arange(seq_len, dtype=jnp.int32)
  cos, sin = rope_cos_sin(positions, d_h, cfg.rope_base)
  mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))
  blocks = params['blocks']
  for layer in range(cfg.n_layers):
    h1 = rms_norm(x, blocks['norm1_g'][layer], cfg.eps)
    q = (h1 @ blocks['wq'][layer]).reshape(batch, seq_len, cfg.n_q_heads, d_h)
    k = (h1 @ blocks['wk'][layer]).reshape(batch, seq_len, cfg.n_kv_heads, d_h)
    v = (h1 @ blocks['wv'][layer]).reshape(batch, seq_len, cfg.n_kv_heads, d_h)
    if cfg.qk_norm:
      q = rms_norm(q, blocks['q_norm_g'][layer], cfg.eps)
      k = rms_norm(k, blocks['k_norm_g'][layer], cfg.eps)
    q = apply_rope_half_split(q.transpose(0, 2, 1, 3), cos, sin)
    k = apply_rope_half_split(k.transpose(0, 2, 1, 3), cos, sin)
    v_h = v.transpose(0, 2, 1, 3)
    q_g = q.reshape(batch, cfg.n_kv_heads, group, seq_len, d_h)
    scores = jnp.einsum(
        'bngsd,bntd->bngst', q_g.astype(jnp.float32), k.astype(jnp.float32)
    ) / math.sqrt(d_h)
    scores = jnp.where(mask[None, None, None, :, :], scores, -jnp.inf)
    attn = jax.nn.softmax(scores, axis=-1).astype(x.dtype)
    ctx = jnp.einsum('bngst,bntd->bsngd', attn, v_h.astype(x.dtype)).reshape(
        batch, seq_len, cfg.d_model
    )
    x = x + ctx @ blocks['wo'][layer]
    h2 = rms_norm(x, blocks['norm2_g'][layer], cfg.eps)
    mlp_h = jax.nn.silu(h2 @ blocks['w_gate'][layer]) * (
        h2 @ blocks['w_up'][layer]
    )
    x = x + mlp_h @ blocks['w_down'][layer]
  x = rms_norm(x, params['norm_f_g'], cfg.eps)
  if cfg.tie_weights:
    return x @ params['wte'].T
  return x @ params['lm_head']


# ---------------------------------------------------------------------------
# 21.1: Static-shape KV cache and inference roofline.
# ---------------------------------------------------------------------------
def init_kv_cache(
    cfg: ModelConfig,
    batch_size: int,
    max_len: int,
    dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> KVCache:
  """Returns a zero-initialized KVCache with [L, B, max_len, n_kv, d_h] arrays."""
  if batch_size < 1 or max_len < 1:
    raise ValueError('batch_size and max_len must be positive')
  shape = (cfg.n_layers, batch_size, max_len, cfg.n_kv_heads, cfg.head_dim)
  return KVCache(
      k=jnp.zeros(shape, dtype=dtype),
      v=jnp.zeros(shape, dtype=dtype),
      pos=jnp.int32(0),
  )


def update_kv_cache(
    cache: KVCache,
    layer_idx: int | jax.Array,
    k_new: jax.Array,
    v_new: jax.Array,
) -> KVCache:
  """Writes k_new (already rotated) and v_new (unrotated) at cache.pos."""
  start = (layer_idx, 0, cache.pos, 0, 0)
  k = jax.lax.dynamic_update_slice(
      cache.k, k_new[None].astype(cache.k.dtype), start
  )
  v = jax.lax.dynamic_update_slice(
      cache.v, v_new[None].astype(cache.v.dtype), start
  )
  return cache._replace(k=k, v=v)


def cached_forward_step(
    params: Mapping[str, Any],
    token_ids: jax.Array,
    cache: KVCache,
    cfg: ModelConfig,
) -> tuple[jax.Array, KVCache]:
  """Runs prefill or single-token decode and returns (logits, updated_cache)."""
  batch, step_len = token_ids.shape
  max_len = cache.k.shape[2]
  if step_len < 1 or step_len > max_len:
    raise ValueError(f'step_len must be in [1, {max_len}], got {step_len}')
  d_h = cfg.head_dim
  group = cfg.n_q_heads // cfg.n_kv_heads
  pos = cache.pos
  positions = pos + jnp.arange(step_len, dtype=jnp.int32)
  cos, sin = rope_cos_sin(positions, d_h, cfg.rope_base)
  mask = jnp.arange(max_len, dtype=jnp.int32)[None, :] <= positions[:, None]
  x = params['wte'][token_ids]
  blocks = params['blocks']
  cur_cache = cache
  for layer in range(cfg.n_layers):
    h1 = rms_norm(x, blocks['norm1_g'][layer], cfg.eps)
    q = (h1 @ blocks['wq'][layer]).reshape(batch, step_len, cfg.n_q_heads, d_h)
    k = (h1 @ blocks['wk'][layer]).reshape(batch, step_len, cfg.n_kv_heads, d_h)
    v = (h1 @ blocks['wv'][layer]).reshape(batch, step_len, cfg.n_kv_heads, d_h)
    if cfg.qk_norm:
      q = rms_norm(q, blocks['q_norm_g'][layer], cfg.eps)
      k = rms_norm(k, blocks['k_norm_g'][layer], cfg.eps)
    q_rot = apply_rope_half_split(q.transpose(0, 2, 1, 3), cos, sin)
    k_rot = apply_rope_half_split(k.transpose(0, 2, 1, 3), cos, sin).transpose(
        0, 2, 1, 3
    )
    cur_cache = update_kv_cache(cur_cache, layer, k_rot, v)
    k_all = cur_cache.k[layer].transpose(0, 2, 1, 3)
    v_all = cur_cache.v[layer].transpose(0, 2, 1, 3)
    q_g = q_rot.reshape(batch, cfg.n_kv_heads, group, step_len, d_h)
    scores = jnp.einsum(
        'bngsd,bntd->bngst', q_g.astype(jnp.float32), k_all.astype(jnp.float32)
    ) / math.sqrt(d_h)
    scores = jnp.where(mask[None, None, None, :, :], scores, -jnp.inf)
    attn = jax.nn.softmax(scores, axis=-1).astype(x.dtype)
    ctx = jnp.einsum('bngst,bntd->bsngd', attn, v_all.astype(x.dtype)).reshape(
        batch, step_len, cfg.d_model
    )
    x = x + ctx @ blocks['wo'][layer]
    h2 = rms_norm(x, blocks['norm2_g'][layer], cfg.eps)
    mlp_h = jax.nn.silu(h2 @ blocks['w_gate'][layer]) * (
        h2 @ blocks['w_up'][layer]
    )
    x = x + mlp_h @ blocks['w_down'][layer]
  x = rms_norm(x, params['norm_f_g'], cfg.eps)
  logits = x @ params['wte'].T if cfg.tie_weights else x @ params['lm_head']
  return logits, cur_cache._replace(pos=pos + jnp.int32(step_len))


def kv_cache_bytes(
    batch_size: int,
    seq_len: int,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    bytes_per_elem: int = 2,
) -> int:
  """Returns 2 * n_layers * batch_size * seq_len * n_kv_heads * head_dim * b."""
  if min(batch_size, seq_len, n_layers, n_kv_heads, head_dim) < 0:
    raise ValueError('Dimensions and counts must be nonnegative')
  if bytes_per_elem < 1:
    raise ValueError('bytes_per_elem must be positive')
  return (
      2 * n_layers * batch_size * seq_len * n_kv_heads * head_dim * bytes_per_elem
  )


def decode_step_roofline(
    n_params: int,
    n_layers: int,
    n_q: int,
    n_kv: int,
    d_head: int,
    batch: int,
    seq_len: int,
    peak_flops: float,
    hbm_bw: float,
    bytes_per_elem: int = 2,
) -> tuple[float, float, float, float, float]:
  """Returns (t_math_s, t_hbm_s, itl_s, tok_per_s, b_crit) for one decode step."""
  if min(n_params, n_layers, n_q, n_kv, d_head, seq_len) < 0:
    raise ValueError('Counts must be nonnegative')
  if batch < 1 or bytes_per_elem < 1:
    raise ValueError('batch and bytes_per_elem must be positive')
  if not (
      math.isfinite(peak_flops)
      and math.isfinite(hbm_bw)
      and peak_flops > 0
      and hbm_bw > 0
  ):
    raise ValueError('peak_flops and hbm_bw must be finite and positive')
  m_kv = kv_cache_bytes(1, seq_len, n_layers, n_kv, d_head, bytes_per_elem)
  t_math_s = (
      2.0 * n_params * batch + 4.0 * n_layers * batch * seq_len * n_q * d_head
  ) / peak_flops
  t_hbm_s = (bytes_per_elem * n_params + batch * m_kv) / hbm_bw
  itl_s = max(t_math_s, t_hbm_s)
  tok_per_s = batch / itl_s if itl_s > 0.0 else float('inf')
  b_crit = (peak_flops / hbm_bw) * (bytes_per_elem / 2.0)
  return t_math_s, t_hbm_s, itl_s, tok_per_s, b_crit


def prefill_then_decode_trace_count(
    params: Mapping[str, Any],
    prompt_ids: jax.Array,
    n_decode_steps: int,
    max_len: int,
    cfg: ModelConfig,
) -> tuple[int, int]:
  """After-class stretch: returns (prefill_traces, decode_traces)."""
  if n_decode_steps < 0:
    raise ValueError('n_decode_steps must be nonnegative')
  batch, prompt_len = prompt_ids.shape
  if prompt_len + n_decode_steps > max_len:
    raise ValueError('max_len too small for prompt and decode steps')
  traces = 0

  @jax.jit
  def step_fn(p: Mapping[str, Any], ids: jax.Array, c: KVCache):
    nonlocal traces
    traces += 1
    return cached_forward_step(p, ids, c, cfg)

  cache = init_kv_cache(cfg, batch, max_len, dtype=params['wte'].dtype)
  logits, cache = step_fn(params, prompt_ids, cache)
  prefill_traces = traces
  next_tok = jnp.argmax(logits[:, -1:, :], axis=-1).astype(jnp.int32)
  for _ in range(n_decode_steps):
    logits, cache = step_fn(params, next_tok, cache)
    next_tok = jnp.argmax(logits[:, -1:, :], axis=-1).astype(jnp.int32)
  decode_traces = traces - prefill_traces
  return prefill_traces, decode_traces


# ---------------------------------------------------------------------------
# 21.2: Paged KV block table and copy-on-write attention.
# ---------------------------------------------------------------------------
class BlockAllocator:
  """Reference-counted fixed-size physical KV block allocator."""

  def __init__(self, num_blocks: int, block_size: int) -> None:
    if num_blocks < 1 or block_size < 1:
      raise ValueError('num_blocks and block_size must be positive')
    self.num_blocks = num_blocks
    self.block_size = block_size
    self._free: list[int] = list(range(num_blocks - 1, -1, -1))
    self.ref_counts: list[int] = [0] * num_blocks
    self._block_generations: list[int] = [0] * num_blocks
    self._block_hashes: list[str | None] = [None] * num_blocks
    self._block_cache_entries: list[list[tuple[dict[str, int], str]]] = [
        [] for _ in range(num_blocks)
    ]
    self._tables: dict[int, list[int]] = {}
    self._lengths: dict[int, int] = {}

  @property
  def num_free(self) -> int:
    return len(self._free)

  def block_table(self, seq_id: int) -> list[int]:
    if seq_id not in self._tables:
      raise KeyError(f'Unknown sequence: {seq_id}')
    return list(self._tables[seq_id])

  def seq_len(self, seq_id: int) -> int:
    return self._lengths.get(seq_id, 0)

  def _alloc_block(self) -> int:
    if not self._free:
      raise RuntimeError('Out of physical KV blocks')
    pb = self._free.pop()
    self.ref_counts[pb] = 1
    self._block_generations[pb] += 1
    self._block_hashes[pb] = None
    return pb

  def _invalidate_block_cache(self, pb: int) -> None:
    self._block_hashes[pb] = None
    for cache_dict, digest in self._block_cache_entries[pb]:
      if cache_dict.get(digest) == pb:
        cache_dict.pop(digest, None)
    self._block_cache_entries[pb].clear()

  def _bind_prefix_hash(
      self, pb: int, digest: str, prefix_cache: dict[str, int]
  ) -> None:
    self._block_hashes[pb] = digest
    self._block_cache_entries[pb].append((prefix_cache, digest))

  def _release_block(self, pb: int) -> None:
    self.ref_counts[pb] -= 1
    if self.ref_counts[pb] == 0:
      self._invalidate_block_cache(pb)
      self._free.append(pb)

  def _register_sequence(
      self, seq_id: int, blocks: list[int], length: int
  ) -> None:
    if seq_id in self._tables:
      raise ValueError(f'Sequence {seq_id} already exists')
    self._tables[seq_id] = blocks
    self._lengths[seq_id] = length

  def append_slot(self, seq_id: int) -> tuple[int, int, int | None]:
    table = self._tables.setdefault(seq_id, [])
    length = self._lengths.get(seq_id, 0)
    lb, offset = divmod(length, self.block_size)
    copy_src: int | None = None
    if lb == len(table):
      pb = self._alloc_block()
      table.append(pb)
    else:
      pb = table[lb]
      if self.ref_counts[pb] > 1:
        new_pb = self._alloc_block()
        self.ref_counts[pb] -= 1
        table[lb] = new_pb
        copy_src = pb
        pb = new_pb
      elif self._block_hashes[pb] is not None:
        self._invalidate_block_cache(pb)
    self._lengths[seq_id] = length + 1
    return pb, offset, copy_src

  def fork_sequence_cow(self, src_seq_id: int, dst_seq_id: int) -> None:
    if src_seq_id not in self._tables:
      raise KeyError(f'Unknown source sequence: {src_seq_id}')
    if dst_seq_id in self._tables:
      raise ValueError(f'Destination sequence {dst_seq_id} already exists')
    src_table = self._tables[src_seq_id]
    for pb in src_table:
      self.ref_counts[pb] += 1
    self._tables[dst_seq_id] = list(src_table)
    self._lengths[dst_seq_id] = self._lengths[src_seq_id]

  def free(self, seq_id: int) -> None:
    table = self._tables.pop(seq_id, None)
    self._lengths.pop(seq_id, None)
    if table is None:
      return
    for pb in table:
      self._release_block(pb)


def append_slot(
    allocator: BlockAllocator, seq_id: int
) -> tuple[int, int, int | None]:
  """Allocates the next KV slot and returns (phys_block, offset, copy_src)."""
  return allocator.append_slot(seq_id)


def fork_sequence_cow(
    allocator: BlockAllocator, src_seq_id: int, dst_seq_id: int
) -> None:
  """Shares src_seq_id's physical blocks with dst_seq_id, incrementing refs."""
  allocator.fork_sequence_cow(src_seq_id, dst_seq_id)


def paged_attention_step(
    q: jax.Array,
    k_pool: jax.Array,
    v_pool: jax.Array,
    block_table: jax.Array,
    seq_len: int | jax.Array,
) -> jax.Array:
  """Computes single-sequence GQA decode attention over paged KV pools."""
  n_q, d_h = q.shape
  n_kv = k_pool.shape[2]
  if n_q % n_kv != 0:
    raise ValueError('n_q must be divisible by n_kv')
  group = n_q // n_kv
  k_flat = k_pool[block_table].reshape(-1, n_kv, d_h)
  v_flat = v_pool[block_table].reshape(-1, n_kv, d_h)
  valid = jnp.arange(k_flat.shape[0], dtype=jnp.int32) < seq_len
  q_g = q.reshape(n_kv, group, d_h)
  scores = jnp.einsum(
      'ngd,tnd->ngt', q_g.astype(jnp.float32), k_flat.astype(jnp.float32)
  ) / math.sqrt(d_h)
  scores = jnp.where(valid[None, None, :], scores, -jnp.inf)
  weights = jax.nn.softmax(scores, axis=-1).astype(q.dtype)
  return jnp.einsum('ngt,tnd->ngd', weights, v_flat.astype(q.dtype)).reshape(
      n_q, d_h
  )


def internal_fragmentation_ratio(
    seq_lens: Sequence[int], block_size: int
) -> float:
  """Returns unused allocated slots divided by total allocated slots."""
  if block_size < 1:
    raise ValueError('block_size must be positive')
  used = 0
  allocated = 0
  for length in seq_lens:
    if length < 0:
      raise ValueError('Sequence lengths must be nonnegative')
    used += length
    allocated += ((length + block_size - 1) // block_size) * block_size
  return (allocated - used) / allocated if allocated > 0 else 0.0


def prefix_hash_reuse(
    allocator: BlockAllocator,
    seq_id: int,
    token_ids: Sequence[int],
    prefix_cache: dict[str, int],
) -> tuple[list[int], int]:
  """After-class stretch: reuses full prefix blocks via chained SHA-256 hashes."""
  block_size = allocator.block_size
  n_tokens = len(token_ids)
  n_full = n_tokens // block_size
  has_tail = (n_tokens % block_size) > 0
  blocks: list[int] = []
  reused = 0
  digest = 'root'
  try:
    for i in range(n_full):
      chunk = ','.join(
          str(t) for t in token_ids[i * block_size : (i + 1) * block_size]
      )
      digest = hashlib.sha256(f'{digest}|{chunk}'.encode('utf-8')).hexdigest()
      cached_pb = prefix_cache.get(digest)
      if (
          cached_pb is not None
          and allocator.ref_counts[cached_pb] > 0
          and allocator._block_hashes[cached_pb] == digest  # pylint: disable=protected-access
      ):
        allocator.ref_counts[cached_pb] += 1
        blocks.append(cached_pb)
        reused += 1
      else:
        if cached_pb is not None:
          prefix_cache.pop(digest, None)
        pb = allocator._alloc_block()  # pylint: disable=protected-access
        allocator._bind_prefix_hash(pb, digest, prefix_cache)  # pylint: disable=protected-access
        prefix_cache[digest] = pb
        blocks.append(pb)
    if has_tail:
      blocks.append(allocator._alloc_block())  # pylint: disable=protected-access
    allocator._register_sequence(seq_id, blocks, n_tokens)  # pylint: disable=protected-access
  except Exception:
    for pb in blocks:
      allocator._release_block(pb)  # pylint: disable=protected-access
    raise
  return list(blocks), reused


# ---------------------------------------------------------------------------
# 21.3: Iteration-level continuous-batching scheduler.
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class RequestState:
  """Mutable state for a single serving request."""

  req_id: int
  arrival_step: int
  prompt_len: int
  output_len: int
  prefilled: int = 0
  decoded: int = 0


class ScheduledItem(NamedTuple):
  """One scheduled unit of work within a single iteration."""

  req_id: int
  kind: Literal['decode', 'prefill']
  num_tokens: int


def _available_slots_for(allocator: BlockAllocator, req_id: int) -> int:
  cur = allocator.seq_len(req_id)
  tail_free = (allocator.block_size - (cur % allocator.block_size)) % allocator.block_size
  return tail_free + allocator.num_free * allocator.block_size


def _preempt_lifo(
    allocator: BlockAllocator,
    waiting: list[RequestState],
    running: list[RequestState],
    preempted_ids: list[int],
) -> RequestState:
  if len(running) <= 1:
    raise ValueError('KV pool cannot fit a single running request')
  victim = running.pop()
  allocator.free(victim.req_id)
  victim.prompt_len += victim.decoded
  victim.output_len -= victim.decoded
  victim.decoded = 0
  victim.prefilled = 0
  waiting.insert(0, victim)
  preempted_ids.append(victim.req_id)
  return victim


class ContinuousBatcher:
  """Iteration-level scheduler with chunked prefill and LIFO preemption."""

  def __init__(
      self, allocator: BlockAllocator, token_budget: int, max_batch: int
  ) -> None:
    if token_budget < 1 or max_batch < 1:
      raise ValueError('token_budget and max_batch must be positive')
    self.allocator = allocator
    self.token_budget = token_budget
    self.max_batch = max_batch

  def schedule_step(
      self, waiting: list[RequestState], running: list[RequestState]
  ) -> tuple[list[ScheduledItem], list[int]]:
    # 1. Reclaim finished requests first.
    still_running: list[RequestState] = []
    for req in running:
      if req.decoded >= req.output_len:
        self.allocator.free(req.req_id)
      else:
        still_running.append(req)
    running[:] = still_running

    budget = self.token_budget
    scheduled: list[ScheduledItem] = []
    preempted_ids: list[int] = []
    scheduled_ids: set[int] = set()

    # 2. Schedule active decodes in admission order.
    idx = 0
    while idx < len(running) and budget > 0:
      req = running[idx]
      if req.prefilled < req.prompt_len:
        idx += 1
        continue
      was_preempted = False
      while _available_slots_for(self.allocator, req.req_id) == 0:
        victim = _preempt_lifo(self.allocator, waiting, running, preempted_ids)
        if victim is req:
          was_preempted = True
          break
      if was_preempted:
        continue
      self.allocator.append_slot(req.req_id)
      req.decoded += 1
      budget -= 1
      scheduled.append(ScheduledItem(req.req_id, 'decode', 1))
      scheduled_ids.add(req.req_id)
      idx += 1

    # 3. Advance in-progress prefills already in running.
    idx = 0
    while idx < len(running) and budget > 0:
      req = running[idx]
      if req.req_id in scheduled_ids or req.prefilled >= req.prompt_len:
        idx += 1
        continue
      was_preempted = False
      while _available_slots_for(self.allocator, req.req_id) == 0:
        if running[-1].req_id in scheduled_ids:
          break
        victim = _preempt_lifo(self.allocator, waiting, running, preempted_ids)
        if victim is req:
          was_preempted = True
          break
      if was_preempted:
        continue
      free_slots = _available_slots_for(self.allocator, req.req_id)
      if free_slots == 0:
        idx += 1
        continue
      chunk = min(req.prompt_len - req.prefilled, budget, free_slots)
      for _ in range(chunk):
        self.allocator.append_slot(req.req_id)
      req.prefilled += chunk
      budget -= chunk
      scheduled.append(ScheduledItem(req.req_id, 'prefill', chunk))
      scheduled_ids.add(req.req_id)
      idx += 1

    # 4. Admit new requests from waiting (skipping just-preempted requests).
    preempted_set = set(preempted_ids)
    while (
        budget > 0
        and len(running) < self.max_batch
        and waiting
        and self.allocator.num_free > 0
    ):
      if waiting[0].req_id in preempted_set:
        break
      req = waiting.pop(0)
      running.append(req)
      free_slots = _available_slots_for(self.allocator, req.req_id)
      chunk = min(req.prompt_len - req.prefilled, budget, free_slots)
      for _ in range(chunk):
        self.allocator.append_slot(req.req_id)
      req.prefilled += chunk
      budget -= chunk
      if chunk > 0:
        scheduled.append(ScheduledItem(req.req_id, 'prefill', chunk))

    if not running and waiting and self.allocator.num_free == 0:
      raise ValueError('KV pool has no free blocks to admit a waiting request')

    return scheduled, preempted_ids


def schedule_step(
    batcher: ContinuousBatcher,
    waiting: list[RequestState],
    running: list[RequestState],
) -> tuple[list[ScheduledItem], list[int]]:
  """Schedules one iteration and returns (scheduled_items, preempted_ids)."""
  return batcher.schedule_step(waiting, running)


def simulate_workload(
    requests: Sequence[RequestState],
    mode: Literal['static', 'continuous'],
    num_blocks: int = 256,
    block_size: int = 16,
    token_budget: int = 64,
    max_batch: int = 8,
) -> dict[str, float]:
  """Simulates a request trace under static or continuous batching."""
  if mode not in ('static', 'continuous'):
    raise ValueError(f'Unsupported batching mode: {mode}')
  if token_budget < 1 or max_batch < 1:
    raise ValueError('token_budget and max_batch must be positive')
  if num_blocks < 1 or block_size < 1:
    raise ValueError('num_blocks and block_size must be positive')
  if not requests:
    return {
        'mean_ttft': 0.0,
        'mean_itl': 0.0,
        'p99_itl': 0.0,
        'tokens_per_step': 0.0,
        'total_output_tokens': 0.0,
        'total_steps': 0.0,
    }
  pending = sorted(
      (dataclasses.replace(r) for r in requests),
      key=lambda r: (r.arrival_step, r.req_id),
  )
  arrival = {r.req_id: r.arrival_step for r in pending}
  allocator = BlockAllocator(num_blocks, block_size)
  waiting: list[RequestState] = []
  running: list[RequestState] = []
  first_decode: dict[int, int] = {}
  last_decode: dict[int, int] = {}
  ttfts: list[int] = []
  itls: list[int] = []
  total_output = 0
  active_steps = 0
  step = pending[0].arrival_step

  def _record_decode(req_id: int, cur_step: int) -> None:
    nonlocal total_output
    total_output += 1
    if req_id not in first_decode:
      first_decode[req_id] = cur_step
      ttfts.append(cur_step - arrival[req_id] + 1)
    else:
      itls.append(cur_step - last_decode[req_id])
    last_decode[req_id] = cur_step

  if mode == 'continuous':
    batcher = ContinuousBatcher(allocator, token_budget, max_batch)
    while pending or waiting or running:
      while pending and pending[0].arrival_step <= step:
        waiting.append(pending.pop(0))
      if not waiting and not running:
        step = pending[0].arrival_step
        continue
      prev_counts = (len(waiting), len(running))
      scheduled, preempted = batcher.schedule_step(waiting, running)
      if not scheduled and not waiting and not running:
        continue
      if (
          not scheduled
          and not preempted
          and (len(waiting), len(running)) == prev_counts
      ):
        raise ValueError(
            'KV pool cannot make progress on remaining continuous requests'
        )
      active_steps += 1
      for item in scheduled:
        if item.kind == 'decode':
          _record_decode(item.req_id, step)
      step += 1
  else:
    # Static batching: hold all batch slots until the longest request finishes.
    while pending or waiting or running:
      while pending and pending[0].arrival_step <= step:
        waiting.append(pending.pop(0))
      if running and all(r.decoded >= r.output_len for r in running):
        for r in running:
          allocator.free(r.req_id)
        running.clear()
      if not running and waiting:
        reserved_blocks = 0
        while len(running) < max_batch and waiting:
          cand = waiting[0]
          blocks_needed = (
              cand.prompt_len + cand.output_len + block_size - 1
          ) // block_size
          if reserved_blocks + blocks_needed > allocator.num_free:
            if not running:
              raise ValueError('KV pool cannot fit a single static request')
            break
          running.append(waiting.pop(0))
          reserved_blocks += blocks_needed
      if not running:
        if pending:
          step = pending[0].arrival_step
          continue
        break
      budget = token_budget
      for req in running:
        if budget == 0:
          break
        if req.prefilled < req.prompt_len:
          chunk = min(req.prompt_len - req.prefilled, budget)
          for _ in range(chunk):
            allocator.append_slot(req.req_id)
          req.prefilled += chunk
          budget -= chunk
        elif req.decoded < req.output_len:
          allocator.append_slot(req.req_id)
          req.decoded += 1
          budget -= 1
          _record_decode(req.req_id, step)
      active_steps += 1
      step += 1
      if all(r.decoded >= r.output_len for r in running):
        for r in running:
          allocator.free(r.req_id)
        running.clear()

  assert allocator.num_free == num_blocks
  return {
      'mean_ttft': float(np.mean(ttfts)) if ttfts else 0.0,
      'mean_itl': float(np.mean(itls)) if itls else 0.0,
      'p99_itl': float(np.percentile(itls, 99)) if itls else 0.0,
      'tokens_per_step': total_output / active_steps if active_steps else 0.0,
      'total_output_tokens': float(total_output),
      'total_steps': float(active_steps),
  }


def compare_swap_vs_recompute(
    kv_bytes: int,
    pcie_bw: float,
    prefill_flops: float,
    effective_flops: float,
) -> dict[str, Any]:
  """After-class stretch: compares host swap round-trip against recompute."""
  if kv_bytes < 0 or prefill_flops < 0:
    raise ValueError('kv_bytes and prefill_flops must be nonnegative')
  if pcie_bw <= 0 or effective_flops <= 0:
    raise ValueError('pcie_bw and effective_flops must be positive')
  swap_out_s = kv_bytes / pcie_bw
  swap_roundtrip_s = 2.0 * swap_out_s
  recompute_s = prefill_flops / effective_flops
  recommended = 'swap' if swap_roundtrip_s < recompute_s else 'recompute'
  return {
      'swap_out_s': swap_out_s,
      'swap_roundtrip_s': swap_roundtrip_s,
      'recompute_s': recompute_s,
      'recommended': recommended,
  }


# ---------------------------------------------------------------------------
# 21.4: Inference partitioning and Pareto latency/cost analyzer.
# ---------------------------------------------------------------------------
class ServingModelSpec(NamedTuple):
  """Analytical Transformer specification for serving cost modeling."""

  n_params: int
  n_layers: int
  d_model: int
  d_ff: int
  n_q: int
  n_kv: int
  d_head: int
  bytes_per_elem: int = 2


class HardwareSpec(NamedTuple):
  """Single-chip accelerator and interconnect limits (decimal SI units)."""

  peak_flops: float
  hbm_bw: float
  hbm_bytes: int
  ici_bw: float
  hop_latency_s: float


class LayoutMetrics(NamedTuple):
  """Modeled decode latency, cost and per-chip memory for one layout."""

  itl_s: float
  chip_sec_per_tok: float
  t_math_s: float
  t_hbm_s: float
  t_comms_s: float
  weights_per_chip: int
  kv_per_chip: int
  kv_replication: int
  n_total_chips: int
  config: tuple[Any, ...]


def serving_shardings(
    dp: int,
    tp: int,
    n_kv: int,
    devices: Sequence[Any] | None = None,
) -> tuple[jax.sharding.Mesh, dict[str, Any]]:
  """Builds a 2D (dp, tp) Auto mesh and no-replication NamedShardings."""
  if min(dp, tp, n_kv) < 1 or n_kv % tp != 0:
    raise ValueError('Whole KV heads must divide evenly over TP')
  needed = dp * tp
  pool = list(jax.devices()) if devices is None else list(devices)
  if len(pool) < needed:
    raise ValueError(f'Need {needed} devices for ({dp}, {tp}), got {len(pool)}')
  shape = (dp, tp)
  mesh = jax.make_mesh(
      shape,
      ('dp', 'tp'),
      axis_types=(jax.sharding.AxisType.Auto,) * len(shape),
      devices=pool[:needed],
  )
  p_spec = jax.sharding.PartitionSpec
  kv = jax.sharding.NamedSharding(mesh, p_spec(None, 'dp', None, 'tp', None))
  return mesh, {
      'w_in': jax.sharding.NamedSharding(mesh, p_spec(None, 'tp')),
      'w_out': jax.sharding.NamedSharding(mesh, p_spec('tp', None)),
      'kv_cache': KVCache(kv, kv, jax.sharding.NamedSharding(mesh, p_spec())),
      'x': jax.sharding.NamedSharding(mesh, p_spec('dp', None)),
  }


def allreduce_time_s(
    num_bytes: float, n_chips: int, ici_bw: float, hop_latency_s: float
) -> float:
  """Returns bidirectional ring AllReduce time in seconds (0 at n_chips=1)."""
  if n_chips < 1 or num_bytes < 0 or ici_bw <= 0 or hop_latency_s < 0:
    raise ValueError('Invalid allreduce parameters')
  if n_chips == 1:
    return 0.0
  bw_term = 2.0 * (n_chips - 1) / n_chips * (num_bytes / ici_bw)
  lat_term = 2.0 * (n_chips - 1) * hop_latency_s
  return bw_term + lat_term


def _kv_replication(n_kv: int, tp: int) -> tuple[int, int]:
  if n_kv % tp != 0 and tp % n_kv != 0:
    raise ValueError(f'n_kv={n_kv} and tp={tp} must divide one another')
  rep = max(1, tp // n_kv)
  heads_per_chip = (n_kv * rep) // tp
  return rep, heads_per_chip


def layout_1d_ws_decode(
    model: ServingModelSpec,
    hw: HardwareSpec,
    tp: int,
    dp: int,
    batch: int,
    seq_len: int,
) -> LayoutMetrics | None:
  """Models 1D weight-stationary decode; returns None on per-chip HBM OOM."""
  if min(tp, dp, batch) < 1 or seq_len < 0 or batch % dp != 0:
    raise ValueError('Invalid 1D layout arguments')
  b_local = batch // dp
  kv_rep, kv_heads_local = _kv_replication(model.n_kv, tp)
  weights_per_chip = (model.n_params * model.bytes_per_elem + tp - 1) // tp
  kv_per_chip = kv_cache_bytes(
      b_local,
      seq_len,
      model.n_layers,
      kv_heads_local,
      model.d_head,
      model.bytes_per_elem,
  )
  if weights_per_chip + kv_per_chip > hw.hbm_bytes:
    return None
  flops = (
      2.0 * (model.n_params / tp) * b_local
      + 4.0 * model.n_layers * b_local * seq_len * (model.n_q / tp) * model.d_head
  )
  t_math = flops / hw.peak_flops
  t_hbm = (weights_per_chip + kv_per_chip) / hw.hbm_bw
  act_bytes = b_local * model.d_model * model.bytes_per_elem
  t_comms = 2 * model.n_layers * allreduce_time_s(
      act_bytes, tp, hw.ici_bw, hw.hop_latency_s
  )
  itl_s = max(t_math, t_hbm) + t_comms
  n_total = dp * tp
  return LayoutMetrics(
      itl_s=itl_s,
      chip_sec_per_tok=(n_total * itl_s) / batch,
      t_math_s=t_math,
      t_hbm_s=t_hbm,
      t_comms_s=t_comms,
      weights_per_chip=weights_per_chip,
      kv_per_chip=kv_per_chip,
      kv_replication=kv_rep,
      n_total_chips=n_total,
      config=('1d_ws', dp, tp),
  )


def layout_2d_ws_decode(
    model: ServingModelSpec,
    hw: HardwareSpec,
    x: int,
    y: int,
    dp: int,
    batch: int,
    seq_len: int,
) -> LayoutMetrics | None:
  """Models 2D weight-stationary decode on an (x, y) mesh; None on OOM."""
  if min(x, y, dp, batch) < 1 or seq_len < 0 or batch % dp != 0:
    raise ValueError('Invalid 2D layout arguments')
  tp = x * y
  b_local = batch // dp
  kv_rep, kv_heads_local = _kv_replication(model.n_kv, tp)
  weights_per_chip = (model.n_params * model.bytes_per_elem + tp - 1) // tp
  kv_per_chip = kv_cache_bytes(
      b_local,
      seq_len,
      model.n_layers,
      kv_heads_local,
      model.d_head,
      model.bytes_per_elem,
  )
  if weights_per_chip + kv_per_chip > hw.hbm_bytes:
    return None
  flops = (
      2.0 * (model.n_params / tp) * b_local
      + 4.0 * model.n_layers * b_local * seq_len * (model.n_q / tp) * model.d_head
  )
  t_math = flops / hw.peak_flops
  t_hbm = (weights_per_chip + kv_per_chip) / hw.hbm_bw
  # With W_in[D/y, F/x] and W_out[F/x, D/y]:
  # AG_x + RS_x on D/y (one AR_x equivalent per sub-layer) plus
  # RS_y + AG_y on D/x (attention) and F/x (MLP).
  t_x_d = allreduce_time_s(
      b_local * model.d_model * model.bytes_per_elem / y,
      x,
      hw.ici_bw,
      hw.hop_latency_s,
  )
  t_y_d = allreduce_time_s(
      b_local * model.d_model * model.bytes_per_elem / x,
      y,
      hw.ici_bw,
      hw.hop_latency_s,
  )
  t_y_f = allreduce_time_s(
      b_local * model.d_ff * model.bytes_per_elem / x,
      y,
      hw.ici_bw,
      hw.hop_latency_s,
  )
  t_comms = model.n_layers * (2.0 * t_x_d + t_y_d + t_y_f)
  itl_s = max(t_math, t_hbm) + t_comms
  n_total = dp * tp
  return LayoutMetrics(
      itl_s=itl_s,
      chip_sec_per_tok=(n_total * itl_s) / batch,
      t_math_s=t_math,
      t_hbm_s=t_hbm,
      t_comms_s=t_comms,
      weights_per_chip=weights_per_chip,
      kv_per_chip=kv_per_chip,
      kv_replication=kv_rep,
      n_total_chips=n_total,
      config=('2d_ws', dp, x, y),
  )


def pareto_frontier(
    points: Sequence[tuple[Any, ...]],
) -> list[tuple[Any, ...]]:
  """Returns non-dominated (itl_s, chip_sec_per_tok, ...) sorted by itl_s."""
  ordered = sorted(points, key=lambda p: (p[0], p[1]))
  frontier: list[tuple[Any, ...]] = []
  best_cost = float('inf')
  for pt in ordered:
    itl, cost = pt[0], pt[1]
    if cost < best_cost or (frontier and itl == frontier[-1][0] and cost == best_cost):
      frontier.append(pt)
      best_cost = cost
  return frontier


def recommend_dp_tp_grid(
    model: ServingModelSpec,
    hw: HardwareSpec,
    total_chips: int,
    batch: int,
    seq_len: int,
    max_itl_s: float,
) -> LayoutMetrics | None:
  """After-class stretch: picks lowest-cost feasible (dp, tp) within max_itl."""
  if total_chips < 1 or max_itl_s <= 0:
    raise ValueError('total_chips and max_itl_s must be positive')
  best: LayoutMetrics | None = None
  for tp in range(1, total_chips + 1):
    if total_chips % tp != 0:
      continue
    dp = total_chips // tp
    if batch % dp != 0:
      continue
    if model.n_kv % tp != 0 and tp % model.n_kv != 0:
      continue
    metrics = layout_1d_ws_decode(model, hw, tp, dp, batch, seq_len)
    if metrics is None or metrics.itl_s > max_itl_s:
      continue
    if best is None or (metrics.chip_sec_per_tok, metrics.itl_s) < (
        best.chip_sec_per_tok,
        best.itl_s,
    ):
      best = metrics
  return best
