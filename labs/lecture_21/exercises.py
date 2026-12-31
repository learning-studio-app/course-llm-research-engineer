"""Lecture 21: starter exercises for high-throughput inference I."""

from collections.abc import Mapping, Sequence
import dataclasses
import math
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp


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
  inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_f), axis=-1, keepdims=True) + eps)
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
          jax.random.normal(
              keys[4], (cfg.n_layers, cfg.d_model, cfg.d_model)
          )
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
  """Returns a zero-initialized KVCache with [L, B, max_len, n_kv, d_h] arrays.

  Reject nonpositive batch_size or max_len with ValueError. Set pos to scalar
  jnp.int32(0).
  """
  raise NotImplementedError('init_kv_cache')


def update_kv_cache(
    cache: KVCache,
    layer_idx: int | jax.Array,
    k_new: jax.Array,
    v_new: jax.Array,
) -> KVCache:
  """Writes k_new (already rotated) and v_new (unrotated) at cache.pos.

  Use jax.lax.dynamic_update_slice into layer_idx without advancing cache.pos.
  Cast updates to cache.k.dtype / cache.v.dtype.
  """
  raise NotImplementedError('update_kv_cache')


def cached_forward_step(
    params: Mapping[str, Any],
    token_ids: jax.Array,
    cache: KVCache,
    cfg: ModelConfig,
) -> tuple[jax.Array, KVCache]:
  """Runs prefill or single-token decode and returns (logits, updated_cache).

  Rotate Q and K at positions cache.pos + jnp.arange(step_len) before calling
  update_kv_cache; store V without RoPE. Query row i attends to keys 0..pos+i.
  Advance cache.pos by step_len once after all layers. Reject step_len < 1 or
  step_len > max_len with ValueError.
  """
  raise NotImplementedError('cached_forward_step')


def kv_cache_bytes(
    batch_size: int,
    seq_len: int,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    bytes_per_elem: int = 2,
) -> int:
  """Returns 2 * n_layers * batch_size * seq_len * n_kv_heads * head_dim * b."""
  raise NotImplementedError('kv_cache_bytes')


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
  """Returns (t_math_s, t_hbm_s, itl_s, tok_per_s, b_crit) for one decode step.

  Compute time includes linear projections (2 * P * B) and attention dot
  products (4 * L * B * S * n_q * d_head). Memory time streams weights plus the
  per-sequence KV cache across the batch. b_crit is (peak / bw) * (b / 2).
  """
  raise NotImplementedError('decode_step_roofline')


def prefill_then_decode_trace_count(
    params: Mapping[str, Any],
    prompt_ids: jax.Array,
    n_decode_steps: int,
    max_len: int,
    cfg: ModelConfig,
) -> tuple[int, int]:
  """After-class stretch: returns (prefill_traces, decode_traces).

  Wrap cached_forward_step in one jax.jit closure with a Python trace counter,
  run one prefill on prompt_ids, then run n_decode_steps greedy single-token
  decode calls. A static-shape cache compiles the decode step only once.
  """
  raise NotImplementedError('prefill_then_decode_trace_count')


# ---------------------------------------------------------------------------
# 21.2: Paged KV block table and copy-on-write attention.
# ---------------------------------------------------------------------------
class BlockAllocator:
  """Reference-counted fixed-size physical KV block allocator.

  Maintain a free stack, ref_counts (list[int] of length num_blocks),
  per-sequence block tables, and per-sequence token lengths. Expose:
    - num_free property
    - block_table(seq_id) -> list[int]
    - seq_len(seq_id) -> int
    - append_slot(seq_id) -> tuple[int, int, int | None]
    - fork_sequence_cow(src_seq_id, dst_seq_id) -> None
    - free(seq_id) -> None
  """

  def __init__(self, num_blocks: int, block_size: int) -> None:
    self.num_blocks = num_blocks
    self.block_size = block_size
    self.ref_counts: list[int] = []
    raise NotImplementedError('BlockAllocator')

  @property
  def num_free(self) -> int:
    raise NotImplementedError('BlockAllocator.num_free')

  def block_table(self, seq_id: int) -> list[int]:
    raise NotImplementedError('BlockAllocator.block_table')

  def seq_len(self, seq_id: int) -> int:
    raise NotImplementedError('BlockAllocator.seq_len')

  def append_slot(self, seq_id: int) -> tuple[int, int, int | None]:
    raise NotImplementedError('BlockAllocator.append_slot')

  def fork_sequence_cow(self, src_seq_id: int, dst_seq_id: int) -> None:
    raise NotImplementedError('BlockAllocator.fork_sequence_cow')

  def free(self, seq_id: int) -> None:
    raise NotImplementedError('BlockAllocator.free')


def append_slot(
    allocator: BlockAllocator, seq_id: int
) -> tuple[int, int, int | None]:
  """Allocates the next KV slot and returns (phys_block, offset, copy_src).

  Allocate a fresh block on crossing a block_size boundary. If writing into a
  shared block (ref_count > 1), allocate a fresh block, decrement the old
  ref_count, update the sequence's block table, and return the old block id as
  copy_src. Raise RuntimeError if no free physical block remains.
  """
  raise NotImplementedError('append_slot')


def fork_sequence_cow(
    allocator: BlockAllocator, src_seq_id: int, dst_seq_id: int
) -> None:
  """Shares src_seq_id's physical blocks with dst_seq_id, incrementing refs."""
  raise NotImplementedError('fork_sequence_cow')


def paged_attention_step(
    q: jax.Array,
    k_pool: jax.Array,
    v_pool: jax.Array,
    block_table: jax.Array,
    seq_len: int | jax.Array,
) -> jax.Array:
  """Computes single-sequence GQA decode attention over paged KV pools.

  Args:
    q: Query tensor of shape [n_q, head_dim].
    k_pool: Key pool of shape [num_blocks, block_size, n_kv, head_dim].
    v_pool: Value pool of shape [num_blocks, block_size, n_kv, head_dim].
    block_table: Physical block indices of shape [max_blocks].
    seq_len: Number of valid tokens currently stored for this sequence.
  """
  raise NotImplementedError('paged_attention_step')


def internal_fragmentation_ratio(
    seq_lens: Sequence[int], block_size: int
) -> float:
  """Returns unused allocated slots divided by total allocated slots."""
  raise NotImplementedError('internal_fragmentation_ratio')


def prefix_hash_reuse(
    allocator: BlockAllocator,
    seq_id: int,
    token_ids: Sequence[int],
    prefix_cache: dict[str, int],
) -> tuple[list[int], int]:
  """After-class stretch: reuses full prefix blocks via chained SHA-256 hashes.

  Registers seq_id in allocator with its resolved block table and length
  len(token_ids). Only complete blocks of block_size tokens are inserted into
  or reused from prefix_cache. Returns (block_table, num_reused_blocks).
  """
  raise NotImplementedError('prefix_hash_reuse')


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


class ContinuousBatcher:
  """Iteration-level scheduler with chunked prefill and LIFO preemption."""

  def __init__(
      self, allocator: BlockAllocator, token_budget: int, max_batch: int
  ) -> None:
    self.allocator = allocator
    self.token_budget = token_budget
    self.max_batch = max_batch
    raise NotImplementedError('ContinuousBatcher')

  def schedule_step(
      self, waiting: list[RequestState], running: list[RequestState]
  ) -> tuple[list[ScheduledItem], list[int]]:
    raise NotImplementedError('ContinuousBatcher.schedule_step')


def schedule_step(
    batcher: ContinuousBatcher,
    waiting: list[RequestState],
    running: list[RequestState],
) -> tuple[list[ScheduledItem], list[int]]:
  """Schedules one iteration and returns (scheduled_items, preempted_ids).

  Reclaim finished requests first. Each active decode consumes 1 token of
  token_budget; remaining budget advances in-progress prefills then admits new
  requests from waiting up to max_batch. On block exhaustion, preempt the most
  recently admitted running request (LIFO), free its blocks, fold decoded into
  prompt_len (and subtract from output_len) with prefilled = 0, and push it to
  the front of waiting. Raise ValueError if a single request cannot fit.
  """
  raise NotImplementedError('schedule_step')


def simulate_workload(
    requests: Sequence[RequestState],
    mode: Literal['static', 'continuous'],
    num_blocks: int = 256,
    block_size: int = 16,
    token_budget: int = 64,
    max_batch: int = 8,
) -> dict[str, float]:
  """Simulates a request trace under static or continuous batching.

  Does not mutate the input RequestState objects. Returns a dict containing
  mean_ttft, mean_itl, p99_itl, tokens_per_step, total_output_tokens, and
  total_steps.
  """
  raise NotImplementedError('simulate_workload')


def compare_swap_vs_recompute(
    kv_bytes: int,
    pcie_bw: float,
    prefill_flops: float,
    effective_flops: float,
) -> dict[str, Any]:
  """After-class stretch: compares host swap round-trip against recompute."""
  raise NotImplementedError('compare_swap_vs_recompute')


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
  """Builds a 2D (dp, tp) Auto mesh and no-replication NamedShardings.

  Shards K and V as [L, B, S, n_kv, d_h] across ('dp', 'tp') and replicates the
  scalar write cursor. Requires n_kv % tp == 0.
  """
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
  raise NotImplementedError('allreduce_time_s')


def layout_1d_ws_decode(
    model: ServingModelSpec,
    hw: HardwareSpec,
    tp: int,
    dp: int,
    batch: int,
    seq_len: int,
) -> LayoutMetrics | None:
  """Models 1D weight-stationary decode; returns None on per-chip HBM OOM.

  Shards weights by tp and KV heads along tp with replication factor
  max(1, tp // model.n_kv) (requiring divisibility between tp and model.n_kv).
  Charges 2 * model.n_layers ring AllReduces over tp chips per decode step.
  """
  raise NotImplementedError('layout_1d_ws_decode')


def layout_2d_ws_decode(
    model: ServingModelSpec,
    hw: HardwareSpec,
    x: int,
    y: int,
    dp: int,
    batch: int,
    seq_len: int,
) -> LayoutMetrics | None:
  """Models 2D weight-stationary decode on an (x, y) mesh; None on OOM.

  Splits weights across x * y and models per-layer AllGather/ReduceScatter
  pairs along x (on D/y) and y (on F/x for MLP, D/x for attention), reducing
  to layout_1d_ws_decode when y == 1.
  """
  raise NotImplementedError('layout_2d_ws_decode')


def pareto_frontier(
    points: Sequence[tuple[Any, ...]],
) -> list[tuple[Any, ...]]:
  """Returns non-dominated (itl_s, chip_sec_per_tok, ...) sorted by itl_s."""
  raise NotImplementedError('pareto_frontier')


def recommend_dp_tp_grid(
    model: ServingModelSpec,
    hw: HardwareSpec,
    total_chips: int,
    batch: int,
    seq_len: int,
    max_itl_s: float,
) -> LayoutMetrics | None:
  """After-class stretch: picks lowest-cost feasible (dp, tp) within max_itl."""
  raise NotImplementedError('recommend_dp_tp_grid')
