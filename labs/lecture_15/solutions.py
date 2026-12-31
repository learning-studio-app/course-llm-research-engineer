"""Lecture 15: reference solutions for PP, CP, EP and 5D planning."""

from collections.abc import Callable, Iterator
import math
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

P = jax.sharding.PartitionSpec
Plan = tuple[int, int, int, int, int]
MoePlan = tuple[int, int, int, int, int, int]


class ModelSpec(NamedTuple):
  """Dense Transformer specification for 5D parallelism planning."""

  n_params: int
  n_layers: int
  d_model: int
  d_ff: int
  n_q_heads: int
  n_kv_heads: int
  seq_len: int


class ClusterSpec(NamedTuple):
  """Two-tier cluster specification for 5D parallelism planning."""

  n_devices: int
  peak_flops: float
  hbm_gb: float
  bw_fast_bps: float
  bw_slow_bps: float
  fast_domain_size: int
  latency_s: float = 0.0


class MoeModelSpec(NamedTuple):
  """Sparse MoE Transformer specification for 6D (5D + EP) planning."""

  n_params_total: int
  n_params_active: int
  n_layers: int
  n_moe_layers: int
  d_model: int
  d_ff: int
  n_q_heads: int
  n_kv_heads: int
  n_experts: int
  top_k: int
  seq_len: int


def _powers_of_two_dividing(n: int) -> list[int]:
  if n < 1:
    return []
  vals = []
  v = 1
  while v <= n:
    if n % v == 0:
      vals.append(v)
    v *= 2
  return vals


def _is_power_of_two(n: int) -> bool:
  return n >= 1 and (n & (n - 1)) == 0


def _microbatch_count(
    dp: int, fsdp: int, global_batch_seqs: int, micro_batch_seqs: int
) -> int:
  if global_batch_seqs <= 0 or micro_batch_seqs <= 0:
    raise ValueError('Batch sizes must be positive')
  denom = dp * fsdp * micro_batch_seqs
  if denom <= 0 or global_batch_seqs % denom != 0:
    raise ValueError(
        f'global_batch_seqs ({global_batch_seqs}) not divisible by '
        f'dp*fsdp*micro_batch_seqs ({denom})'
    )
  m = global_batch_seqs // denom
  if m <= 0:
    raise ValueError(f'Micro-batch count must be positive, got {m}')
  return m


# 15.1: Pipeline bubble and activation-memory simulator.
def pipeline_bubble_ratio(p: int, m: int, virtual_stages: int = 1) -> float:
  """Returns (p - 1) / (virtual_stages * m), or 0.0 when p == 1."""
  if p < 1 or m < 1 or virtual_stages < 1:
    raise ValueError('p, m, and virtual_stages must be >= 1')
  if p == 1:
    return 0.0
  return float((p - 1) / (virtual_stages * m))


def pipeline_bubble_fraction(p: int, m: int, virtual_stages: int = 1) -> float:
  """Returns (p - 1) / (virtual_stages * m + p - 1), or 0.0 when p == 1."""
  if p < 1 or m < 1 or virtual_stages < 1:
    raise ValueError('p, m, and virtual_stages must be >= 1')
  if p == 1:
    return 0.0
  return float((p - 1) / (virtual_stages * m + p - 1))


def pipeline_peak_microbatches(
    p: int, m: int, schedule: Literal['1f1b', 'gpipe'] = '1f1b'
) -> int:
  """Returns peak in-flight micro-batches on stage 0."""
  if p < 1 or m < 1:
    raise ValueError('p and m must be >= 1')
  if schedule == 'gpipe':
    return int(m)
  if schedule == '1f1b':
    return int(min(p, m))
  raise ValueError(f'Unknown pipeline schedule: {schedule!r}')


def pp_p2p_time(
    micro_tokens: int,
    d_model: int,
    p: int,
    bw_bps: float,
    latency_s: float = 0.0,
    act_bytes: int = 2,
    virtual_stages: int = 1,
) -> float:
  """Returns one forward or backward micro-batch boundary transfer time."""
  if (
      micro_tokens < 0
      or d_model <= 0
      or p < 1
      or bw_bps <= 0
      or latency_s < 0
      or act_bytes <= 0
      or virtual_stages < 1
  ):
    raise ValueError('Invalid pipeline transfer argument')
  if p == 1 or micro_tokens == 0:
    return 0.0
  t_bw = micro_tokens * d_model * act_bytes / bw_bps
  return float(virtual_stages * max(latency_s, t_bw))


# 15.2: Exact causal Ring Attention in jax.shard_map.
def online_lse_merge(
    acc: jax.Array,
    lse: jax.Array,
    block_out: jax.Array,
    block_lse: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Stably merges two (output, logsumexp) pairs with VJP-safe empty rows."""
  empty = jnp.isneginf(lse) & jnp.isneginf(block_lse)
  total = jnp.logaddexp(
      jnp.where(empty, 0.0, lse),
      jnp.where(empty, 0.0, block_lse),
  )
  new_lse = jnp.where(empty, -jnp.inf, total)
  safe_lse = jnp.where(jnp.isfinite(new_lse), new_lse, 0.0)
  out = (
      acc * jnp.exp(lse - safe_lse)[..., None]
      + block_out * jnp.exp(block_lse - safe_lse)[..., None]
  )
  return out, new_lse


def _validate_zigzag(x: jax.Array, cp: int) -> None:
  if x.ndim < 2:
    raise ValueError(f'Expected rank >= 2, got shape {x.shape}')
  if cp < 1:
    raise ValueError(f'cp must be >= 1, got {cp}')
  if x.shape[1] % (2 * cp) != 0:
    raise ValueError(
        f'Sequence length {x.shape[1]} must be divisible by 2 * cp ({2 * cp})'
    )


def zigzag_reorder(x: jax.Array, cp: int) -> jax.Array:
  """Reorders axis 1 into cp rank pairs (r, 2*cp - 1 - r) for causal balance."""
  _validate_zigzag(x, cp)
  if cp == 1:
    return x
  n_chunks = 2 * cp
  chunk_len = x.shape[1] // n_chunks
  chunks = x.reshape(x.shape[0], n_chunks, chunk_len, *x.shape[2:])
  order = []
  for r in range(cp):
    order.extend((r, n_chunks - 1 - r))
  return chunks[:, jnp.array(order, dtype=jnp.int32), ...].reshape(x.shape)


def zigzag_restore(x: jax.Array, cp: int) -> jax.Array:
  """Inverse of zigzag_reorder along axis 1."""
  _validate_zigzag(x, cp)
  if cp == 1:
    return x
  n_chunks = 2 * cp
  chunk_len = x.shape[1] // n_chunks
  chunks = x.reshape(x.shape[0], n_chunks, chunk_len, *x.shape[2:])
  inv = [0] * n_chunks
  for r in range(cp):
    inv[r] = 2 * r
    inv[n_chunks - 1 - r] = 2 * r + 1
  return chunks[:, jnp.array(inv, dtype=jnp.int32), ...].reshape(x.shape)


def _local_attn_lse(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    q_pos: jax.Array,
    kv_pos: jax.Array,
    causal: bool,
) -> tuple[jax.Array, jax.Array]:
  scores = jnp.einsum('bqhd,bkhd->bqhk', q, k) / math.sqrt(q.shape[-1])
  if not causal:
    weights = jax.nn.softmax(scores, axis=-1)
    return (
        jnp.einsum('bqhk,bkhd->bqhd', weights, v),
        jax.nn.logsumexp(scores, axis=-1),
    )
  valid = kv_pos[:, None, None, :] <= q_pos[:, :, None, None]
  live = jnp.any(valid, axis=-1)
  masked = jnp.where(valid, scores, -jnp.inf)
  safe = jnp.where(live[..., None], masked, 0.0)
  weights = jax.nn.softmax(safe, axis=-1)
  out = jnp.einsum('bqhk,bkhd->bqhd', weights, v)
  lse = jax.nn.logsumexp(safe, axis=-1)
  return jnp.where(live[..., None], out, 0.0), jnp.where(live, lse, -jnp.inf)


def make_ring_attention(
    mesh: jax.sharding.Mesh, causal: bool = True
) -> Callable[
    [jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], jax.Array
]:
  """Returns a shard_map Ring Attention function over (q, k, v, q_pos, kv_pos)."""
  if 'cp' not in mesh.shape:
    raise ValueError(f"Axis 'cp' not in mesh {mesh.shape}")
  cp = mesh.shape['cp']
  ring_perm = [(i, (i + 1) % cp) for i in range(cp)]

  def _ring_fn(
      q: jax.Array,
      k: jax.Array,
      v: jax.Array,
      q_pos: jax.Array,
      kv_pos: jax.Array,
  ) -> jax.Array:
    acc = jax.lax.pcast(jnp.zeros(q.shape, dtype=q.dtype), 'cp', to='varying')
    lse = jax.lax.pcast(
        jnp.full(q.shape[:-1], -jnp.inf, dtype=q.dtype), 'cp', to='varying'
    )

    def _step(carry, _):
      cur_acc, cur_lse, cur_k, cur_v, cur_kv_pos = carry
      blk_out, blk_lse = _local_attn_lse(
          q, cur_k, cur_v, q_pos, cur_kv_pos, causal
      )
      cur_acc, cur_lse = online_lse_merge(cur_acc, cur_lse, blk_out, blk_lse)
      cur_k, cur_v, cur_kv_pos = jax.lax.ppermute(
          (cur_k, cur_v, cur_kv_pos), 'cp', ring_perm
      )
      return (cur_acc, cur_lse, cur_k, cur_v, cur_kv_pos), None

    (final_acc, _, _, _, _), _ = jax.lax.scan(
        _step, (acc, lse, k, v, kv_pos), None, length=cp
    )
    return final_acc

  return jax.shard_map(
      _ring_fn,
      mesh=mesh,
      in_specs=(
          P(None, 'cp', None, None),
          P(None, 'cp', None, None),
          P(None, 'cp', None, None),
          P(None, 'cp'),
          P(None, 'cp'),
      ),
      out_specs=P(None, 'cp', None, None),
  )


def ring_attention_min_seq_per_chip(
    n_q: int,
    n_kv: int,
    peak_flops: float,
    bw_bps: float,
    causal: bool = True,
) -> float:
  """Returns ideal BF16 minimum S / cp tokens/chip to hide K/V ring traffic."""
  if n_q <= 0 or n_kv <= 0 or peak_flops <= 0 or bw_bps <= 0:
    raise ValueError('n_q, n_kv, peak_flops, and bw_bps must be positive')
  factor = 2.0 if causal else 1.0
  return float(factor * (n_kv / n_q) * (peak_flops / bw_bps))


# 15.3: MoE router dispatch, load-balance loss and AllToAll cost.
def expert_capacity(
    n_tokens: int,
    top_k: int,
    n_experts: int,
    capacity_factor: float = 1.25,
) -> int:
  """Returns max(1, ceil(capacity_factor * n_tokens * top_k / n_experts))."""
  if n_tokens < 0 or top_k < 1 or n_experts < 1 or capacity_factor <= 0:
    raise ValueError('Invalid expert_capacity argument')
  return max(1, math.ceil(capacity_factor * n_tokens * top_k / n_experts))


def aux_load_balance_loss(router_logits: jax.Array, top_k: int) -> jax.Array:
  """Returns Switch auxiliary loss E * sum_i(f_i * P_i)."""
  if router_logits.ndim < 1 or router_logits.shape[-1] < 1:
    raise ValueError('router_logits must have a nonempty last expert axis')
  n_experts = router_logits.shape[-1]
  logits = router_logits.reshape(-1, n_experts)
  n_tokens = logits.shape[0]
  if n_tokens == 0:
    raise ValueError('router_logits must contain at least one token')
  if not 1 <= top_k <= n_experts:
    raise ValueError(f'top_k ({top_k}) must be in 1..{n_experts}')
  probs = jax.nn.softmax(logits, axis=-1)
  mean_prob = jnp.mean(probs, axis=0)
  _, top_idx = jax.lax.top_k(logits, top_k)
  counts = jnp.sum(
      jax.nn.one_hot(top_idx, n_experts, dtype=probs.dtype), axis=(0, 1)
  )
  frac = counts / (n_tokens * top_k)
  return n_experts * jnp.sum(frac * mean_prob)


def routing_skew_stats(
    expert_indices: np.ndarray | jax.Array,
    n_experts: int,
    ep: int,
    capacity: int,
) -> tuple[float, float]:
  """Returns (drop_fraction, max_to_mean_device_load) across ep devices."""
  if n_experts < 1 or ep < 1 or capacity < 1 or n_experts % ep != 0:
    raise ValueError('Invalid n_experts, ep, or capacity')
  flat = np.asarray(expert_indices, dtype=np.int64).reshape(-1)
  if flat.size == 0:
    return 0.0, 0.0
  if int(flat.min()) < 0 or int(flat.max()) >= n_experts:
    raise ValueError(f'Expert index out of range 0..{n_experts - 1}')
  expert_counts = np.bincount(flat, minlength=n_experts)
  dropped = int(np.maximum(expert_counts - capacity, 0).sum())
  drop_fraction = dropped / flat.size
  device_loads = expert_counts.reshape(ep, n_experts // ep).sum(axis=1)
  max_to_mean = float(device_loads.max() / device_loads.mean())
  return float(drop_fraction), max_to_mean


def ep_layer_comm_time(
    local_tokens: int,
    d_model: int,
    top_k: int,
    ep: int,
    bw_bps: float,
    topology: Literal['ring', 'switch'] = 'ring',
    act_bytes: int = 2,
    latency_s: float = 0.0,
) -> float:
  """Returns total step EP AllToAll time (4 AllToAlls) for one MoE layer."""
  if (
      local_tokens < 0
      or d_model <= 0
      or top_k < 1
      or ep < 1
      or bw_bps <= 0
      or act_bytes <= 0
      or latency_s < 0
  ):
    raise ValueError('Invalid ep_layer_comm_time argument')
  if topology not in ('ring', 'switch'):
    raise ValueError(f'Unknown topology: {topology!r}')
  if ep == 1 or local_tokens == 0:
    return 0.0
  total_bytes = ep * local_tokens * top_k * d_model * act_bytes
  if topology == 'ring':
    single = max(latency_s * (ep / 2.0), total_bytes / (4.0 * bw_bps))
  else:
    single = max(latency_s, ((ep - 1) / (ep**2)) * total_bytes / bw_bps)
  return float(4.0 * single)


# 15.4: 5D parallelism planner.
def enumerate_5d_plans(
    n_devices: int,
    n_layers: int,
    n_kv_heads: int,
    seq_len: int,
    global_batch_seqs: int,
    max_tp: int = 8,
) -> Iterator[Plan]:
  """Yields valid power-of-2 (dp, fsdp, tp, pp, cp) tuples multiplying to N."""
  if not _is_power_of_two(n_devices):
    return
  divs = _powers_of_two_dividing(n_devices)
  for tp in divs:
    if tp > max_tp or n_kv_heads % tp != 0:
      continue
    for cp in divs:
      if tp * cp > n_devices or (cp > 1 and seq_len % (2 * cp) != 0):
        continue
      for pp in divs:
        if tp * cp * pp > n_devices or n_layers % pp != 0:
          continue
        rem = n_devices // (tp * cp * pp)
        for fsdp in _powers_of_two_dividing(rem):
          dp = rem // fsdp
          if global_batch_seqs % (dp * fsdp) == 0:
            yield (dp, fsdp, tp, pp, cp)


def estimate_plan_memory_gb(
    model: ModelSpec,
    plan: Plan,
    global_batch_seqs: int,
    micro_batch_seqs: int,
    remat: bool = True,
) -> float:
  """Returns estimated per-device memory in decimal GB."""
  dp, fsdp, tp, pp, cp = plan
  m = _microbatch_count(dp, fsdp, global_batch_seqs, micro_batch_seqs)
  state_bytes = 16.0 * model.n_params / (fsdp * tp * pp)
  peak_mb = pipeline_peak_microbatches(pp, m, '1f1b')
  layers_per_stage = model.n_layers / pp
  boundary = micro_batch_seqs * model.seq_len * model.d_model * 2.0 / (tp * cp)
  if remat:
    act_per_layer = boundary
  else:
    act_per_layer = boundary * (10.0 + 2.0 * model.d_ff / model.d_model)
  act_bytes = peak_mb * layers_per_stage * act_per_layer
  return float((state_bytes + act_bytes) / 1e9)


def _dense_step_breakdown(
    model: ModelSpec,
    cluster: ClusterSpec,
    plan: Plan,
    global_batch_seqs: int,
    micro_batch_seqs: int,
) -> tuple[float, str, float]:
  dp, fsdp, tp, pp, cp = plan
  m = _microbatch_count(dp, fsdp, global_batch_seqs, micro_batch_seqs)
  n_dev = dp * fsdp * tp * pp * cp
  global_tokens = global_batch_seqs * model.seq_len
  micro_tokens = micro_batch_seqs * model.seq_len
  layers_per_stage = model.n_layers / pp

  t_compute_ideal = (
      6.0 * global_tokens * model.n_params / (n_dev * cluster.peak_flops)
  )
  bubble = pipeline_bubble_fraction(pp, m)
  t_compute = t_compute_ideal / (1.0 - bubble)

  fast = cluster.fast_domain_size
  bw_tp_cp = cluster.bw_fast_bps if tp * cp <= fast else cluster.bw_slow_bps
  bw_fsdp = (
      cluster.bw_fast_bps if tp * cp * fsdp <= fast else cluster.bw_slow_bps
  )
  bw_pp = (
      cluster.bw_fast_bps
      if tp * cp * fsdp * pp <= fast
      else cluster.bw_slow_bps
  )
  bw_dp = cluster.bw_fast_bps if n_dev <= fast else cluster.bw_slow_bps

  t_tp = (
      0.0
      if tp == 1
      else m
      * layers_per_stage
      * 4.0
      * 2.0
      * ((tp - 1) / tp)
      * ((micro_tokens / cp) * model.d_model * 2.0)
      / bw_tp_cp
  )
  d_head = model.d_model / model.n_q_heads
  t_cp = (
      0.0
      if cp == 1
      else m
      * layers_per_stage
      * 3.0
      * (cp - 1)
      * (4.0 * (micro_tokens / cp) * (model.n_kv_heads / tp) * d_head)
      / bw_tp_cp
  )
  t_fsdp = (
      0.0
      if fsdp == 1
      else m
      * 3.0
      * ((fsdp - 1) / fsdp)
      * ((model.n_params / (tp * pp)) * 2.0)
      / bw_fsdp
  )
  t_pp = (
      0.0
      if pp == 1
      else 2.0
      * m
      * max(
          cluster.latency_s,
          (micro_tokens / (tp * cp)) * model.d_model * 2.0 / bw_pp,
      )
  )
  t_dp = (
      0.0
      if dp == 1
      else 2.0
      * ((dp - 1) / dp)
      * ((model.n_params / (fsdp * tp * pp)) * 2.0)
      / bw_dp
  )
  terms = (
      ('COMPUTE', t_compute),
      ('TP', t_tp),
      ('CP', t_cp),
      ('FSDP', t_fsdp),
      ('PP', t_pp),
      ('DP', t_dp),
  )
  bottleneck, step_time = max(terms, key=lambda pair: pair[1])
  mfu = t_compute_ideal / step_time if step_time > 0 else 0.0
  return float(step_time), bottleneck, float(mfu)


def estimate_plan_step_time_s(
    model: ModelSpec,
    cluster: ClusterSpec,
    plan: Plan,
    global_batch_seqs: int,
    micro_batch_seqs: int,
) -> float:
  """Returns estimated step time in seconds combining compute and collectives."""
  step_time, _, _ = _dense_step_breakdown(
      model, cluster, plan, global_batch_seqs, micro_batch_seqs
  )
  return step_time


def choose_best_plan(
    model: ModelSpec,
    cluster: ClusterSpec,
    global_batch_seqs: int,
    micro_batch_seqs: int,
    max_tp: int = 8,
    hbm_fraction: float = 0.85,
    remat: bool = True,
) -> tuple[Plan, dict[str, float | str]]:
  """Selects the fastest feasible dense 5D plan fitting under hbm_fraction."""
  budget_gb = hbm_fraction * cluster.hbm_gb
  best: tuple[Plan, dict[str, float | str]] | None = None
  for plan in enumerate_5d_plans(
      cluster.n_devices,
      model.n_layers,
      model.n_kv_heads,
      model.seq_len,
      global_batch_seqs,
      max_tp=max_tp,
  ):
    if global_batch_seqs % (plan[0] * plan[1] * micro_batch_seqs) != 0:
      continue
    mem_gb = estimate_plan_memory_gb(
        model, plan, global_batch_seqs, micro_batch_seqs, remat=remat
    )
    if mem_gb > budget_gb:
      continue
    step_time, bottleneck, mfu = _dense_step_breakdown(
        model, cluster, plan, global_batch_seqs, micro_batch_seqs
    )
    if best is None or step_time < float(best[1]['step_time_s']):
      best = (
          plan,
          {
              'memory_gb': mem_gb,
              'step_time_s': step_time,
              'mfu_est': mfu,
              'bottleneck': bottleneck,
          },
      )
  if best is None:
    raise ValueError(
        f'No feasible 5D plan fits within {budget_gb:.2f} GB HBM budget.'
    )
  return best


def choose_best_moe_plan(
    model: MoeModelSpec,
    cluster: ClusterSpec,
    global_batch_seqs: int,
    micro_batch_seqs: int,
    max_tp: int = 8,
    hbm_fraction: float = 0.85,
    remat: bool = True,
) -> tuple[MoePlan, dict[str, float | str]]:
  """Selects the fastest feasible (dp, fsdp, tp, pp, cp, ep) MoE plan."""
  if model.n_params_active > model.n_params_total:
    raise ValueError('n_params_active cannot exceed n_params_total')
  dense_proxy = ModelSpec(
      n_params=model.n_params_active,
      n_layers=model.n_layers,
      d_model=model.d_model,
      d_ff=model.d_ff,
      n_q_heads=model.n_q_heads,
      n_kv_heads=model.n_kv_heads,
      seq_len=model.seq_len,
  )
  extra_expert_params = model.n_params_total - model.n_params_active
  budget_gb = hbm_fraction * cluster.hbm_gb
  best: tuple[MoePlan, dict[str, float | str]] | None = None

  for plan in enumerate_5d_plans(
      cluster.n_devices,
      model.n_layers,
      model.n_kv_heads,
      model.seq_len,
      global_batch_seqs,
      max_tp=max_tp,
  ):
    dp, fsdp, tp, pp, cp = plan
    if global_batch_seqs % (dp * fsdp * micro_batch_seqs) != 0:
      continue
    m = global_batch_seqs // (dp * fsdp * micro_batch_seqs)
    base_mem_gb = estimate_plan_memory_gb(
        dense_proxy, plan, global_batch_seqs, micro_batch_seqs, remat=remat
    )
    base_time, base_bn, _ = _dense_step_breakdown(
        dense_proxy, cluster, plan, global_batch_seqs, micro_batch_seqs
    )
    t_ideal = (
        6.0
        * global_batch_seqs
        * model.seq_len
        * model.n_params_active
        / (cluster.n_devices * cluster.peak_flops)
    )
    local_tokens = max(1, (micro_batch_seqs * model.seq_len) // cp)
    moe_layers_per_stage = model.n_moe_layers / pp

    for ep in _powers_of_two_dividing(math.gcd(model.n_experts, dp * fsdp)):
      expert_mem_gb = 16.0 * extra_expert_params / (ep * pp) / 1e9
      mem_gb = base_mem_gb + expert_mem_gb
      if mem_gb > budget_gb:
        continue
      bw_ep = (
          cluster.bw_fast_bps
          if tp * cp * ep <= cluster.fast_domain_size
          else cluster.bw_slow_bps
      )
      t_ep = (
          m
          * moe_layers_per_stage
          * ep_layer_comm_time(
              local_tokens,
              model.d_model,
              model.top_k,
              ep,
              bw_ep,
              latency_s=cluster.latency_s,
          )
      )
      if t_ep > base_time:
        step_time, bottleneck = t_ep, 'EP'
      else:
        step_time, bottleneck = base_time, base_bn
      if best is None or step_time < float(best[1]['step_time_s']):
        best = (
            (dp, fsdp, tp, pp, cp, ep),
            {
                'memory_gb': mem_gb,
                'step_time_s': step_time,
                'mfu_est': t_ideal / step_time if step_time > 0 else 0.0,
                'bottleneck': bottleneck,
            },
        )
  if best is None:
    raise ValueError(
        f'No feasible MoE plan fits within {budget_gb:.2f} GB HBM budget.'
    )
  return best
