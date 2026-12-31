"""Lecture 15: starter exercises for PP, CP, EP and 5D planning."""

from collections.abc import Callable, Iterator
from typing import Literal, NamedTuple

import jax
import numpy as np

Plan = tuple[int, int, int, int, int]
MoePlan = tuple[int, int, int, int, int, int]


class ModelSpec(NamedTuple):
  """Dense Transformer specification for 5D parallelism planning.

  Attributes:
    n_params: Total parameter count.
    n_layers: Number of Transformer layers.
    d_model: Hidden dimension.
    d_ff: MLP intermediate dimension.
    n_q_heads: Number of query heads.
    n_kv_heads: Number of key/value heads.
    seq_len: Sequence length in tokens.
  """

  n_params: int
  n_layers: int
  d_model: int
  d_ff: int
  n_q_heads: int
  n_kv_heads: int
  seq_len: int


class ClusterSpec(NamedTuple):
  """Two-tier cluster specification for 5D parallelism planning.

  Attributes:
    n_devices: Total number of accelerators.
    peak_flops: Dense BF16 FLOP/s per accelerator.
    hbm_gb: HBM capacity per accelerator in decimal GB.
    bw_fast_bps: Fast intra-node/intra-slice egress bandwidth in bytes/s.
    bw_slow_bps: Slow inter-node/inter-slice egress bandwidth in bytes/s.
    fast_domain_size: Number of accelerators inside one fast domain.
    latency_s: Optional per-hop point-to-point latency in seconds.
  """

  n_devices: int
  peak_flops: float
  hbm_gb: float
  bw_fast_bps: float
  bw_slow_bps: float
  fast_domain_size: int
  latency_s: float = 0.0


class MoeModelSpec(NamedTuple):
  """Sparse MoE Transformer specification for 6D (5D + EP) planning.

  Attributes:
    n_params_total: Total parameters across dense and all expert weights.
    n_params_active: Active parameters per token.
    n_layers: Total Transformer layers.
    n_moe_layers: Number of layers containing routed MoE FFNs.
    d_model: Hidden dimension.
    d_ff: Per-expert MLP intermediate dimension.
    n_q_heads: Number of query heads.
    n_kv_heads: Number of key/value heads.
    n_experts: Total routed experts per MoE layer.
    top_k: Number of experts activated per token.
    seq_len: Sequence length in tokens.
  """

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


# 15.1: Pipeline bubble and activation-memory simulator.
def pipeline_bubble_ratio(p: int, m: int, virtual_stages: int = 1) -> float:
  """Returns (p - 1) / (virtual_stages * m), or 0.0 when p == 1.

  Reject p < 1, m < 1, or virtual_stages < 1 with ValueError.
  """
  raise NotImplementedError('pipeline_bubble_ratio')


def pipeline_bubble_fraction(p: int, m: int, virtual_stages: int = 1) -> float:
  """Returns (p - 1) / (virtual_stages * m + p - 1), or 0.0 when p == 1.

  Reject p < 1, m < 1, or virtual_stages < 1 with ValueError.
  """
  raise NotImplementedError('pipeline_bubble_fraction')


def pipeline_peak_microbatches(
    p: int, m: int, schedule: Literal['1f1b', 'gpipe'] = '1f1b'
) -> int:
  """Returns peak in-flight micro-batches on stage 0.

  Returns m for 'gpipe' and min(p, m) for '1f1b'. Raise ValueError for p < 1,
  m < 1, or unknown schedule.
  """
  raise NotImplementedError('pipeline_peak_microbatches')


def pp_p2p_time(
    micro_tokens: int,
    d_model: int,
    p: int,
    bw_bps: float,
    latency_s: float = 0.0,
    act_bytes: int = 2,
    virtual_stages: int = 1,
) -> float:
  """Returns one forward or backward micro-batch boundary transfer time.

  Returns 0.0 when p == 1 or micro_tokens == 0; otherwise
  virtual_stages * max(latency_s, micro_tokens * d_model * act_bytes / bw_bps).
  Reject invalid counts/rates with ValueError.
  """
  raise NotImplementedError('pp_p2p_time')


# 15.2: Exact causal Ring Attention in jax.shard_map.
def online_lse_merge(
    acc: jax.Array,
    lse: jax.Array,
    block_out: jax.Array,
    block_lse: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Stably merges two (output, logsumexp) pairs with VJP-safe empty rows.

  Shapes are (..., Q, d) for outputs and (..., Q) for log-normalizers (or
  (..., d) and (...) with trailing head/dim broadcast). Substitute finite zeros
  into logaddexp where both lse and block_lse are -inf, restore -inf, and use
  safe_lse = where(isfinite(new_lse), new_lse, 0.0) in the exponential weights.
  Two empty rows merge to (0, -inf) with finite zero output gradients.
  """
  raise NotImplementedError('online_lse_merge')


def zigzag_reorder(x: jax.Array, cp: int) -> jax.Array:
  """Reorders axis 1 into cp rank pairs (r, 2*cp - 1 - r) for causal balance.

  Require x.ndim >= 2, cp >= 1, and x.shape[1] % (2 * cp) == 0 (ValueError).
  """
  raise NotImplementedError('zigzag_reorder')


def zigzag_restore(x: jax.Array, cp: int) -> jax.Array:
  """Inverse of zigzag_reorder along axis 1.

  Require x.ndim >= 2, cp >= 1, and x.shape[1] % (2 * cp) == 0 (ValueError).
  """
  raise NotImplementedError('zigzag_restore')


def make_ring_attention(
    mesh: jax.sharding.Mesh, causal: bool = True
) -> Callable[
    [jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], jax.Array
]:
  """Returns a shard_map Ring Attention function over (q, k, v, q_pos, kv_pos).

  Expects q, k, v of shape (B, S, H, d) sharded on P(None, 'cp', None, None)
  and q_pos, kv_pos of shape (B, S) sharded on P(None, 'cp'). Use jax.lax.scan
  for cp = mesh.shape['cp'] steps and jax.lax.ppermute to rotate (k, v, kv_pos)
  around the ring. Mark initial (acc, lse) carry arrays as varying along 'cp'
  via jax.lax.pcast(..., 'cp', to='varying'). Raise ValueError if 'cp' is not
  in mesh.shape.
  """
  raise NotImplementedError('make_ring_attention')


def ring_attention_min_seq_per_chip(
    n_q: int,
    n_kv: int,
    peak_flops: float,
    bw_bps: float,
    causal: bool = True,
) -> float:
  """Returns ideal BF16 minimum S / cp tokens/chip to hide K/V ring traffic.

  Returns (2.0 if causal else 1.0) * (n_kv / n_q) * (peak_flops / bw_bps).
  Reject nonpositive inputs with ValueError.
  """
  raise NotImplementedError('ring_attention_min_seq_per_chip')


# 15.3: MoE router dispatch, load-balance loss and AllToAll cost.
def expert_capacity(
    n_tokens: int,
    top_k: int,
    n_experts: int,
    capacity_factor: float = 1.25,
) -> int:
  """Returns max(1, ceil(capacity_factor * n_tokens * top_k / n_experts)).

  Reject negative n_tokens or nonpositive top_k/n_experts/capacity_factor with
  ValueError.
  """
  raise NotImplementedError('expert_capacity')


def aux_load_balance_loss(router_logits: jax.Array, top_k: int) -> jax.Array:
  """Returns Switch auxiliary loss E * sum_i(f_i * P_i).

  Flattens leading axes of router_logits to (n_tokens, E). P_i is mean softmax
  probability per expert; f_i is count of top-k selections divided by
  n_tokens * top_k (so uniform routing yields 1.0). Reject invalid top_k or
  empty tokens with ValueError.
  """
  raise NotImplementedError('aux_load_balance_loss')


def routing_skew_stats(
    expert_indices: np.ndarray | jax.Array,
    n_experts: int,
    ep: int,
    capacity: int,
) -> tuple[float, float]:
  """Returns (drop_fraction, max_to_mean_device_load) across ep devices.

  Device r owns experts [r * (E // ep), (r + 1) * (E // ep)). Compute
  max_to_mean_device_load BEFORE dropping overflow tokens above capacity.
  Reject invalid counts, ep not dividing n_experts, or out-of-range indices
  with ValueError.
  """
  raise NotImplementedError('routing_skew_stats')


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
  """Returns total step EP AllToAll time (4 AllToAlls) for one MoE layer.

  Uses total_bytes = ep * local_tokens * top_k * d_model * act_bytes and
  returns 0.0 when ep == 1 or local_tokens == 0. Reject invalid inputs or
  unknown topology with ValueError.
  """
  raise NotImplementedError('ep_layer_comm_time')


# 15.4: 5D parallelism planner.
def enumerate_5d_plans(
    n_devices: int,
    n_layers: int,
    n_kv_heads: int,
    seq_len: int,
    global_batch_seqs: int,
    max_tp: int = 8,
) -> Iterator[Plan]:
  """Yields valid power-of-2 (dp, fsdp, tp, pp, cp) tuples multiplying to N.

  Enforces tp <= max_tp, n_kv_heads % tp == 0, n_layers % pp == 0,
  seq_len % (2 * cp) == 0 when cp > 1, and global_batch_seqs % (dp * fsdp) == 0.
  """
  raise NotImplementedError('enumerate_5d_plans')


def estimate_plan_memory_gb(
    model: ModelSpec,
    plan: Plan,
    global_batch_seqs: int,
    micro_batch_seqs: int,
    remat: bool = True,
) -> float:
  """Returns estimated per-device memory in decimal GB.

  Rejects nonintegral or zero m = global_batch_seqs / (dp * fsdp *
  micro_batch_seqs) with ValueError. Model state is 16 * P / (fsdp * tp * pp).
  With remat=True, activation bytes per layer equal the sequence-parallel
  boundary residual micro_batch_seqs * S * D * 2 / (tp * cp), multiplied by
  pipeline_peak_microbatches(pp, m, '1f1b') * (n_layers / pp). With
  remat=False, multiply that per-layer residual by (10 + 2 * d_ff / d_model).
  """
  raise NotImplementedError('estimate_plan_memory_gb')


def estimate_plan_step_time_s(
    model: ModelSpec,
    cluster: ClusterSpec,
    plan: Plan,
    global_batch_seqs: int,
    micro_batch_seqs: int,
) -> float:
  """Returns estimated step time in seconds combining compute and collectives.

  Scales ideal compute 6 * B_global * P / (N * C) by 1 / (1 - bubble_fraction)
  and takes the maximum against overlapped TP, CP, FSDP, PP P2P, and deferred
  DP communication times, assigning bw_fast_bps within cluster.fast_domain_size
  and bw_slow_bps once a collective's domain (tp*cp, tp*cp*fsdp, tp*cp*fsdp*pp,
  or n_devices) exceeds fast_domain_size.
  """
  raise NotImplementedError('estimate_plan_step_time_s')


def choose_best_plan(
    model: ModelSpec,
    cluster: ClusterSpec,
    global_batch_seqs: int,
    micro_batch_seqs: int,
    max_tp: int = 8,
    hbm_fraction: float = 0.85,
    remat: bool = True,
) -> tuple[Plan, dict[str, float | str]]:
  """Selects the fastest feasible dense 5D plan fitting under hbm_fraction.

  Returns (best_plan, report) where report has keys 'memory_gb', 'step_time_s',
  'mfu_est', and 'bottleneck'. Raises ValueError if no plan is feasible.
  """
  raise NotImplementedError('choose_best_plan')


def choose_best_moe_plan(
    model: MoeModelSpec,
    cluster: ClusterSpec,
    global_batch_seqs: int,
    micro_batch_seqs: int,
    max_tp: int = 8,
    hbm_fraction: float = 0.85,
    remat: bool = True,
) -> tuple[MoePlan, dict[str, float | str]]:
  """Selects the fastest feasible (dp, fsdp, tp, pp, cp, ep) MoE plan.

  Requires ep to be a power of 2 dividing both model.n_experts and dp * fsdp,
  adds EP AllToAll communication (4 AllToAlls per MoE layer on bw_fast_bps when
  tp * cp * ep <= fast_domain_size else bw_slow_bps), and computes FLOPs using
  model.n_params_active. Returns (best_plan, report) or raises ValueError.
  """
  raise NotImplementedError('choose_best_moe_plan')
