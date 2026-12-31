"""Lecture 13: starter exercises for meshes, collectives, DP and FSDP."""

from collections.abc import Callable, Sequence
from typing import Any, Literal, TypeVar

import jax

_Tree = TypeVar('_Tree')


# 13.1: Build a mesh and inspect sharded pytrees.
def make_device_mesh(
    mesh_shape: Sequence[int], axis_names: Sequence[str]
) -> jax.sharding.Mesh:
  """Returns an Auto-mode Mesh spanning all visible JAX devices.

  Validate that mesh_shape and axis_names have equal length, every dimension is
  positive, axis names are unique, and math.prod(mesh_shape) ==
  jax.device_count(); otherwise raise ValueError. Pass
  axis_types=(jax.sharding.AxisType.Auto,) * len(mesh_shape) to jax.make_mesh.
  """
  raise NotImplementedError('make_device_mesh')


def shard_tree(
    tree: _Tree, mesh: jax.sharding.Mesh, spec_tree: Any
) -> _Tree:
  """Places every array leaf of tree onto NamedSharding(mesh, spec).

  Use jax.tree_util.tree_map and jax.device_put, preserving container structure.
  """
  raise NotImplementedError('shard_tree')


def local_tree_bytes(tree: Any) -> int:
  """Returns bytes held on one device across all JAX array leaves.

  Sum shard.data.size * shard.data.dtype.itemsize using
  leaf.addressable_shards[0] for every jax.Array leaf, returning a Python int.
  Skip non-array leaves and empty containers.
  """
  raise NotImplementedError('local_tree_bytes')


def sharded_init(
    init_fn: Callable[[jax.Array], _Tree], key: jax.Array, shardings: Any
) -> _Tree:
  """Runs init_fn(key) under jax.jit with out_shardings=shardings."""
  raise NotImplementedError('sharded_init')


# 13.2: Collective communication cost model and overlap roofline.
def all_gather_time(
    total_bytes: float,
    n_devices: int,
    bw_bps: float,
    latency_s: float = 0.0,
) -> float:
  """Returns ring AllGather time in seconds for total logical tensor bytes.

  Return 0.0 when n_devices == 1 or total_bytes == 0. Otherwise return
  max(latency_s * (n_devices / 2.0),
      ((n_devices - 1) / n_devices) * total_bytes / bw_bps).
  Reject n_devices < 1, negative total_bytes/latency_s, or bw_bps <= 0 with
  ValueError.
  """
  raise NotImplementedError('all_gather_time')


def reduce_scatter_time(
    total_bytes: float,
    n_devices: int,
    bw_bps: float,
    latency_s: float = 0.0,
) -> float:
  """Returns ring ReduceScatter time in seconds (symmetric to AllGather)."""
  raise NotImplementedError('reduce_scatter_time')


def all_reduce_time(
    total_bytes: float,
    n_devices: int,
    bw_bps: float,
    latency_s: float = 0.0,
) -> float:
  """Returns ring AllReduce time in seconds (2 * all_gather_time)."""
  raise NotImplementedError('all_reduce_time')


def all_to_all_time(
    total_bytes: float,
    n_devices: int,
    bw_bps: float,
    topology: Literal['ring', 'switch'] = 'ring',
    latency_s: float = 0.0,
) -> float:
  """Returns AllToAll time in seconds for a ring or switch fabric.

  Return 0.0 when n_devices == 1 or total_bytes == 0. For 'ring', return
  max(latency_s * (n_devices / 2.0), total_bytes / (4.0 * bw_bps)). For
  'switch', return
  max(latency_s, ((n_devices - 1) / (n_devices ** 2)) * total_bytes / bw_bps).
  Raise ValueError for invalid counts, rates, or unknown topologies.
  """
  raise NotImplementedError('all_to_all_time')


def critical_link_tokens(
    peak_flops: float,
    bw_bps: float,
    mode: Literal['dp', 'fsdp'] = 'fsdp',
    grad_bytes: int = 2,
    weight_bytes: int = 2,
) -> float:
  """Returns large-N whole-step balance tokens/chip equating 6*b*P/C to T_comm.

  For 'dp', T_comm_step = 2 * grad_bytes * P / bw_bps.
  For 'fsdp', T_comm_step = (2 * weight_bytes + grad_bytes) * P / bw_bps.
  Note that P cancels. Reject nonpositive inputs or unknown mode with
  ValueError.
  """
  raise NotImplementedError('critical_link_tokens')


def torus_all_reduce_time(
    total_bytes: float,
    axis_lengths: Sequence[int],
    bw_per_axis_bps: float,
    latency_s: float = 0.0,
) -> float:
  """Returns multi-axis torus AllReduce time in seconds.

  Keep only active axes with length > 1. With d active axes and
  n_total = prod(active), effective bandwidth is d * bw_per_axis_bps and
  per-phase latency is latency_s * (sum(active) / 2.0). Return 2.0 times the
  max of latency and bandwidth terms (0.0 if no axis exceeds 1 or
  total_bytes == 0). Reject any axis length < 1 or invalid rates/bytes with
  ValueError.
  """
  raise NotImplementedError('torus_all_reduce_time')


# 13.3: Data-parallel train step and HLO inspection.
def make_dp_step(
    train_step: Callable[[Any, Any], tuple[Any, Any]],
    mesh: jax.sharding.Mesh,
    axis_name: str = 'data',
) -> Any:
  """Returns jax.jit(train_step) for replicated state and batch-sharded input.

  Expect state replicated with P() and batch leaves sharded with
  P(axis_name, None), returning replicated (new_state, metrics). Raise
  ValueError if axis_name is not in mesh.shape.
  """
  raise NotImplementedError('make_dp_step')


def count_hlo_collectives(
    compiled_fn: Any, *sample_args: Any
) -> dict[str, int]:
  """Counts collective op invocations in compiled HLO text.

  Lower and compile compiled_fn with *sample_args, inspect .as_text(), and
  return {'all-reduce': ..., 'all-gather': ..., 'reduce-scatter': ...,
  'all-to-all': ...} matching exact whitespace-preceded op calls like
  ' all-reduce(' without counting names, comments, or -start/-done variants.
  """
  raise NotImplementedError('count_hlo_collectives')


# 13.4: FSDP-sharded state and memory audit.
def zero_memory_bytes(num_params: int, n_devices: int, stage: int) -> float:
  """Returns per-device model-state bytes for ZeRO stages 0-3.

  Assumes 16 bytes/param (2 bf16 weights + 2 bf16 grads + 12 fp32 state):
    stage 0: 16 * P
    stage 1: 4 * P + 12 * P / N
    stage 2: 2 * P + 14 * P / N
    stage 3: 16 * P / N
  Raise ValueError for negative num_params, n_devices < 1, or stage not in 0..3.
  """
  raise NotImplementedError('zero_memory_bytes')


def build_fsdp_shardings(
    abstract_tree: Any,
    mesh: jax.sharding.Mesh,
    axis_name: str = 'fsdp',
    min_ndim: int = 2,
) -> Any:
  """Returns a pytree of NamedShardings implementing FSDP placement.

  For each leaf with ndim >= min_ndim, pick the largest dimension divisible by
  mesh.shape[axis_name]. Exclude axis 0 before ranking for stacked 3D tensors
  (layers, ...). Keep 2D stacked norm/bias leaves replicated (when the last
  DictKey name, lowercased, contains 'norm' or 'bias', or equals 'ln' or starts
  with 'ln_'). Replicate all other leaves with P(). Raise ValueError if
  axis_name is missing from mesh.shape or min_ndim < 1.
  """
  raise NotImplementedError('build_fsdp_shardings')


def make_fsdp_step(
    train_step: Callable[[Any, Any], tuple[Any, Any]],
    state_shardings: Any,
    mesh: jax.sharding.Mesh,
    axis_name: str = 'fsdp',
) -> Any:
  """Returns jax.jit(train_step) with FSDP state shardings and buffer donation.

  Shard batch leaves with P(axis_name, None), replicate returned metrics with
  P(), and set donate_argnums=(0,). Raise ValueError if axis_name is not in
  mesh.shape.
  """
  raise NotImplementedError('make_fsdp_step')


def build_hsdp_shardings(
    abstract_tree: Any,
    mesh: jax.sharding.Mesh,
    dp_axis: str = 'dp',
    fsdp_axis: str = 'fsdp',
    min_ndim: int = 2,
) -> tuple[Any, jax.sharding.NamedSharding]:
  """Returns (state_shardings, batch_sharding) for 2D HSDP.

  Shard state leaves only along fsdp_axis (reusing build_fsdp_shardings) so
  state is replicated across dp_axis. Shard the batch across both axes with
  P((dp_axis, fsdp_axis), None). Raise ValueError if either axis is missing
  from mesh.shape.
  """
  raise NotImplementedError('build_hsdp_shardings')
