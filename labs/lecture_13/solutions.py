"""Lecture 13: reference solutions for meshes, collectives, DP and FSDP."""

from collections.abc import Callable, Sequence
import math
import re
from typing import Any, Literal, TypeVar

import jax

_Tree = TypeVar('_Tree')
_P = jax.sharding.PartitionSpec

_COLLECTIVE_PATTERNS = (
    ('all-reduce', re.compile(r'(?<=\s)all-reduce\(')),
    ('all-gather', re.compile(r'(?<=\s)all-gather\(')),
    ('reduce-scatter', re.compile(r'(?<=\s)reduce-scatter\(')),
    ('all-to-all', re.compile(r'(?<=\s)all-to-all\(')),
)


def _validate_collective_args(
    total_bytes: float, n_devices: int, bw_bps: float, latency_s: float
) -> None:
  if n_devices < 1:
    raise ValueError(f'n_devices must be >= 1, got {n_devices}')
  if not math.isfinite(total_bytes) or total_bytes < 0:
    raise ValueError(f'total_bytes must be finite and >= 0, got {total_bytes}')
  if not math.isfinite(bw_bps) or bw_bps <= 0:
    raise ValueError(f'bw_bps must be finite and > 0, got {bw_bps}')
  if not math.isfinite(latency_s) or latency_s < 0:
    raise ValueError(f'latency_s must be finite and >= 0, got {latency_s}')


def _is_stacked_norm_or_bias(path: tuple[Any, ...]) -> bool:
  for entry in reversed(path):
    if isinstance(entry, jax.tree_util.DictKey) and isinstance(entry.key, str):
      key = entry.key.lower()
      return 'norm' in key or 'bias' in key or key == 'ln' or key.startswith(
          'ln_'
      )
  return False


# 13.1: Build a mesh and inspect sharded pytrees.
def make_device_mesh(
    mesh_shape: Sequence[int], axis_names: Sequence[str]
) -> jax.sharding.Mesh:
  """Returns an Auto-mode Mesh spanning all visible JAX devices."""
  shape = tuple(int(d) for d in mesh_shape)
  names = tuple(axis_names)
  if len(shape) != len(names):
    raise ValueError(
        f'mesh_shape ({len(shape)}) and axis_names ({len(names)}) must match'
    )
  if any(d <= 0 for d in shape):
    raise ValueError(f'mesh_shape entries must be positive, got {shape}')
  if len(set(names)) != len(names):
    raise ValueError(f'axis_names must be unique, got {names}')
  if math.prod(shape) != jax.device_count():
    raise ValueError(
        f'mesh_shape product {math.prod(shape)} != device count '
        f'{jax.device_count()}'
    )
  axis_types = (jax.sharding.AxisType.Auto,) * len(shape)
  return jax.make_mesh(shape, names, axis_types=axis_types)


def shard_tree(
    tree: _Tree, mesh: jax.sharding.Mesh, spec_tree: Any
) -> _Tree:
  """Places every array leaf of tree onto NamedSharding(mesh, spec)."""
  return jax.tree_util.tree_map(
      lambda leaf, spec: jax.device_put(
          leaf, jax.sharding.NamedSharding(mesh, spec)
      ),
      tree,
      spec_tree,
  )


def local_tree_bytes(tree: Any) -> int:
  """Returns bytes held on one device across all JAX array leaves."""
  total = 0
  for leaf in jax.tree_util.tree_leaves(tree):
    if isinstance(leaf, jax.Array):
      shard = leaf.addressable_shards[0].data
      total += int(shard.size) * shard.dtype.itemsize
  return total


def sharded_init(
    init_fn: Callable[[jax.Array], _Tree], key: jax.Array, shardings: Any
) -> _Tree:
  """Runs init_fn(key) under jax.jit with out_shardings=shardings."""
  return jax.jit(init_fn, out_shardings=shardings)(key)


# 13.2: Collective communication cost model and overlap roofline.
def all_gather_time(
    total_bytes: float,
    n_devices: int,
    bw_bps: float,
    latency_s: float = 0.0,
) -> float:
  """Returns ring AllGather time in seconds for total logical tensor bytes."""
  _validate_collective_args(total_bytes, n_devices, bw_bps, latency_s)
  if n_devices == 1 or total_bytes == 0:
    return 0.0
  t_lat = latency_s * (n_devices / 2.0)
  t_bw = ((n_devices - 1) / n_devices) * total_bytes / bw_bps
  return float(max(t_lat, t_bw))


def reduce_scatter_time(
    total_bytes: float,
    n_devices: int,
    bw_bps: float,
    latency_s: float = 0.0,
) -> float:
  """Returns ring ReduceScatter time in seconds (symmetric to AllGather)."""
  return all_gather_time(total_bytes, n_devices, bw_bps, latency_s)


def all_reduce_time(
    total_bytes: float,
    n_devices: int,
    bw_bps: float,
    latency_s: float = 0.0,
) -> float:
  """Returns ring AllReduce time in seconds (2 * all_gather_time)."""
  return 2.0 * all_gather_time(total_bytes, n_devices, bw_bps, latency_s)


def all_to_all_time(
    total_bytes: float,
    n_devices: int,
    bw_bps: float,
    topology: Literal['ring', 'switch'] = 'ring',
    latency_s: float = 0.0,
) -> float:
  """Returns AllToAll time in seconds for a ring or switch fabric."""
  _validate_collective_args(total_bytes, n_devices, bw_bps, latency_s)
  if topology not in ('ring', 'switch'):
    raise ValueError(f'Unknown topology: {topology!r}')
  if n_devices == 1 or total_bytes == 0:
    return 0.0
  if topology == 'ring':
    return float(max(latency_s * (n_devices / 2.0), total_bytes / (4.0 * bw_bps)))
  return float(
      max(latency_s, ((n_devices - 1) / (n_devices**2)) * total_bytes / bw_bps)
  )


def critical_link_tokens(
    peak_flops: float,
    bw_bps: float,
    mode: Literal['dp', 'fsdp'] = 'fsdp',
    grad_bytes: int = 2,
    weight_bytes: int = 2,
) -> float:
  """Returns large-N whole-step balance tokens/chip equating 6*b*P/C to T_comm."""
  if not math.isfinite(peak_flops) or peak_flops <= 0:
    raise ValueError(f'peak_flops must be finite and > 0, got {peak_flops}')
  if not math.isfinite(bw_bps) or bw_bps <= 0:
    raise ValueError(f'bw_bps must be finite and > 0, got {bw_bps}')
  if grad_bytes <= 0 or weight_bytes <= 0:
    raise ValueError('grad_bytes and weight_bytes must be positive')
  ridge = peak_flops / bw_bps
  if mode == 'dp':
    return float((2 * grad_bytes / 6.0) * ridge)
  if mode == 'fsdp':
    return float(((2 * weight_bytes + grad_bytes) / 6.0) * ridge)
  raise ValueError(f'Unknown mode: {mode!r}')


def torus_all_reduce_time(
    total_bytes: float,
    axis_lengths: Sequence[int],
    bw_per_axis_bps: float,
    latency_s: float = 0.0,
) -> float:
  """Returns multi-axis torus AllReduce time in seconds."""
  if not math.isfinite(total_bytes) or total_bytes < 0:
    raise ValueError(f'total_bytes must be finite and >= 0, got {total_bytes}')
  if not math.isfinite(bw_per_axis_bps) or bw_per_axis_bps <= 0:
    raise ValueError(
        f'bw_per_axis_bps must be finite and > 0, got {bw_per_axis_bps}'
    )
  if not math.isfinite(latency_s) or latency_s < 0:
    raise ValueError(f'latency_s must be finite and >= 0, got {latency_s}')
  if any(length < 1 for length in axis_lengths):
    raise ValueError(f'axis_lengths must be >= 1, got {axis_lengths}')
  active = [int(length) for length in axis_lengths if length > 1]
  if not active or total_bytes == 0:
    return 0.0
  n_total = math.prod(active)
  t_lat = latency_s * (sum(active) / 2.0)
  t_bw = ((n_total - 1) / n_total) * total_bytes / (len(active) * bw_per_axis_bps)
  return float(2.0 * max(t_lat, t_bw))


# 13.3: Data-parallel train step and HLO inspection.
def make_dp_step(
    train_step: Callable[[Any, Any], tuple[Any, Any]],
    mesh: jax.sharding.Mesh,
    axis_name: str = 'data',
) -> Any:
  """Returns jax.jit(train_step) for replicated state and batch-sharded input."""
  if axis_name not in mesh.shape:
    raise ValueError(f'Axis {axis_name!r} not in mesh {mesh.shape}')
  replicated = jax.sharding.NamedSharding(mesh, _P())
  batch_sharding = jax.sharding.NamedSharding(mesh, _P(axis_name, None))
  return jax.jit(
      train_step,
      in_shardings=(replicated, batch_sharding),
      out_shardings=(replicated, replicated),
  )


def count_hlo_collectives(
    compiled_fn: Any, *sample_args: Any
) -> dict[str, int]:
  """Counts collective op invocations in compiled HLO text."""
  hlo = compiled_fn.lower(*sample_args).compile().as_text() or ''
  return {
      name: len(pattern.findall(hlo)) for name, pattern in _COLLECTIVE_PATTERNS
  }


# 13.4: FSDP-sharded state and memory audit.
def zero_memory_bytes(num_params: int, n_devices: int, stage: int) -> float:
  """Returns per-device model-state bytes for ZeRO stages 0-3."""
  if num_params < 0:
    raise ValueError(f'num_params must be >= 0, got {num_params}')
  if n_devices < 1:
    raise ValueError(f'n_devices must be >= 1, got {n_devices}')
  if stage == 0:
    return float(16 * num_params)
  if stage == 1:
    return float(4 * num_params + 12 * num_params / n_devices)
  if stage == 2:
    return float(2 * num_params + 14 * num_params / n_devices)
  if stage == 3:
    return float(16 * num_params / n_devices)
  raise ValueError(f'ZeRO stage must be in 0..3, got {stage}')


def build_fsdp_shardings(
    abstract_tree: Any,
    mesh: jax.sharding.Mesh,
    axis_name: str = 'fsdp',
    min_ndim: int = 2,
) -> Any:
  """Returns a pytree of NamedShardings implementing FSDP placement."""
  if axis_name not in mesh.shape:
    raise ValueError(f'Axis {axis_name!r} not in mesh {mesh.shape}')
  if min_ndim < 1:
    raise ValueError(f'min_ndim must be >= 1, got {min_ndim}')
  axis_size = mesh.shape[axis_name]

  def _place(path: tuple[Any, ...], leaf: Any) -> jax.sharding.NamedSharding:
    ndim = len(leaf.shape)
    if ndim < min_ndim or (ndim == 2 and _is_stacked_norm_or_bias(path)):
      return jax.sharding.NamedSharding(mesh, _P())
    first = 1 if ndim == 3 else 0
    candidates = [i for i in range(first, ndim) if leaf.shape[i] % axis_size == 0]
    if not candidates:
      return jax.sharding.NamedSharding(mesh, _P())
    chosen = max(candidates, key=lambda i: leaf.shape[i])
    spec: list[str | None] = [None] * ndim
    spec[chosen] = axis_name
    return jax.sharding.NamedSharding(mesh, _P(*spec))

  return jax.tree_util.tree_map_with_path(_place, abstract_tree)


def make_fsdp_step(
    train_step: Callable[[Any, Any], tuple[Any, Any]],
    state_shardings: Any,
    mesh: jax.sharding.Mesh,
    axis_name: str = 'fsdp',
) -> Any:
  """Returns jax.jit(train_step) with FSDP state shardings and buffer donation."""
  if axis_name not in mesh.shape:
    raise ValueError(f'Axis {axis_name!r} not in mesh {mesh.shape}')
  batch_sharding = jax.sharding.NamedSharding(mesh, _P(axis_name, None))
  replicated = jax.sharding.NamedSharding(mesh, _P())
  return jax.jit(
      train_step,
      in_shardings=(state_shardings, batch_sharding),
      out_shardings=(state_shardings, replicated),
      donate_argnums=(0,),
  )


def build_hsdp_shardings(
    abstract_tree: Any,
    mesh: jax.sharding.Mesh,
    dp_axis: str = 'dp',
    fsdp_axis: str = 'fsdp',
    min_ndim: int = 2,
) -> tuple[Any, jax.sharding.NamedSharding]:
  """Returns (state_shardings, batch_sharding) for 2D HSDP."""
  if dp_axis not in mesh.shape:
    raise ValueError(f'Axis {dp_axis!r} not in mesh {mesh.shape}')
  if fsdp_axis not in mesh.shape:
    raise ValueError(f'Axis {fsdp_axis!r} not in mesh {mesh.shape}')
  state_shardings = build_fsdp_shardings(
      abstract_tree, mesh, axis_name=fsdp_axis, min_ndim=min_ndim
  )
  batch_sharding = jax.sharding.NamedSharding(
      mesh, _P((dp_axis, fsdp_axis), None)
  )
  return state_shardings, batch_sharding
