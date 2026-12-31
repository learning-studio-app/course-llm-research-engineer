"""Lecture 16: reference solutions for production stacks, Orbax and profiling."""

from collections.abc import Callable, Mapping, Sequence
import json
import math
import os
import pathlib
import re
import shutil
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

P = jax.sharding.PartitionSpec
NamedSharding = jax.sharding.NamedSharding

AxisRules = (
    Mapping[str, Sequence[str] | None]
    | Sequence[tuple[str, Sequence[str] | None]]
)
Bottleneck = Literal[
    'INPUT_BOUND',
    'COMM_BOUND',
    'MEMORY_BOUND',
    'REMAT_OVERHEAD',
    'COMPUTE_BOUND',
]

DEFAULT_LOGICAL_AXIS_RULES: tuple[tuple[str, tuple[str, ...] | None], ...] = (
    ('activation_batch', ('data', 'fsdp')),
    ('activation_length', ('context', 'sequence')),
    ('activation_embed', None),
    ('activation_mlp', ('tensor',)),
    ('activation_heads', ('tensor',)),
    ('activation_kv_heads', ('tensor',)),
    ('embed', ('fsdp',)),
    ('mlp', ('tensor',)),
    ('heads', ('tensor',)),
    ('layers', ('stage',)),
    ('exp', ('expert',)),
)

_COLLECTIVE_PATTERNS = (
    ('all-reduce', re.compile(r'(?<=\s)all-reduce\(')),
    ('all-gather', re.compile(r'(?<=\s)all-gather\(')),
    ('reduce-scatter', re.compile(r'(?<=\s)reduce-scatter\(')),
    ('all-to-all', re.compile(r'(?<=\s)all-to-all\(')),
)
_STEP_DIR_RE = re.compile(r'^step_(\d+)$')
_MEMORY_FIELDS = (
    'generated_code_size_in_bytes',
    'argument_size_in_bytes',
    'output_size_in_bytes',
    'alias_size_in_bytes',
    'temp_size_in_bytes',
)


def _auto_mesh(
    shape: Sequence[int], names: Sequence[str]
) -> jax.sharding.Mesh:
  return jax.make_mesh(
      tuple(shape),
      tuple(names),
      axis_types=(jax.sharding.AxisType.Auto,) * len(shape),
  )


def _write_bytes_synced(path: pathlib.Path, data: bytes) -> None:
  with open(path, 'wb') as handle:
    handle.write(data)
    handle.flush()
    os.fsync(handle.fileno())


def _default_mesh_shardings(state: Any, mesh: jax.sharding.Mesh) -> Any:
  fsdp_sz = mesh.shape['fsdp']
  tp_sz = mesh.shape['tp']

  def _place(leaf: Any) -> jax.sharding.NamedSharding:
    shape = leaf.shape
    if len(shape) >= 2 and shape[0] % fsdp_sz == 0 and shape[1] % tp_sz == 0:
      return NamedSharding(mesh, P('fsdp', 'tp'))
    if len(shape) >= 1 and shape[0] % fsdp_sz == 0:
      return NamedSharding(mesh, P('fsdp'))
    if len(shape) >= 2 and shape[1] % tp_sz == 0:
      return NamedSharding(mesh, P(None, 'tp'))
    return NamedSharding(mesh, P())

  return jax.tree_util.tree_map(_place, state)


def _replicated_mesh_sharding(state: Any) -> jax.sharding.NamedSharding | None:
  for leaf in jax.tree_util.tree_leaves(state):
    if isinstance(leaf, jax.Array) and isinstance(leaf.sharding, NamedSharding):
      return NamedSharding(leaf.sharding.mesh, P())
  return None


def _extract_loss(metrics: Any) -> float:
  if isinstance(metrics, Mapping):
    return float(metrics['loss'])
  return float(metrics)


# 16.1: Logical-to-mesh axis rules and hybrid config mapping.
def logical_to_partition_spec(
    logical_axes: Sequence[str | None],
    rules: AxisRules,
    mesh_shape: Mapping[str, int],
) -> jax.sharding.PartitionSpec:
  """Resolves logical tensor axis names to a PartitionSpec left-to-right."""
  rule_map = dict(rules)
  used: set[str] = set()
  out: list[str | tuple[str, ...] | None] = []
  for name in logical_axes:
    candidates = () if name is None else (rule_map.get(name) or ())
    active = tuple(
        axis
        for axis in candidates
        if mesh_shape.get(axis, 1) > 1 and axis not in used
    )
    used.update(active)
    if not active:
      out.append(None)
    elif len(active) == 1:
      out.append(active[0])
    else:
      out.append(active)
  return P(*out)


def plan_to_hybrid_flags(
    plan: tuple[int, int, int, int, int], slice_size: int
) -> dict[str, int]:
  """Maps (dp, fsdp, tp, pp, cp) into ici_* and dcn_* flags for slice_size."""
  dp, fsdp, tp, pp, cp = plan
  if any(val < 1 for val in plan) or slice_size < 1:
    raise ValueError(f'All plan degrees and slice_size must be >= 1: {plan}')
  if math.prod(plan) % slice_size != 0:
    raise ValueError(
        f'Total devices {math.prod(plan)} not divisible by '
        f'slice_size {slice_size}'
    )
  remaining = slice_size
  flags: dict[str, int] = {}
  for name, size in (
      ('tp', tp),
      ('cp', cp),
      ('fsdp', fsdp),
      ('pp', pp),
      ('dp', dp),
  ):
    ici = math.gcd(size, remaining)
    flags[f'ici_{name}'] = ici
    flags[f'dcn_{name}'] = size // ici
    remaining //= ici
  if remaining != 1:
    raise ValueError(
        f'Could not pack plan {plan} evenly onto slice_size={slice_size}'
    )
  return flags


def validate_axis_mapping(
    tensor_shape: Sequence[int],
    spec: jax.sharding.PartitionSpec,
    mesh_shape: Mapping[str, int],
) -> None:
  """Validates rank, known axes, uniqueness and exact divisibility."""
  if len(spec) > len(tensor_shape):
    raise ValueError(
        f'Spec rank {len(spec)} exceeds tensor rank {len(tensor_shape)}'
    )
  seen: set[str] = set()
  for dim_idx, (dim_size, entry) in enumerate(zip(tensor_shape, spec)):
    if entry is None:
      continue
    axes = entry if isinstance(entry, tuple) else (entry,)
    divisor = 1
    for axis in axes:
      if axis not in mesh_shape or mesh_shape[axis] < 1:
        raise ValueError(f'Unknown or invalid mesh axis: {axis!r}')
      if axis in seen:
        raise ValueError(f'Duplicate mesh axis {axis!r} in spec {spec}')
      seen.add(axis)
      divisor *= mesh_shape[axis]
    if dim_size % divisor != 0:
      raise ValueError(
          f'Dimension {dim_idx} (size {dim_size}) not divisible by '
          f'{divisor} for axes {axes}'
      )


# 16.2: Abstract-shape compilation and sharding audit.
def derive_param_shardings(
    init_fn: Callable[[jax.Array], Any],
    logical_spec_tree: Any,
    rules: AxisRules,
    mesh: jax.sharding.Mesh,
    key: jax.Array,
) -> Any:
  """Derives validated NamedShardings from jax.eval_shape(init_fn, key)."""
  abstract = jax.eval_shape(init_fn, key)
  mesh_shape = dict(mesh.shape)

  def _to_sharding(
      leaf: jax.ShapeDtypeStruct, logical_axes: Sequence[str | None]
  ) -> jax.sharding.NamedSharding:
    spec = logical_to_partition_spec(logical_axes, rules, mesh_shape)
    validate_axis_mapping(leaf.shape, spec, mesh_shape)
    return NamedSharding(mesh, spec)

  return jax.tree_util.tree_map(_to_sharding, abstract, logical_spec_tree)


def make_configured_step(
    step_fn: Callable[[Any, Any], tuple[Any, Any]],
    state_shardings: Any,
    batch_sharding: Any,
    mesh: jax.sharding.Mesh,
) -> Any:
  """Returns jax.jit(step_fn) with configured shardings and buffer donation."""
  replicated = NamedSharding(mesh, P())
  return jax.jit(
      step_fn,
      in_shardings=(state_shardings, batch_sharding),
      out_shardings=(state_shardings, replicated),
      donate_argnums=(0,),
  )


def audit_compiled_step(
    jitted_step: Any, abstract_state: Any, abstract_batch: Any
) -> dict[str, Any]:
  """Compiles from abstract ShapeDtypeStructs and reports HLO and memory info."""
  compiled = jitted_step.lower(abstract_state, abstract_batch).compile()
  hlo = compiled.as_text() or ''
  collectives = {
      name: len(pattern.findall(hlo)) for name, pattern in _COLLECTIVE_PATTERNS
  }
  raw_mem = compiled.memory_analysis()
  memory = None
  if raw_mem is not None:
    memory = {
        field: int(getattr(raw_mem, field))
        for field in _MEMORY_FIELDS
        if hasattr(raw_mem, field)
    }
  return {
      'collectives': collectives,
      'memory': memory,
      'output_shardings': compiled.output_shardings,
  }


def verify_equiv_to_nanolm(
    init_fn: Callable[[jax.Array], Any],
    step_fn: Callable[[Any, Any], tuple[Any, Any]],
    logical_state_tree: Any,
    rules: AxisRules,
    batch_logical_axes: Sequence[str | None],
    mesh_shapes: Sequence[tuple[int, int, int]],
    batches: Sequence[Any],
    key: jax.Array,
) -> dict[tuple[int, int, int], float]:
  """Runs batches across ('data', 'fsdp', 'tensor') meshes vs unsharded ref."""
  ref_state = init_fn(key)
  for batch in batches:
    ref_state, _ = step_fn(ref_state, batch)
  ref_leaves = [np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(ref_state)]

  errors: dict[tuple[int, int, int], float] = {}
  for shape in mesh_shapes:
    mesh = _auto_mesh(shape, ('data', 'fsdp', 'tensor'))
    state_shardings = derive_param_shardings(
        init_fn, logical_state_tree, rules, mesh, key
    )
    batch_spec = logical_to_partition_spec(
        batch_logical_axes, rules, dict(mesh.shape)
    )
    batch_sharding = NamedSharding(mesh, batch_spec)
    compiled_step = make_configured_step(
        step_fn, state_shardings, batch_sharding, mesh
    )
    state = jax.jit(init_fn, out_shardings=state_shardings)(key)
    for batch in batches:
      sharded_batch = jax.tree_util.tree_map(
          lambda a, s=batch_sharding: jax.device_put(a, s), batch
      )
      state, _ = compiled_step(state, sharded_batch)
    got_leaves = [np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(state)]
    max_err = max(
        (float(np.max(np.abs(g - r))) for g, r in zip(got_leaves, ref_leaves)),
        default=0.0,
    )
    errors[shape] = max_err
  return errors


# 16.3: Checkpoint recovery and simulated crash.
class DeterministicDataCursor:
  """Stateless random-access batch cursor keyed by (seed, epoch, offset)."""

  def __init__(
      self,
      dataset_ids: jax.Array | np.ndarray,
      batch_size: int,
      seed: int,
  ) -> None:
    """Initializes cursor; reject batch_size < 1 or len(dataset) < batch_size."""
    data = np.asarray(dataset_ids)
    if batch_size < 1:
      raise ValueError(f'batch_size must be >= 1, got {batch_size}')
    if data.ndim < 1 or data.shape[0] < batch_size:
      raise ValueError(
          f'Dataset length {data.shape[0] if data.ndim else 0} < '
          f'batch_size {batch_size}'
      )
    self._dataset = data
    self._batch_size = int(batch_size)
    self._seed = int(seed)
    self._epoch = 0
    self._offset = 0

  def _epoch_order(self, epoch: int) -> np.ndarray:
    key = jax.random.fold_in(jax.random.key(self._seed), epoch)
    return np.asarray(jax.random.permutation(key, self._dataset.shape[0]))

  def next_batch(self) -> jax.Array:
    """Returns the next batch via fold_in(jax.random.key(seed), epoch)."""
    if self._offset + self._batch_size > self._dataset.shape[0]:
      self._epoch += 1
      self._offset = 0
    order = self._epoch_order(self._epoch)
    idx = order[self._offset : self._offset + self._batch_size]
    self._offset += self._batch_size
    return jnp.asarray(self._dataset[idx])

  def get_state(self) -> dict[str, int]:
    """Returns a JSON-serializable copy of {'epoch', 'offset', 'seed'}."""
    return {
        'epoch': self._epoch,
        'offset': self._offset,
        'seed': self._seed,
    }

  def set_state(self, state: Mapping[str, int]) -> None:
    """Restores epoch, offset (and optional seed); reject out-of-range values."""
    epoch = int(state['epoch'])
    offset = int(state['offset'])
    if epoch < 0:
      raise ValueError(f'epoch must be >= 0, got {epoch}')
    if not 0 <= offset <= self._dataset.shape[0]:
      raise ValueError(
          f'offset {offset} out of range 0..{self._dataset.shape[0]}'
      )
    self._epoch = epoch
    self._offset = offset
    if 'seed' in state:
      self._seed = int(state['seed'])


def atomic_save_checkpoint(
    root_dir: str | os.PathLike[str],
    step: int,
    state: Any,
    cursor_state: Mapping[str, Any],
    simulate_failure: bool = False,
) -> pathlib.Path:
  """Writes state leaves and metadata.json into step_<step>.tmp, then replaces."""
  if step < 0:
    raise ValueError(f'step must be >= 0, got {step}')
  root = pathlib.Path(root_dir)
  root.mkdir(parents=True, exist_ok=True)
  tmp_dir = root / f'step_{step}.tmp'
  final_dir = root / f'step_{step}'
  if tmp_dir.exists():
    shutil.rmtree(tmp_dir)
  tmp_dir.mkdir()

  leaves = jax.tree_util.tree_leaves(state)
  leaf_meta = []
  for idx, leaf in enumerate(leaves):
    arr = np.ascontiguousarray(np.asarray(leaf))
    _write_bytes_synced(tmp_dir / f'leaf_{idx}.bin', arr.tobytes())
    leaf_meta.append({'shape': list(arr.shape), 'dtype': str(leaf.dtype)})
    if simulate_failure:
      raise RuntimeError(f'Simulated crash while saving step {step}.')

  if simulate_failure:
    raise RuntimeError(f'Simulated crash while saving step {step}.')

  metadata = {
      'step': int(step),
      'cursor_state': dict(cursor_state),
      'leaves': leaf_meta,
  }
  _write_bytes_synced(
      tmp_dir / 'metadata.json', json.dumps(metadata, sort_keys=True).encode()
  )
  if final_dir.exists():
    shutil.rmtree(final_dir)
  os.replace(tmp_dir, final_dir)
  return final_dir


def restore_and_reshard(
    root_dir: str | os.PathLike[str],
    target_shardings: Any,
    step: int | None = None,
) -> tuple[int, Any, dict[str, Any]]:
  """Restores the latest (or requested) committed step onto target_shardings."""
  root = pathlib.Path(root_dir)
  if not root.is_dir():
    raise FileNotFoundError(f'Checkpoint root does not exist: {root}')
  committed: dict[int, pathlib.Path] = {}
  for entry in root.iterdir():
    if entry.is_dir():
      match = _STEP_DIR_RE.match(entry.name)
      if match and (entry / 'metadata.json').is_file():
        committed[int(match.group(1))] = entry
  if not committed:
    raise FileNotFoundError(f'No committed checkpoints found in {root}')
  chosen_step = max(committed) if step is None else int(step)
  if chosen_step not in committed:
    raise FileNotFoundError(f'Checkpoint step {chosen_step} not found in {root}')

  step_dir = committed[chosen_step]
  metadata = json.loads((step_dir / 'metadata.json').read_text(encoding='utf-8'))
  shardings_flat, treedef = jax.tree_util.tree_flatten(target_shardings)
  if len(metadata['leaves']) != len(shardings_flat):
    raise ValueError(
        f"Checkpoint leaf count {len(metadata['leaves'])} != "
        f'target_shardings leaf count {len(shardings_flat)}'
    )
  restored = []
  for idx, (info, sharding) in enumerate(
      zip(metadata['leaves'], shardings_flat)
  ):
    raw = (step_dir / f'leaf_{idx}.bin').read_bytes()
    dtype = np.dtype(jnp.dtype(info['dtype']))
    arr = np.frombuffer(raw, dtype=dtype).reshape(info['shape']).copy()
    restored.append(jax.device_put(jnp.asarray(arr), sharding))
  state = jax.tree_util.tree_unflatten(treedef, restored)
  return int(metadata['step']), state, dict(metadata['cursor_state'])


def run_with_simulated_crash(
    step_fn: Callable[[Any, Any], tuple[Any, Any]],
    init_state: Any,
    cursor: DeterministicDataCursor,
    ckpt_dir: str | os.PathLike[str],
    total_steps: int = 6,
    crash_at: int = 4,
    save_every: int = 2,
    target_shardings: Any | None = None,
) -> tuple[Any, list[float]]:
  """Runs total_steps, crashes mid-save at crash_at, and resumes on (2, 4) mesh."""
  if total_steps < 1 or save_every < 1 or not 1 <= crash_at <= total_steps:
    raise ValueError(
        f'Invalid total_steps={total_steps}, crash_at={crash_at}, '
        f'save_every={save_every}'
    )
  state = init_state
  batch_sharding = _replicated_mesh_sharding(state)
  losses: list[float] = []
  crashed = False

  for step in range(total_steps):
    batch = cursor.next_batch()
    if batch_sharding is not None:
      batch = jax.device_put(batch, batch_sharding)
    state, metrics = step_fn(state, batch)
    losses.append(_extract_loss(metrics))
    completed = step + 1
    if completed == crash_at:
      try:
        atomic_save_checkpoint(
            ckpt_dir, completed, state, cursor.get_state(), simulate_failure=True
        )
      except RuntimeError:
        crashed = True
        break
    if completed % save_every == 0:
      atomic_save_checkpoint(ckpt_dir, completed, state, cursor.get_state())

  if crashed:
    if target_shardings is None:
      mesh_after = _auto_mesh((2, 4), ('fsdp', 'tp'))
      target_shardings = _default_mesh_shardings(init_state, mesh_after)
    restored_step, state, cursor_state = restore_and_reshard(
        ckpt_dir, target_shardings
    )
    cursor.set_state(cursor_state)
    losses = losses[:restored_step]
    resumed_batch_sharding = _replicated_mesh_sharding(state)
    for step in range(restored_step, total_steps):
      batch = cursor.next_batch()
      if resumed_batch_sharding is not None:
        batch = jax.device_put(batch, resumed_batch_sharding)
      state, metrics = step_fn(state, batch)
      losses.append(_extract_loss(metrics))
      completed = step + 1
      if completed % save_every == 0:
        atomic_save_checkpoint(ckpt_dir, completed, state, cursor.get_state())

  return state, losses


def orbax_async_save_restore(
    root_dir: str | os.PathLike[str],
    step: int,
    state: Any,
    cursor_state: Mapping[str, Any],
    abstract_target: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
  """Saves and restores (state, cursor_state) via orbax.checkpoint async manager."""
  if step < 0:
    raise ValueError(f'step must be >= 0, got {step}')
  target = (
      jax.tree_util.tree_map(ocp.utils.to_shape_dtype_struct, state)
      if abstract_target is None
      else abstract_target
  )
  options = ocp.CheckpointManagerOptions(
      max_to_keep=3, save_interval_steps=1, enable_async_checkpointing=True
  )
  with ocp.CheckpointManager(os.fspath(root_dir), options=options) as mgr:
    saved = mgr.save(
        step,
        args=ocp.args.Composite(
            state=ocp.args.StandardSave(state),
            data=ocp.args.JsonSave(dict(cursor_state)),
        ),
    )
    if not saved:
      raise RuntimeError(f'Checkpoint at step {step} was skipped.')
    mgr.wait_until_finished()
    if mgr.latest_step() != step:
      raise RuntimeError(
          f'Expected latest_step {step}, got {mgr.latest_step()}'
      )
    restored = mgr.restore(
        step,
        args=ocp.args.Composite(
            state=ocp.args.StandardRestore(target),
            data=ocp.args.JsonRestore(),
        ),
    )
  return restored['state'], dict(restored['data'])


# 16.4: Compiled cost/memory audit and MFU + goodput report.
def peak_memory_bytes(
    arg_bytes: int,
    out_bytes: int,
    alias_bytes: int,
    temp_bytes: int,
    code_bytes: int,
) -> tuple[int, bool]:
  """Returns (peak_bytes, donation_effective)."""
  if min(arg_bytes, out_bytes, alias_bytes, temp_bytes, code_bytes) < 0:
    raise ValueError('Memory sizes must be nonnegative')
  peak = int(arg_bytes + out_bytes - alias_bytes + temp_bytes + code_bytes)
  effective = (alias_bytes >= 0.8 * arg_bytes) if arg_bytes > 0 else False
  return peak, bool(effective)


def compute_mfu_hfu(
    n_params: float,
    global_batch_tokens: int,
    step_time_s: float,
    n_chips: int,
    chip_peak_flops: float,
    remat_factor: float = 1.0,
    attn_flops: float = 0.0,
) -> tuple[float, float]:
  """Returns (mfu, hfu) accounting for remat_factor and optional attention FLOPs."""
  if (
      n_params < 0
      or global_batch_tokens < 0
      or attn_flops < 0
      or step_time_s <= 0
      or n_chips <= 0
      or chip_peak_flops <= 0
      or remat_factor < 1.0
  ):
    raise ValueError('Invalid compute_mfu_hfu argument')
  denom = step_time_s * n_chips * chip_peak_flops
  model_flops = 6.0 * n_params * global_batch_tokens + attn_flops
  hw_flops = (
      (6.0 + 2.0 * (remat_factor - 1.0)) * n_params * global_batch_tokens
      + attn_flops
  )
  return float(model_flops / denom), float(hw_flops / denom)


def effective_goodput(
    uptime: float,
    mtbf_s: float,
    ckpt_interval_s: float,
    ckpt_stall_s: float,
    restart_overhead_s: float,
) -> float:
  """Returns uptime * max(0, 1 - (0.5*T + restart)/mtbf - stall/T)."""
  if (
      not 0.0 <= uptime <= 1.0
      or mtbf_s <= 0
      or ckpt_interval_s <= 0
      or ckpt_stall_s < 0
      or restart_overhead_s < 0
  ):
    raise ValueError('Invalid effective_goodput argument')
  loss_frac = (
      (0.5 * ckpt_interval_s + restart_overhead_s) / mtbf_s
      + ckpt_stall_s / ckpt_interval_s
  )
  return float(uptime * max(0.0, 1.0 - loss_frac))


def diagnose_step_breakdown(
    compute_s: float,
    exposed_comm_s: float,
    input_stall_s: float,
    hbm_bound_s: float,
    mfu: float,
    hfu: float,
) -> tuple[Bottleneck, str]:
  """Classifies the dominant step-time bottleneck and returns a recommendation."""
  if min(compute_s, exposed_comm_s, input_stall_s, hbm_bound_s, mfu, hfu) < 0:
    raise ValueError('Breakdown timings and utilizations must be nonnegative')
  categories: tuple[tuple[Bottleneck, float, str], ...] = (
      (
          'INPUT_BOUND',
          input_stall_s,
          'Prefetch and parallelize data loading; avoid per-step host syncs.',
      ),
      (
          'COMM_BOUND',
          exposed_comm_s,
          'Increase local batch, lower TP across slow links, or use HSDP.',
      ),
      (
          'MEMORY_BOUND',
          hbm_bound_s,
          'Enable fused attention kernels and reduce padding or cast overhead.',
      ),
      (
          'COMPUTE_BOUND',
          compute_s,
          'Compute dominates; profile top GEMMs for shape alignment.',
      ),
  )
  label, _, rec = max(categories, key=lambda item: item[1])
  if label == 'COMPUTE_BOUND' and mfu > 0 and hfu > 1.25 * mfu:
    return (
        'REMAT_OVERHEAD',
        'Switch from full to selective rematerialization if HBM permits.',
    )
  return label, rec


def young_daly_checkpoint_interval_s(
    mtbf_s: float, ckpt_stall_s: float
) -> float:
  """Returns sqrt(2 * mtbf_s * ckpt_stall_s) in seconds."""
  if mtbf_s <= 0 or ckpt_stall_s < 0:
    raise ValueError('mtbf_s must be > 0 and ckpt_stall_s must be >= 0')
  return float(math.sqrt(2.0 * mtbf_s * ckpt_stall_s))
