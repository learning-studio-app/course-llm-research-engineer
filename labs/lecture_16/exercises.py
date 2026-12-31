"""Lecture 16: starter exercises for production stacks, Orbax and profiling."""

from collections.abc import Callable, Mapping, Sequence
import os
import pathlib
from typing import Any, Literal

import jax
import numpy as np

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


# 16.1: Logical-to-mesh axis rules and hybrid config mapping.
def logical_to_partition_spec(
    logical_axes: Sequence[str | None],
    rules: AxisRules,
    mesh_shape: Mapping[str, int],
) -> jax.sharding.PartitionSpec:
  """Resolves logical tensor axis names to a PartitionSpec left-to-right.

  For each dim, take candidate physical axes from rules (empty for None or
  unmapped names), keeping only axes with mesh_shape.get(a, 1) > 1 that have
  not already been claimed by an earlier dimension. Emit None if empty, the
  single axis name if length 1, or tuple(active) if length >= 2.
  """
  raise NotImplementedError('logical_to_partition_spec')


def plan_to_hybrid_flags(
    plan: tuple[int, int, int, int, int], slice_size: int
) -> dict[str, int]:
  """Maps (dp, fsdp, tp, pp, cp) into ici_* and dcn_* flags for slice_size.

  Assigns axes innermost-first in order (tp, cp, fsdp, pp, dp) into ici_* until
  the product of ici_* equals slice_size, splitting an axis across ici_* and
  dcn_* via gcd if needed. Returns a dict containing 'ici_<name>' and
  'dcn_<name>' for all five names. Raises ValueError if any factor < 1,
  slice_size < 1, or the product cannot split evenly onto slice_size.
  """
  raise NotImplementedError('plan_to_hybrid_flags')


def validate_axis_mapping(
    tensor_shape: Sequence[int],
    spec: jax.sharding.PartitionSpec,
    mesh_shape: Mapping[str, int],
) -> None:
  """Validates rank, known axes, uniqueness and exact divisibility.

  Raises ValueError if len(spec) > len(tensor_shape), any mesh axis name is
  missing from mesh_shape (or has size < 1), any mesh axis is repeated across
  or within dimensions, or a sharded dimension is not divisible by the product
  of its assigned mesh axis sizes.
  """
  raise NotImplementedError('validate_axis_mapping')


# 16.2: Abstract-shape compilation and sharding audit.
def derive_param_shardings(
    init_fn: Callable[[jax.Array], Any],
    logical_spec_tree: Any,
    rules: AxisRules,
    mesh: jax.sharding.Mesh,
    key: jax.Array,
) -> Any:
  """Derives validated NamedShardings from jax.eval_shape(init_fn, key).

  Never allocates real parameter arrays. Map logical_spec_tree through
  logical_to_partition_spec, validate each leaf with validate_axis_mapping, and
  return a matching pytree of NamedSharding(mesh, spec).
  """
  raise NotImplementedError('derive_param_shardings')


def make_configured_step(
    step_fn: Callable[[Any, Any], tuple[Any, Any]],
    state_shardings: Any,
    batch_sharding: Any,
    mesh: jax.sharding.Mesh,
) -> Any:
  """Returns jax.jit(step_fn) with configured shardings and buffer donation.

  Replicates returned metrics with NamedSharding(mesh, PartitionSpec()) and
  sets donate_argnums=(0,).
  """
  raise NotImplementedError('make_configured_step')


def audit_compiled_step(
    jitted_step: Any, abstract_state: Any, abstract_batch: Any
) -> dict[str, Any]:
  """Compiles from abstract ShapeDtypeStructs and reports HLO and memory info.

  Calls jitted_step.lower(abstract_state, abstract_batch).compile() and returns
  {'collectives': ..., 'memory': ..., 'output_shardings': ...}, where
  'collectives' counts 'all-reduce', 'all-gather', 'reduce-scatter' and
  'all-to-all' in compiled.as_text(), and 'memory' is a plain dict of integer
  byte fields from compiled.memory_analysis() (or None if unavailable).
  """
  raise NotImplementedError('audit_compiled_step')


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
  """Runs batches across ('data', 'fsdp', 'tensor') meshes vs unsharded ref.

  For each 3-tuple (data, fsdp, tensor) in mesh_shapes, returns the maximum
  absolute difference between the final sharded state leaves and the final
  unsharded reference state leaves.
  """
  raise NotImplementedError('verify_equiv_to_nanolm')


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
    raise NotImplementedError('DeterministicDataCursor.__init__')

  def next_batch(self) -> jax.Array:
    """Returns the next batch via fold_in(jax.random.key(seed), epoch).

    Wraps to the next epoch when fewer than batch_size items remain in the
    current epoch.
    """
    raise NotImplementedError('DeterministicDataCursor.next_batch')

  def get_state(self) -> dict[str, int]:
    """Returns a JSON-serializable copy of {'epoch', 'offset', 'seed'}."""
    raise NotImplementedError('DeterministicDataCursor.get_state')

  def set_state(self, state: Mapping[str, int]) -> None:
    """Restores epoch, offset (and optional seed); reject out-of-range values."""
    raise NotImplementedError('DeterministicDataCursor.set_state')


def atomic_save_checkpoint(
    root_dir: str | os.PathLike[str],
    step: int,
    state: Any,
    cursor_state: Mapping[str, Any],
    simulate_failure: bool = False,
) -> pathlib.Path:
  """Writes state leaves and metadata.json into step_<step>.tmp, then replaces.

  If simulate_failure=True, write a partial payload into step_<step>.tmp and
  raise RuntimeError without creating or updating step_<step>. Otherwise flush
  files and atomically rename with os.replace to step_<step>. Reject step < 0
  with ValueError.
  """
  raise NotImplementedError('atomic_save_checkpoint')


def restore_and_reshard(
    root_dir: str | os.PathLike[str],
    target_shardings: Any,
    step: int | None = None,
) -> tuple[int, Any, dict[str, Any]]:
  """Restores the latest (or requested) committed step onto target_shardings.

  Ignores any '*.tmp' directories. Places every restored leaf with
  jax.device_put onto the matching leaf of target_shardings and returns
  (step, state, cursor_state). Raises FileNotFoundError if no committed
  checkpoint exists (or the requested step is missing).
  """
  raise NotImplementedError('restore_and_reshard')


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
  """Runs total_steps, crashes mid-save at crash_at, and resumes on (2, 4) mesh.

  Saves every save_every completed steps (e.g. step 2 committed, step 4 crashes
  with simulate_failure=True), restores the latest committed checkpoint onto a
  (2, 4) ('fsdp', 'tp') mesh (or target_shardings when supplied), restores the
  cursor, replaces rolled-back loss entries, and returns (final_state, losses).
  """
  raise NotImplementedError('run_with_simulated_crash')


def orbax_async_save_restore(
    root_dir: str | os.PathLike[str],
    step: int,
    state: Any,
    cursor_state: Mapping[str, Any],
    abstract_target: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
  """Saves and restores (state, cursor_state) via orbax.checkpoint async manager.

  Uses ocp.CheckpointManager with Composite(state=StandardSave(state),
  data=JsonSave(cursor_state)), checks that save() returns True, calls
  wait_until_finished(), verifies latest_step() == step, and restores with
  StandardRestore(abstract_target) (defaulting to ocp.utils.to_shape_dtype_struct
  over state) and JsonRestore(). Returns (restored_state, restored_cursor).
  """
  raise NotImplementedError('orbax_async_save_restore')


# 16.4: Compiled cost/memory audit and MFU + goodput report.
def peak_memory_bytes(
    arg_bytes: int,
    out_bytes: int,
    alias_bytes: int,
    temp_bytes: int,
    code_bytes: int,
) -> tuple[int, bool]:
  """Returns (peak_bytes, donation_effective).

  peak_bytes = arg_bytes + out_bytes - alias_bytes + temp_bytes + code_bytes.
  donation_effective is alias_bytes >= 0.8 * arg_bytes when arg_bytes > 0 (else
  False). Reject negative sizes with ValueError.
  """
  raise NotImplementedError('peak_memory_bytes')


def compute_mfu_hfu(
    n_params: float,
    global_batch_tokens: int,
    step_time_s: float,
    n_chips: int,
    chip_peak_flops: float,
    remat_factor: float = 1.0,
    attn_flops: float = 0.0,
) -> tuple[float, float]:
  """Returns (mfu, hfu) accounting for remat_factor and optional attention FLOPs.

  model_flops = 6 * n_params * global_batch_tokens + attn_flops.
  hw_flops = (6 + 2 * (remat_factor - 1)) * n_params * global_batch_tokens
             + attn_flops.
  Reject nonpositive step_time_s/n_chips/chip_peak_flops, negative counts, or
  remat_factor < 1.0 with ValueError.
  """
  raise NotImplementedError('compute_mfu_hfu')


def effective_goodput(
    uptime: float,
    mtbf_s: float,
    ckpt_interval_s: float,
    ckpt_stall_s: float,
    restart_overhead_s: float,
) -> float:
  """Returns uptime * max(0, 1 - (0.5*T + restart)/mtbf - stall/T).

  Reject uptime outside [0, 1], nonpositive mtbf_s/ckpt_interval_s, or negative
  ckpt_stall_s/restart_overhead_s with ValueError.
  """
  raise NotImplementedError('effective_goodput')


def diagnose_step_breakdown(
    compute_s: float,
    exposed_comm_s: float,
    input_stall_s: float,
    hbm_bound_s: float,
    mfu: float,
    hfu: float,
) -> tuple[Bottleneck, str]:
  """Classifies the dominant step-time bottleneck and returns a recommendation.

  Triggers 'REMAT_OVERHEAD' when compute_s is the largest component and
  mfu > 0 and hfu > 1.25 * mfu. Otherwise returns the label of the largest of
  input_stall_s, exposed_comm_s, hbm_bound_s, and compute_s. Reject negative
  inputs with ValueError.
  """
  raise NotImplementedError('diagnose_step_breakdown')


def young_daly_checkpoint_interval_s(
    mtbf_s: float, ckpt_stall_s: float
) -> float:
  """Returns sqrt(2 * mtbf_s * ckpt_stall_s) in seconds.

  Reject mtbf_s <= 0 or ckpt_stall_s < 0 with ValueError.
  """
  raise NotImplementedError('young_daly_checkpoint_interval_s')
