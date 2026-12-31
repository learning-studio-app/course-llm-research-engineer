"""Lecture 14: reference solutions for tensor parallelism and shard_map."""

from collections.abc import Callable, Mapping
import math
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

P = jax.sharding.PartitionSpec
NamedSharding = jax.sharding.NamedSharding
Collective = Literal['none', 'all-reduce', 'all-gather-x', 'all-gather-w']


def _pad_spec_2d(spec: jax.sharding.PartitionSpec) -> tuple[str | None, str | None]:
  if len(spec) > 2:
    raise ValueError(f'Expected at most 2D PartitionSpec, got {spec}')
  entries = list(spec) + [None] * (2 - len(spec))
  for entry in entries:
    if entry not in (None, 'x'):
      raise ValueError(f"Spec entries must be None or 'x', got {entry!r}")
  if entries[0] == 'x' and entries[1] == 'x':
    raise ValueError("Cannot shard both dimensions of a matrix on 'x'")
  return entries[0], entries[1]


def _require_positive(value: float, name: str) -> None:
  if not math.isfinite(value) or value <= 0:
    raise ValueError(f'{name} must be finite and > 0, got {value}')


def _require_axes(mesh: jax.sharding.Mesh, *axes: str) -> None:
  for axis in axes:
    if axis not in mesh.shape:
      raise ValueError(f'Axis {axis!r} not in mesh {mesh.shape}')


def _causal_gqa_core(
    q: jax.Array, k: jax.Array, v: jax.Array
) -> jax.Array:
  b, t, n_q, d_head = q.shape
  n_kv = k.shape[2]
  if n_q % n_kv != 0:
    raise ValueError(f'n_q ({n_q}) must be divisible by n_kv ({n_kv})')
  group = n_q // n_kv
  q_g = q.reshape(b, t, n_kv, group, d_head)
  scores = jnp.einsum('btkgh,bskh->bkgts', q_g, k) / math.sqrt(d_head)
  mask = jnp.tril(jnp.ones((t, t), dtype=jnp.bool_))
  scores = jnp.where(mask[None, None, None, :, :], scores, -jnp.inf)
  weights = jax.nn.softmax(scores, axis=-1)
  return jnp.einsum('bkgts,bskh->btkgh', weights, v).reshape(b, t, n_q, d_head)


# 14.1: Sharded-matmul algebra verifier.
def classify_sharded_matmul(
    x_spec: jax.sharding.PartitionSpec,
    w_spec: jax.sharding.PartitionSpec,
    x_bytes: int = 0,
    w_bytes: int = 0,
) -> tuple[Collective, jax.sharding.PartitionSpec]:
  """Classifies required collective and output spec for X[B, D] @ W[D, F]."""
  if x_bytes < 0 or w_bytes < 0:
    raise ValueError('x_bytes and w_bytes must be nonnegative')
  xb, xd = _pad_spec_2d(x_spec)
  wd, wf = _pad_spec_2d(w_spec)

  if xd == 'x' and wd == 'x':
    return 'all-reduce', P(None, None)
  if xd == 'x' and wd is None:
    return 'all-gather-x', P(None, wf)
  if xd is None and wd == 'x':
    return 'all-gather-w', P(xb, None)
  if xb == 'x' and wf == 'x':
    if w_bytes <= x_bytes:
      return 'all-gather-w', P('x', None)
    return 'all-gather-x', P(None, 'x')
  return 'none', P(xb, wf)


def verify_matmul_case(
    x: jax.Array,
    w: jax.Array,
    x_spec: jax.sharding.PartitionSpec,
    w_spec: jax.sharding.PartitionSpec,
    mesh: jax.sharding.Mesh,
) -> tuple[jax.sharding.PartitionSpec, float]:
  """Runs sharded x @ w under jax.jit and returns (output_spec, max_abs_err)."""
  ref = np.asarray(x @ w)
  x_s = jax.device_put(x, NamedSharding(mesh, x_spec))
  w_s = jax.device_put(w, NamedSharding(mesh, w_spec))
  out = jax.jit(lambda a, b: a @ b)(x_s, w_s)
  if not isinstance(out.sharding, NamedSharding):
    raise TypeError(f'Expected NamedSharding output, got {out.sharding!r}')
  err = float(np.max(np.abs(np.asarray(out) - ref)))
  return out.sharding.spec, err


# 14.2: TP communication cost and maximum profitable TP degree.
def tp_mlp_roofline(
    tokens: int,
    d_model: int,
    d_ff: int,
    tp: int,
    peak_flops: float,
    bw_bps: float,
    swiglu: bool = True,
    act_bytes: int = 2,
) -> tuple[float, float]:
  """Returns (t_math_s, t_comm_s) for one forward TP MLP pass."""
  for val, name in (
      (tokens, 'tokens'),
      (d_model, 'd_model'),
      (d_ff, 'd_ff'),
      (tp, 'tp'),
      (peak_flops, 'peak_flops'),
      (bw_bps, 'bw_bps'),
      (act_bytes, 'act_bytes'),
  ):
    _require_positive(val, name)
  n_matmuls = 3 if swiglu else 2
  t_math = float(n_matmuls * 2.0 * tokens * d_model * d_ff / (tp * peak_flops))
  if tp == 1:
    return t_math, 0.0
  payload = act_bytes * tokens * d_model
  t_comm = float(2.0 * ((tp - 1) / tp) * payload / bw_bps)
  return t_math, t_comm


def max_tp_degree(
    d_ff: int,
    peak_flops: float,
    bw_bps: float,
    n_kv_heads: int | None = None,
    swiglu: bool = True,
) -> int:
  """Returns the largest power-of-2 TP degree >= 1 within the overlap ceiling."""
  _require_positive(d_ff, 'd_ff')
  _require_positive(peak_flops, 'peak_flops')
  _require_positive(bw_bps, 'bw_bps')
  factor = 1.5 if swiglu else 1.0
  cap = factor * d_ff / (peak_flops / bw_bps)
  if n_kv_heads is not None:
    _require_positive(n_kv_heads, 'n_kv_heads')
    cap = min(cap, float(n_kv_heads))
  if cap < 1.0:
    return 1
  return 1 << (int(cap).bit_length() - 1)


def tp_layer_comm_time(
    tokens: int,
    d_model: int,
    tp: int,
    bw_bps: float,
    act_bytes: int = 2,
) -> float:
  """Returns total fwd + bwd TP AllReduce time (4 AllReduces) for one layer."""
  for val, name in (
      (tokens, 'tokens'),
      (d_model, 'd_model'),
      (tp, 'tp'),
      (bw_bps, 'bw_bps'),
      (act_bytes, 'act_bytes'),
  ):
    _require_positive(val, name)
  if tp == 1:
    return 0.0
  payload = act_bytes * tokens * d_model
  return float(4.0 * 2.0 * ((tp - 1) / tp) * payload / bw_bps)


def residual_activation_bytes(
    tokens: int,
    d_model: int,
    tp: int,
    sequence_parallel: bool = False,
    act_bytes: int = 2,
) -> int:
  """Returns per-chip bytes for one residual-stream tensor [tokens, d_model]."""
  for val, name in (
      (tokens, 'tokens'),
      (d_model, 'd_model'),
      (tp, 'tp'),
      (act_bytes, 'act_bytes'),
  ):
    _require_positive(val, name)
  total = int(tokens * d_model * act_bytes)
  if sequence_parallel:
    if tokens % tp != 0:
      raise ValueError(f'tokens ({tokens}) must be divisible by tp ({tp})')
    return total // tp
  return total


def tp_fsdp_joint_roofline(
    tokens_per_dp: int,
    d_model: int,
    d_ff: int,
    n_params_layer: int,
    tp: int,
    fsdp: int,
    peak_flops: float,
    tp_bw_bps: float,
    fsdp_bw_bps: float,
    swiglu: bool = True,
    act_bytes: int = 2,
    weight_bytes: int = 2,
    grad_bytes: int = 2,
) -> dict[str, float | str]:
  """Combines per-layer TP and FSDP estimates and names the limiting resource."""
  del d_ff, swiglu
  for val, name in (
      (tokens_per_dp, 'tokens_per_dp'),
      (d_model, 'd_model'),
      (n_params_layer, 'n_params_layer'),
      (tp, 'tp'),
      (fsdp, 'fsdp'),
      (peak_flops, 'peak_flops'),
      (tp_bw_bps, 'tp_bw_bps'),
      (fsdp_bw_bps, 'fsdp_bw_bps'),
      (act_bytes, 'act_bytes'),
      (weight_bytes, 'weight_bytes'),
      (grad_bytes, 'grad_bytes'),
  ):
    _require_positive(val, name)
  t_math = float(6.0 * tokens_per_dp * n_params_layer / (tp * peak_flops))
  t_tp = tp_layer_comm_time(
      tokens_per_dp, d_model, tp, tp_bw_bps, act_bytes=act_bytes
  )
  if fsdp == 1:
    t_fsdp = 0.0
  else:
    t_fsdp = float(
        ((fsdp - 1) / fsdp)
        * (n_params_layer / tp)
        * (2 * weight_bytes + grad_bytes)
        / fsdp_bw_bps
    )
  if t_math >= max(t_tp, t_fsdp):
    bottleneck = 'COMPUTE'
  elif t_tp >= t_fsdp:
    bottleneck = 'TP_LINK'
  else:
    bottleneck = 'FSDP_LINK'
  return {
      't_math_s': t_math,
      't_tp_comm_s': t_tp,
      't_fsdp_comm_s': t_fsdp,
      't_step_s': max(t_math, t_tp, t_fsdp),
      'bottleneck': bottleneck,
  }


# 14.3: Auto-partitioned TP Transformer block.
def auto_tp_block_shardings(
    mesh: jax.sharding.Mesh,
) -> dict[str, jax.sharding.NamedSharding]:
  """Returns NamedShardings for one 2D ('fsdp', 'tp') Transformer block."""
  _require_axes(mesh, 'fsdp', 'tp')
  return {
      'wq': NamedSharding(mesh, P('fsdp', 'tp', None)),
      'wk': NamedSharding(mesh, P('fsdp', 'tp', None)),
      'wv': NamedSharding(mesh, P('fsdp', 'tp', None)),
      'wo': NamedSharding(mesh, P('tp', None, 'fsdp')),
      'w_gate': NamedSharding(mesh, P('fsdp', 'tp')),
      'w_up': NamedSharding(mesh, P('fsdp', 'tp')),
      'w_down': NamedSharding(mesh, P('tp', 'fsdp')),
      'attn_norm': NamedSharding(mesh, P()),
      'mlp_norm': NamedSharding(mesh, P()),
  }


def auto_tp_swiglu(
    x: jax.Array,
    params: Mapping[str, jax.Array],
    mesh: jax.sharding.Mesh,
    sequence_parallel: bool = False,
) -> jax.Array:
  """Computes silu(x @ w_gate) * (x @ w_up) @ w_down with sharding constraints."""
  _require_axes(mesh, 'fsdp', 'tp')
  seq_axis = 'tp' if sequence_parallel else None
  act_sharding = NamedSharding(mesh, P('fsdp', seq_axis, None))
  hid_sharding = NamedSharding(mesh, P('fsdp', None, 'tp'))
  x = jax.lax.with_sharding_constraint(x, act_sharding)
  hidden = jax.nn.silu(x @ params['w_gate']) * (x @ params['w_up'])
  hidden = jax.lax.with_sharding_constraint(hidden, hid_sharding)
  out = hidden @ params['w_down']
  return jax.lax.with_sharding_constraint(out, act_sharding)


def auto_tp_gqa(
    x: jax.Array,
    params: Mapping[str, jax.Array],
    mesh: jax.sharding.Mesh,
    sequence_parallel: bool = False,
) -> jax.Array:
  """Computes causal GQA with sharding constraints on a ('fsdp', 'tp') mesh."""
  _require_axes(mesh, 'fsdp', 'tp')
  n_q = params['wq'].shape[1]
  n_kv = params['wk'].shape[1]
  if n_q % n_kv != 0:
    raise ValueError(f'n_q ({n_q}) must be divisible by n_kv ({n_kv})')
  if n_kv % mesh.shape['tp'] != 0:
    raise ValueError(
        f"n_kv ({n_kv}) must be divisible by tp ({mesh.shape['tp']})"
    )
  seq_axis = 'tp' if sequence_parallel else None
  act_sharding = NamedSharding(mesh, P('fsdp', seq_axis, None))
  head_sharding = NamedSharding(mesh, P('fsdp', None, 'tp', None))
  x = jax.lax.with_sharding_constraint(x, act_sharding)
  q = jax.lax.with_sharding_constraint(
      jnp.einsum('btd,dqh->btqh', x, params['wq']), head_sharding
  )
  k = jax.lax.with_sharding_constraint(
      jnp.einsum('btd,dkh->btkh', x, params['wk']), head_sharding
  )
  v = jax.lax.with_sharding_constraint(
      jnp.einsum('btd,dkh->btkh', x, params['wv']), head_sharding
  )
  b, t, _, d_head = q.shape
  group = n_q // n_kv
  q_g = jax.lax.with_sharding_constraint(
      q.reshape(b, t, n_kv, group, d_head),
      NamedSharding(mesh, P('fsdp', None, 'tp', None, None)),
  )
  scores = jnp.einsum('btkgh,bskh->bkgts', q_g, k) / math.sqrt(d_head)
  mask = jnp.tril(jnp.ones((t, t), dtype=jnp.bool_))
  scores = jnp.where(mask[None, None, None, :, :], scores, -jnp.inf)
  weights = jax.nn.softmax(scores, axis=-1)
  attn = jnp.einsum('bkgts,bskh->btkgh', weights, v).reshape(b, t, n_q, d_head)
  attn = jax.lax.with_sharding_constraint(attn, head_sharding)
  out = jnp.einsum('btqh,qhd->btd', attn, params['wo'])
  return jax.lax.with_sharding_constraint(out, act_sharding)


# 14.4: Explicit shard_map TP layers.
def make_shard_map_swiglu(
    mesh: jax.sharding.Mesh,
) -> Callable[[jax.Array, jax.Array, jax.Array, jax.Array], jax.Array]:
  """Returns a shard_map SwiGLU over (x, w_gate, w_up, w_down) on 1D 'tp' mesh."""
  _require_axes(mesh, 'tp')

  def _fn(
      x: jax.Array, w_gate: jax.Array, w_up: jax.Array, w_down: jax.Array
  ) -> jax.Array:
    hidden = jax.nn.silu(x @ w_gate) * (x @ w_up)
    return jax.lax.psum(hidden @ w_down, axis_name='tp')

  return jax.shard_map(
      _fn,
      mesh=mesh,
      in_specs=(
          P(None, None, None),
          P(None, 'tp'),
          P(None, 'tp'),
          P('tp', None),
      ),
      out_specs=P(None, None, None),
  )


def make_shard_map_sp_swiglu(
    mesh: jax.sharding.Mesh,
) -> Callable[[jax.Array, jax.Array, jax.Array, jax.Array], jax.Array]:
  """Returns a sequence-parallel shard_map SwiGLU on a 1D 'tp' mesh."""
  _require_axes(mesh, 'tp')

  def _fn(
      x: jax.Array, w_gate: jax.Array, w_up: jax.Array, w_down: jax.Array
  ) -> jax.Array:
    x_full = jax.lax.all_gather(x, 'tp', axis=1, tiled=True)
    hidden = jax.nn.silu(x_full @ w_gate) * (x_full @ w_up)
    partial_out = hidden @ w_down
    return jax.lax.psum_scatter(
        partial_out, 'tp', scatter_dimension=1, tiled=True
    )

  return jax.shard_map(
      _fn,
      mesh=mesh,
      in_specs=(
          P(None, 'tp', None),
          P(None, 'tp'),
          P(None, 'tp'),
          P('tp', None),
      ),
      out_specs=P(None, 'tp', None),
  )


def make_shard_map_gqa(
    mesh: jax.sharding.Mesh,
) -> Callable[
    [jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], jax.Array
]:
  """Returns a shard_map causal GQA over (x, wq, wk, wv, wo) on 1D 'tp' mesh."""
  _require_axes(mesh, 'tp')

  def _fn(
      x: jax.Array,
      wq: jax.Array,
      wk: jax.Array,
      wv: jax.Array,
      wo: jax.Array,
  ) -> jax.Array:
    q = jnp.einsum('btd,dqh->btqh', x, wq)
    k = jnp.einsum('btd,dkh->btkh', x, wk)
    v = jnp.einsum('btd,dkh->btkh', x, wv)
    attn = _causal_gqa_core(q, k, v)
    partial_out = jnp.einsum('btqh,qhd->btd', attn, wo)
    return jax.lax.psum(partial_out, axis_name='tp')

  return jax.shard_map(
      _fn,
      mesh=mesh,
      in_specs=(
          P(None, None, None),
          P(None, 'tp', None),
          P(None, 'tp', None),
          P(None, 'tp', None),
          P('tp', None, None),
      ),
      out_specs=P(None, None, None),
  )


def make_shard_map_2d_swiglu(
    mesh: jax.sharding.Mesh,
) -> Callable[[jax.Array, jax.Array, jax.Array, jax.Array], jax.Array]:
  """Returns a 2D ('fsdp', 'tp') shard_map SwiGLU over (x, w_gate, w_up, w_down)."""
  _require_axes(mesh, 'fsdp', 'tp')

  def _fn(
      x: jax.Array, w_gate: jax.Array, w_up: jax.Array, w_down: jax.Array
  ) -> jax.Array:
    wg = jax.lax.all_gather(w_gate, 'fsdp', axis=0, tiled=True)
    wu = jax.lax.all_gather(w_up, 'fsdp', axis=0, tiled=True)
    wd = jax.lax.all_gather(w_down, 'fsdp', axis=1, tiled=True)
    hidden = jax.nn.silu(x @ wg) * (x @ wu)
    return jax.lax.psum(hidden @ wd, axis_name='tp')

  return jax.shard_map(
      _fn,
      mesh=mesh,
      in_specs=(
          P('fsdp', None, None),
          P('fsdp', 'tp'),
          P('fsdp', 'tp'),
          P('tp', 'fsdp'),
      ),
      out_specs=P('fsdp', None, None),
  )
