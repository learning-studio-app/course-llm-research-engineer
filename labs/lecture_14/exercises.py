"""Lecture 14: starter exercises for tensor parallelism and shard_map."""

from collections.abc import Callable, Mapping
from typing import Literal

import jax

P = jax.sharding.PartitionSpec
Collective = Literal['none', 'all-reduce', 'all-gather-x', 'all-gather-w']


# 14.1: Sharded-matmul algebra verifier.
def classify_sharded_matmul(
    x_spec: jax.sharding.PartitionSpec,
    w_spec: jax.sharding.PartitionSpec,
    x_bytes: int = 0,
    w_bytes: int = 0,
) -> tuple[Collective, jax.sharding.PartitionSpec]:
  """Classifies required collective and output spec for X[B, D] @ W[D, F].

  Accepts 2D PartitionSpecs over a single optional mesh axis 'x' (pad trailing
  Nones to length 2 because JAX strips trailing Nones from PartitionSpec).
  Reject specs longer than 2, entries outside {None, 'x'}, P('x', 'x'), or
  negative byte counts with ValueError.

  Rules:
    - (None, None) @ (None, None) -> ('none', P(None, None))
    - ('x', None)  @ (None, None) -> ('none', P('x', None))
    - (None, None) @ (None, 'x')  -> ('none', P(None, 'x'))
    - (None, 'x')  @ ('x', None)  -> ('all-reduce', P(None, None))
    - ('x', None)  @ ('x', None)  -> ('all-gather-w', P('x', None))
    - (None, 'x')  @ (None, None) -> ('all-gather-x', P(None, None))
    - (None, None) @ ('x', None)  -> ('all-gather-w', P(None, None))
    - (None, 'x')  @ (None, 'x')  -> ('all-gather-x', P(None, 'x'))
    - ('x', None)  @ (None, 'x')  -> ('all-gather-w', P('x', None)) if
      w_bytes <= x_bytes else ('all-gather-x', P(None, 'x'))
  """
  raise NotImplementedError('classify_sharded_matmul')


def verify_matmul_case(
    x: jax.Array,
    w: jax.Array,
    x_spec: jax.sharding.PartitionSpec,
    w_spec: jax.sharding.PartitionSpec,
    mesh: jax.sharding.Mesh,
) -> tuple[jax.sharding.PartitionSpec, float]:
  """Runs sharded x @ w under jax.jit and returns (output_spec, max_abs_err).

  Compare the sharded product against the unsharded reference x @ w and return
  the maximum absolute difference as a Python float.
  """
  raise NotImplementedError('verify_matmul_case')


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
  """Returns (t_math_s, t_comm_s) for one forward TP MLP pass.

  Uses 3 matmuls when swiglu=True (gate, up, down) else 2. Forward compute per
  chip is n_matmuls * 2 * tokens * d_model * d_ff / (tp * peak_flops). Forward
  AllReduce on act_bytes * tokens * d_model bytes uses the exact (tp - 1) / tp
  factor and returns 0.0 when tp == 1. Reject nonpositive inputs with
  ValueError.
  """
  raise NotImplementedError('tp_mlp_roofline')


def max_tp_degree(
    d_ff: int,
    peak_flops: float,
    bw_bps: float,
    n_kv_heads: int | None = None,
    swiglu: bool = True,
) -> int:
  """Returns the largest power-of-2 TP degree >= 1 within the overlap ceiling.

  Computes factor * d_ff / (peak_flops / bw_bps) where factor is 1.5 for SwiGLU
  and 1.0 for a 2-matrix MLP, capped by n_kv_heads when provided. Reject
  nonpositive inputs with ValueError.
  """
  raise NotImplementedError('max_tp_degree')


def tp_layer_comm_time(
    tokens: int,
    d_model: int,
    tp: int,
    bw_bps: float,
    act_bytes: int = 2,
) -> float:
  """Returns total fwd + bwd TP AllReduce time (4 AllReduces) for one layer.

  Returns 0.0 when tp == 1. Reject nonpositive inputs with ValueError.
  """
  raise NotImplementedError('tp_layer_comm_time')


def residual_activation_bytes(
    tokens: int,
    d_model: int,
    tp: int,
    sequence_parallel: bool = False,
    act_bytes: int = 2,
) -> int:
  """Returns per-chip bytes for one residual-stream tensor [tokens, d_model].

  When sequence_parallel=True, require tokens % tp == 0 and divide by tp.
  Reject nonpositive inputs with ValueError.
  """
  raise NotImplementedError('residual_activation_bytes')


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
  """Combines per-layer TP and FSDP estimates and names the limiting resource.

  Per-chip step compute is 6 * tokens_per_dp * n_params_layer / (tp * C).
  TP comm is tp_layer_comm_time(tokens_per_dp, d_model, tp, tp_bw_bps,
  act_bytes). FSDP comm across the (n_params_layer / tp) slice is
  ((fsdp - 1) / fsdp) * (n_params_layer / tp) * (2 * weight_bytes + grad_bytes)
  / fsdp_bw_bps (0.0 when fsdp == 1). Returns a dict with keys 't_math_s',
  't_tp_comm_s', 't_fsdp_comm_s', 't_step_s', and 'bottleneck' (one of
  'COMPUTE', 'TP_LINK', 'FSDP_LINK').
  """
  raise NotImplementedError('tp_fsdp_joint_roofline')


# 14.3: Auto-partitioned TP Transformer block.
def auto_tp_block_shardings(
    mesh: jax.sharding.Mesh,
) -> dict[str, jax.sharding.NamedSharding]:
  """Returns NamedShardings for one 2D ('fsdp', 'tp') Transformer block.

  Keys and specs:
    wq, wk, wv: P('fsdp', 'tp', None)
    wo:         P('tp', None, 'fsdp')
    w_gate:     P('fsdp', 'tp')
    w_up:       P('fsdp', 'tp')
    w_down:     P('tp', 'fsdp')
    attn_norm:  P()
    mlp_norm:   P()
  Raise ValueError if 'fsdp' or 'tp' is missing from mesh.shape.
  """
  raise NotImplementedError('auto_tp_block_shardings')


def auto_tp_swiglu(
    x: jax.Array,
    params: Mapping[str, jax.Array],
    mesh: jax.sharding.Mesh,
    sequence_parallel: bool = False,
) -> jax.Array:
  """Computes silu(x @ w_gate) * (x @ w_up) @ w_down with sharding constraints.

  Constrain entry/exit x to P('fsdp', 'tp' if sequence_parallel else None, None)
  and the gated hidden state to P('fsdp', None, 'tp').
  """
  raise NotImplementedError('auto_tp_swiglu')


def auto_tp_gqa(
    x: jax.Array,
    params: Mapping[str, jax.Array],
    mesh: jax.sharding.Mesh,
    sequence_parallel: bool = False,
) -> jax.Array:
  """Computes causal GQA with sharding constraints on a ('fsdp', 'tp') mesh.

  Expects x[B, T, D], wq[D, n_q, d_head], wk[D, n_kv, d_head],
  wv[D, n_kv, d_head], and wo[n_q, d_head, D], with n_q % n_kv == 0 and
  n_kv % mesh.shape['tp'] == 0 (otherwise raise ValueError). Constrain q, k, v
  and attn on P('fsdp', None, 'tp', None), and entry/exit on
  P('fsdp', 'tp' if sequence_parallel else None, None).
  """
  raise NotImplementedError('auto_tp_gqa')


# 14.4: Explicit shard_map TP layers.
def make_shard_map_swiglu(
    mesh: jax.sharding.Mesh,
) -> Callable[[jax.Array, jax.Array, jax.Array, jax.Array], jax.Array]:
  """Returns a shard_map SwiGLU over (x, w_gate, w_up, w_down) on 1D 'tp' mesh.

  Specs: x replicated P(None, None, None), w_gate/w_up P(None, 'tp'),
  w_down P('tp', None), output P(None, None, None). Sum partial outputs with
  jax.lax.psum(..., axis_name='tp').
  """
  raise NotImplementedError('make_shard_map_swiglu')


def make_shard_map_sp_swiglu(
    mesh: jax.sharding.Mesh,
) -> Callable[[jax.Array, jax.Array, jax.Array, jax.Array], jax.Array]:
  """Returns a sequence-parallel shard_map SwiGLU on a 1D 'tp' mesh.

  Accept and return x with P(None, 'tp', None). Call
  jax.lax.all_gather(x, 'tp', axis=1, tiled=True) before the column-parallel
  projections and jax.lax.psum_scatter(partial, 'tp', scatter_dimension=1,
  tiled=True) after w_down.
  """
  raise NotImplementedError('make_shard_map_sp_swiglu')


def make_shard_map_gqa(
    mesh: jax.sharding.Mesh,
) -> Callable[
    [jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], jax.Array
]:
  """Returns a shard_map causal GQA over (x, wq, wk, wv, wo) on 1D 'tp' mesh.

  Shard wq, wk, wv along the head axis P(None, 'tp', None) and wo along
  P('tp', None, None), with replicated x and output P(None, None, None). Run
  local causal GQA on each shard's heads and reduce with lax.psum(..., 'tp').
  """
  raise NotImplementedError('make_shard_map_gqa')


def make_shard_map_2d_swiglu(
    mesh: jax.sharding.Mesh,
) -> Callable[[jax.Array, jax.Array, jax.Array, jax.Array], jax.Array]:
  """Returns a 2D ('fsdp', 'tp') shard_map SwiGLU over (x, w_gate, w_up, w_down).

  Specs: x P('fsdp', None, None), w_gate/w_up P('fsdp', 'tp'),
  w_down P('tp', 'fsdp'), output P('fsdp', None, None). Explicitly all-gather
  each weight along its 'fsdp' axis with tiled=True, then reduce partial outputs
  with jax.lax.psum(..., axis_name='tp').
  """
  raise NotImplementedError('make_shard_map_2d_swiglu')
