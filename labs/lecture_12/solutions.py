"""Lecture 12: reference solutions for checkpointing, mixed precision and FP8."""

from collections.abc import Callable, Mapping, Sequence
import math
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import optax

_Carry = TypeVar('_Carry')
_Tree = TypeVar('_Tree')

_FP8_E4M3_MAX = 448.0


# 12.1: Remat policies inside lax.scan and memory_analysis() audit.
def get_remat_policy(mode: str) -> Any:
  """Maps a policy name to a `jax.checkpoint_policies` policy (or None).

  Supported modes:
  - `'none'` -> `None`
  - `'full'` -> `jax.checkpoint_policies.nothing_saveable`
  - `'dots'` -> `jax.checkpoint_policies.dots_with_no_batch_dims_saveable`
  - `'named_mlp'` -> `jax.checkpoint_policies.save_only_these_names('mlp_hidden')`
  Raise `ValueError` for unknown modes.
  """
  if mode == 'none':
    return None
  if mode == 'full':
    return jax.checkpoint_policies.nothing_saveable
  if mode == 'dots':
    return jax.checkpoint_policies.dots_with_no_batch_dims_saveable
  if mode == 'named_mlp':
    return jax.checkpoint_policies.save_only_these_names('mlp_hidden')
  raise ValueError(f'Unknown remat mode: {mode!r}')


def run_scanned_stack(
    layer_fn: Callable[[_Carry, Any], tuple[_Carry, Any]],
    x: _Carry,
    stacked_params: Any,
    remat_mode: str = 'none',
) -> _Carry:
  """Runs `layer_fn` across `stacked_params` with `jax.lax.scan`.

  When `remat_mode == 'none'`, scan `layer_fn` directly. Otherwise wrap
  `layer_fn` *inside* `jax.lax.scan` using
  `jax.checkpoint(layer_fn, policy=get_remat_policy(remat_mode))`. Returns the
  final carry (discarding scan outputs).
  """
  policy = get_remat_policy(remat_mode)
  body = layer_fn if policy is None else jax.checkpoint(layer_fn, policy=policy)
  x_out, _ = jax.lax.scan(body, x, stacked_params)
  return x_out


def measure_grad_temp_bytes(
    loss_fn: Callable[[Any, Any, str], jax.Array],
    x: Any,
    stacked_params: Any,
    remat_mode: str,
) -> int:
  """Returns compiled `temp_size_in_bytes` for `value_and_grad` of `loss_fn`.

  Compiles `jax.jit(jax.value_and_grad(lambda p: loss_fn(x, p, remat_mode)))`
  on `stacked_params` and returns `mem.temp_size_in_bytes`, or `0` if
  `memory_analysis()` returns `None`.
  """
  get_remat_policy(remat_mode)
  compiled = (
      jax.jit(jax.value_and_grad(lambda p: loss_fn(x, p, remat_mode)))
      .lower(stacked_params)
      .compile()
  )
  mem = compiled.memory_analysis()
  return int(getattr(mem, 'temp_size_in_bytes', 0) or 0) if mem is not None else 0


def nested_sqrt_scan(
    layer_fn: Callable[[_Carry, Any], tuple[_Carry, Any]],
    x: _Carry,
    stacked_params: Any,
    block_size: int | None = None,
) -> _Carry:
  """Runs a two-level checkpointed scan over `sqrt(L)` blocks of layers.

  Splits the leading layer axis `L` of `stacked_params` into blocks of
  `block_size` (defaulting to `math.isqrt(L)`), checkpoints both the inner
  `layer_fn` and the outer block scan, and returns the final carry. Reject
  nonpositive or non-divisible `block_size` with ValueError.
  """
  leaves = jax.tree_util.tree_leaves(stacked_params)
  if not leaves or leaves[0].ndim == 0:
    raise ValueError('stacked_params must have at least one layer-stacked leaf')
  n_layers = leaves[0].shape[0]
  bs = math.isqrt(n_layers) if block_size is None else block_size
  if bs <= 0 or n_layers == 0 or n_layers % bs != 0:
    raise ValueError('n_layers must be positive and divisible by block_size')
  n_blocks = n_layers // bs
  blocked = jax.tree_util.tree_map(
      lambda leaf: leaf.reshape((n_blocks, bs) + leaf.shape[1:]), stacked_params
  )
  inner = jax.checkpoint(
      layer_fn, policy=jax.checkpoint_policies.nothing_saveable
  )

  @jax.checkpoint
  def outer(carry: _Carry, block_params: Any) -> tuple[_Carry, None]:
    new_carry, _ = jax.lax.scan(inner, carry, block_params)
    return new_carry, None

  final_carry, _ = jax.lax.scan(outer, x, blocked)
  return final_carry


# 12.2: Microbatch gradient accumulation and memory planner.
def accumulate_grads(
    loss_fn: Callable[[_Tree, Any], jax.Array],
    params: _Tree,
    microbatches: Any,
) -> tuple[jax.Array, _Tree]:
  """Accumulates mean loss and mean gradients over microbatches in float32.

  Folds over the leading axis `K` of `microbatches` using `jax.lax.scan`,
  accumulating scalar loss and every gradient leaf in `jnp.float32`, then
  divides by `K`. Reject empty microbatches (`K == 0`) with ValueError.
  """
  leaves = jax.tree_util.tree_leaves(microbatches)
  if not leaves or leaves[0].shape[0] == 0:
    raise ValueError('microbatches must be nonempty along axis 0')
  num_micro = leaves[0].shape[0]
  init_grads = jax.tree_util.tree_map(
      lambda p: jnp.zeros_like(p, dtype=jnp.float32), params
  )
  val_and_grad = jax.value_and_grad(loss_fn)

  def micro_step(carry: tuple[jax.Array, _Tree], mb: Any):
    loss_sum, grad_sum = carry
    loss, grads = val_and_grad(params, mb)
    grad_sum = jax.tree_util.tree_map(
        lambda acc, g: acc + g.astype(jnp.float32), grad_sum, grads
    )
    return (loss_sum + loss.astype(jnp.float32), grad_sum), None

  (loss_sum, grad_sum), _ = jax.lax.scan(
      micro_step, (jnp.float32(0.0), init_grads), microbatches
  )
  mean_grads = jax.tree_util.tree_map(lambda g: g / num_micro, grad_sum)
  return loss_sum / num_micro, mean_grads


def estimate_activation_bytes(
    n_layers: int,
    batch_size: int,
    seq_len: int,
    d_model: int,
    n_heads: int,
    use_flash: bool = True,
    remat_mode: str = 'none',
) -> int:
  """Estimates total bf16 activation bytes across `n_layers` Transformer blocks.

  Uses `full_layer = 34 * B * L * d_model + (0 if use_flash else 5 * n_heads *
  B * L^2)`. Returns:
  - `'none'`: `n_layers * full_layer`
  - `'full'`: `n_layers * (2 * B * L * d_model) + full_layer`
  - `'selective'`: `int(0.4 * n_layers * full_layer)`
  Raise `ValueError` for invalid `remat_mode` or negative/nonpositive sizes.
  """
  if n_layers < 0 or min(batch_size, seq_len, d_model, n_heads) <= 0:
    raise ValueError('Invalid layer count or tensor dimension')
  if n_layers == 0:
    if remat_mode not in ('none', 'full', 'selective'):
      raise ValueError(f'Unknown remat_mode: {remat_mode!r}')
    return 0
  attn_term = 0 if use_flash else 5 * n_heads * batch_size * (seq_len ** 2)
  full_layer = 34 * batch_size * seq_len * d_model + attn_term
  if remat_mode == 'none':
    return n_layers * full_layer
  if remat_mode == 'full':
    return n_layers * (2 * batch_size * seq_len * d_model) + full_layer
  if remat_mode == 'selective':
    return int(0.4 * n_layers * full_layer)
  raise ValueError(f'Unknown remat_mode: {remat_mode!r}')


def plan_microbatch_config(
    n_params: int | float,
    n_layers: int,
    d_model: int,
    n_heads: int,
    global_batch: int,
    seq_len: int,
    hbm_budget_bytes: int | float,
    use_flash: bool = True,
    headroom_frac: float = 0.85,
) -> dict[str, Any] | None:
  """Finds the fastest `(remat_mode, b_micro)` fitting within HBM headroom.

  Uses `static_bytes = 16 * int(n_params)`. Iterates `remat_mode` in
  `('none', 'selective', 'full')` and divisors `b_micro` of `global_batch`
  from largest to smallest. Returns the first dict with keys `remat_mode`,
  `b_micro`, `grad_accum_steps`, `static_bytes`, `act_bytes`, and `total_bytes`
  where `total_bytes <= hbm_budget_bytes * headroom_frac`, or `None` if no
  configuration fits.
  """
  if (
      n_params < 0
      or n_layers < 0
      or min(d_model, n_heads, global_batch, seq_len) <= 0
      or hbm_budget_bytes < 0
      or not (0.0 < headroom_frac <= 1.0)
  ):
    raise ValueError('Invalid planner argument')
  static_bytes = 16 * int(n_params)
  limit = hbm_budget_bytes * headroom_frac
  divisors = [b for b in range(global_batch, 0, -1) if global_batch % b == 0]
  for remat_mode in ('none', 'selective', 'full'):
    for b_micro in divisors:
      act_bytes = estimate_activation_bytes(
          n_layers,
          b_micro,
          seq_len,
          d_model,
          n_heads,
          use_flash=use_flash,
          remat_mode=remat_mode,
      )
      total_bytes = static_bytes + act_bytes
      if total_bytes <= limit:
        return {
            'remat_mode': remat_mode,
            'b_micro': b_micro,
            'grad_accum_steps': global_batch // b_micro,
            'static_bytes': static_bytes,
            'act_bytes': act_bytes,
            'total_bytes': total_bytes,
        }
  return None


# 12.3: Mixed-precision train_step, bf16 swamping and fp32 guards.
def bf16_min_nonzero_step(value: float) -> float:
  """Returns the ULP gap above `jnp.bfloat16(value)` as a Python float.

  Reject nonfinite inputs with ValueError.
  """
  if not math.isfinite(value):
    raise ValueError('value must be finite')
  x = jnp.bfloat16(value)
  nxt = jnp.nextafter(x, jnp.bfloat16(jnp.inf))
  return float(nxt.astype(jnp.float32) - x.astype(jnp.float32))


def safe_rmsnorm_f32(
    x: jax.Array, weight: jax.Array, eps: float = 1e-6
) -> jax.Array:
  """Computes RMSNorm with `float32` mean-square/rsqrt, cast back to `x.dtype`."""
  x_f32 = x.astype(jnp.float32)
  w_f32 = weight.astype(jnp.float32)
  mean_sq = jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True)
  y_f32 = x_f32 * jax.lax.rsqrt(mean_sq + eps) * w_f32
  return y_f32.astype(x.dtype)


def safe_cross_entropy_f32(logits: jax.Array, targets: jax.Array) -> jax.Array:
  """Computes mean next-token cross-entropy in `float32` from any-dtype logits.

  Upcast `logits` to `jnp.float32` *before* `jax.nn.log_softmax(..., axis=-1)`,
  gather `-log_probs` at integer `targets` (shape `logits.shape[:-1]`), and
  return the scalar `float32` mean.
  """
  logits_f32 = logits.astype(jnp.float32)
  log_probs = jax.nn.log_softmax(logits_f32, axis=-1)
  idx = targets[..., None].astype(jnp.int32)
  picked = jnp.take_along_axis(log_probs, idx, axis=-1)
  return -jnp.mean(picked)


def _cast_floating_tree(tree: _Tree, dtype: jax.typing.DTypeLike) -> _Tree:
  def cast(leaf: Any) -> Any:
    if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating):
      return leaf.astype(dtype)
    return leaf

  return jax.tree_util.tree_map(cast, tree)


def make_mixed_precision_step(
    forward_fn: Callable[[Any, jax.Array, Any], jax.Array],
    optimizer: optax.GradientTransformation,
    cfg: Any,
) -> Callable[[Any, Any, Mapping[str, jax.Array]], tuple[Any, Any, jax.Array]]:
  """Returns a `jax.jit`-ed `(master_params, opt_state, batch)` train step.

  Closes over `forward_fn`, `optimizer` and `cfg`. Inside `loss_fn`, cast
  floating leaves of `master_params` to `jnp.bfloat16`, evaluate
  `forward_fn(p_bf16, batch['ids'], cfg)`, and call
  `safe_cross_entropy_f32(logits, batch['targets'])`. Differentiate w.r.t.
  `master_params` so gradients remain `float32`, apply `optimizer.update` and
  `optax.apply_updates`, and return `(new_master_params, new_opt_state, loss)`.
  """

  @jax.jit
  def mixed_precision_train_step(
      master_params: Any, opt_state: Any, batch: Mapping[str, jax.Array]
  ) -> tuple[Any, Any, jax.Array]:
    def loss_fn(p_f32: Any) -> jax.Array:
      p_bf16 = _cast_floating_tree(p_f32, jnp.bfloat16)
      logits = forward_fn(p_bf16, batch['ids'], cfg)
      return safe_cross_entropy_f32(logits, batch['targets'])

    loss, grads_f32 = jax.value_and_grad(loss_fn)(master_params)
    updates, new_opt_state = optimizer.update(grads_f32, opt_state, master_params)
    new_master_params = optax.apply_updates(master_params, updates)
    return new_master_params, new_opt_state, loss

  return mixed_precision_train_step


def stochastic_round_bf16(key: jax.Array, x_f32: jax.Array) -> jax.Array:
  """Rounds `x_f32` to `jnp.bfloat16` with zero expected bias.

  Picks between the nearest `bfloat16` `r` and its adjacent neighbor `other`
  on the side of `x_f32` with probability `|x_f32 - r| / |other - r|` using
  `jax.random.uniform(key, x_f32.shape)`.
  """
  x = x_f32.astype(jnp.float32)
  r_bf16 = x.astype(jnp.bfloat16)
  r = r_bf16.astype(jnp.float32)
  up = jnp.nextafter(r_bf16, jnp.bfloat16(jnp.inf))
  down = jnp.nextafter(r_bf16, jnp.bfloat16(-jnp.inf))
  other = jnp.where(r <= x, up, down).astype(jnp.float32)
  denom = jnp.where(other == r, 1.0, other - r)
  prob = jnp.where(x == r, 0.0, (x - r) / denom)
  u = jax.random.uniform(key, shape=x.shape, dtype=jnp.float32)
  return jnp.where(u < prob, other, r).astype(jnp.bfloat16)


# 12.4: Block-wise FP8 scaling and Pareto audit.
def _check_block_shape(
    x: jax.Array, block_h: int, block_w: int
) -> tuple[int, int]:
  if x.ndim != 2:
    raise ValueError('Expected a 2D array [H, W]')
  h, w = x.shape
  if (
      block_h <= 0
      or block_w <= 0
      or h == 0
      or w == 0
      or h % block_h != 0
      or w % block_w != 0
  ):
    raise ValueError('Shape must be positive and divisible by (block_h, block_w)')
  return h, w


def quantize_fp8_e4m3_blocks(
    x: jax.Array, block_h: int = 128, block_w: int = 128
) -> tuple[jax.Array, jax.Array]:
  """Quantizes 2D `x[H, W]` to `jnp.float8_e4m3fn` with per-block scales.

  Reshape to `[H // block_h, block_h, W // block_w, block_w]`, compute
  `scale = maximum(amax, 1e-12) / 448.0` per block in `float32`, and return
  `(q_fp8[H, W], scales[H // block_h, W // block_w])`. Reject non-2D or
  non-divisible inputs with ValueError.
  """
  h, w = _check_block_shape(x, block_h, block_w)
  gh, gw = h // block_h, w // block_w
  blocks = x.astype(jnp.float32).reshape(gh, block_h, gw, block_w)
  amax = jnp.max(jnp.abs(blocks), axis=(1, 3), keepdims=True)
  scale = jnp.maximum(amax, 1e-12) / _FP8_E4M3_MAX
  q_fp8 = jnp.clip(blocks / scale, -_FP8_E4M3_MAX, _FP8_E4M3_MAX).astype(
      jnp.float8_e4m3fn
  )
  return q_fp8.reshape(h, w), scale.reshape(gh, gw).astype(jnp.float32)


def dequantize_fp8_e4m3_blocks(
    q_fp8: jax.Array, scales: jax.Array, block_h: int = 128, block_w: int = 128
) -> jax.Array:
  """Dequantizes block-scaled `q_fp8[H, W]` back to `float32[H, W]`."""
  h, w = _check_block_shape(q_fp8, block_h, block_w)
  gh, gw = h // block_h, w // block_w
  if scales.shape != (gh, gw):
    raise ValueError(f'Expected scales of shape {(gh, gw)}, got {scales.shape}')
  q_blocks = q_fp8.astype(jnp.float32).reshape(gh, block_h, gw, block_w)
  s_blocks = scales.astype(jnp.float32)[:, None, :, None]
  return (q_blocks * s_blocks).reshape(h, w)


def compare_fp8_scaling_error(
    x: jax.Array,
    block_h: int = 128,
    block_w: int = 128,
    exclude_block: tuple[int, int] | None = None,
) -> dict[str, float]:
  """Compares per-tensor vs block-wise relative Frobenius error in E4M3 FP8.

  When `exclude_block=(bi, bj)` is supplied, omits that block from both
  numerator and denominator norms. Returns
  `{'per_tensor_rel_err': ..., 'blockwise_rel_err': ...}`.
  """
  h, w = _check_block_shape(x, block_h, block_w)
  x_f32 = x.astype(jnp.float32)

  qt, st = quantize_fp8_e4m3_blocks(x_f32, block_h=h, block_w=w)
  xt_hat = dequantize_fp8_e4m3_blocks(qt, st, block_h=h, block_w=w)

  qb, sb = quantize_fp8_e4m3_blocks(x_f32, block_h=block_h, block_w=block_w)
  xb_hat = dequantize_fp8_e4m3_blocks(qb, sb, block_h=block_h, block_w=block_w)

  mask = jnp.ones((h, w), dtype=jnp.bool_)
  if exclude_block is not None:
    bi, bj = exclude_block
    if not (0 <= bi < h // block_h and 0 <= bj < w // block_w):
      raise ValueError('exclude_block index out of range')
    mask = mask.at[
        bi * block_h : (bi + 1) * block_h, bj * block_w : (bj + 1) * block_w
    ].set(False)

  denom = jnp.maximum(jnp.linalg.norm(jnp.where(mask, x_f32, 0.0)), 1e-12)
  per_tensor = jnp.linalg.norm(jnp.where(mask, x_f32 - xt_hat, 0.0)) / denom
  blockwise = jnp.linalg.norm(jnp.where(mask, x_f32 - xb_hat, 0.0)) / denom
  return {
      'per_tensor_rel_err': float(per_tensor),
      'blockwise_rel_err': float(blockwise),
  }


def memory_time_pareto_report(entries: Sequence[Mapping[str, Any]]) -> str:
  """Renders a Markdown table of `(remat_mode, dtype, memory_bytes, step_time_s)`.

  Each entry dict supplies `remat_mode`, `dtype`, `memory_bytes`, and
  `step_time_s`. Adds a `Pareto` column marking entries that are not dominated
  (lower or equal on both memory and time, strictly lower on at least one).
  """
  lines = [
      '| Remat | Dtype | Memory (bytes) | Step time (s) | Pareto |',
      '|---|---|---:|---:|---|',
  ]
  for i, entry in enumerate(entries):
    mem_i = float(entry['memory_bytes'])
    time_i = float(entry['step_time_s'])
    dominated = any(
        j != i
        and float(other['memory_bytes']) <= mem_i
        and float(other['step_time_s']) <= time_i
        and (
            float(other['memory_bytes']) < mem_i
            or float(other['step_time_s']) < time_i
        )
        for j, other in enumerate(entries)
    )
    flag = 'no' if dominated else 'yes'
    lines.append(
        f"| {entry['remat_mode']} | {entry['dtype']} | "
        f"{int(entry['memory_bytes'])} | {time_i:.6f} | {flag} |"
    )
  return '\n'.join(lines)
