"""Lecture 5: reference solutions for training stability and diagnostics."""

from collections.abc import Callable, Mapping, Sequence
import functools
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax


class TrainState(NamedTuple):
  """Immutable training state pytree threaded through train steps.

  Attributes:
    params: Model parameter pytree.
    opt_state: Optax optimizer state pytree.
    step: Integer step counter scalar array.
    key: Base PRNG key array (kept unchanged across steps).
  """

  params: Any
  opt_state: optax.OptState
  step: jax.Array
  key: jax.Array


def _layer_norm(x: jax.Array, eps: float = 1e-5) -> jax.Array:
  """Parameter-free LayerNorm over the last axis in float32."""
  x32 = jnp.asarray(x, dtype=jnp.float32)
  mean = jnp.mean(x32, axis=-1, keepdims=True)
  var = jnp.mean(jnp.square(x32 - mean), axis=-1, keepdims=True)
  return (x32 - mean) * jax.lax.rsqrt(var + eps)


# 5.1: Pure-JAX stability telemetry.
def tensor_rms(x: jax.Array) -> jax.Array:
  """Returns sqrt(mean(x**2)) computed in float32."""
  x32 = jnp.asarray(x, dtype=jnp.float32)
  return jnp.sqrt(jnp.mean(x32 * x32))


def global_l2_norm(tree: Any) -> jax.Array:
  """Returns sqrt(sum(||leaf||_F^2)) across all leaves in float32."""
  leaves = jax.tree_util.tree_leaves(tree)
  sq = [jnp.sum(jnp.square(jnp.asarray(x, dtype=jnp.float32))) for x in leaves]
  total = functools.reduce(jnp.add, sq, jnp.array(0.0, dtype=jnp.float32))
  return jnp.sqrt(total)


def update_weight_ratios(
    updates: Any, params: Any, eps: float = 1e-8
) -> Any:
  """Returns a matching pytree of ||u||_F / (||p||_F + eps) in float32."""

  def ratio(u: jax.Array, p: jax.Array) -> jax.Array:
    u_norm = jnp.linalg.norm(jnp.asarray(u, dtype=jnp.float32))
    p_norm = jnp.linalg.norm(jnp.asarray(p, dtype=jnp.float32))
    return u_norm / (p_norm + eps)

  return jax.tree_util.tree_map(ratio, updates, params)


def tree_has_nonfinite(tree: Any) -> jax.Array:
  """Returns a scalar boolean JAX array that is True on any NaN or +/-Inf."""
  leaves = jax.tree_util.tree_leaves(tree)
  if not leaves:
    return jnp.array(False, dtype=jnp.bool_)
  flags = [jnp.any(~jnp.isfinite(jnp.asarray(x))) for x in leaves]
  return jnp.any(jnp.stack(flags))


def summarize_layer_scan(
    layer_stats: Mapping[str, jax.Array],
) -> dict[str, jax.Array]:
  """Returns min, mean and max activation RMS across scanned layers."""
  rms = jnp.asarray(layer_stats['act_rms'], dtype=jnp.float32)
  return {
      'min_act_rms': jnp.min(rms),
      'mean_act_rms': jnp.mean(rms),
      'max_act_rms': jnp.max(rms),
  }


# 5.2: Variance-preserving init and residual scaling probe.
def init_linear(
    key: jax.Array,
    d_in: int,
    d_out: int,
    scheme: str = 'lecun',
    std: float = 0.02,
) -> jax.Array:
  """Initializes a float32 linear weight matrix of shape (d_in, d_out)."""
  if d_in <= 0 or d_out <= 0:
    raise ValueError(f'Dimensions must be positive, got ({d_in}, {d_out})')
  if scheme == 'lecun':
    scale = 1.0 / math.sqrt(d_in)
  elif scheme == 'xavier':
    scale = math.sqrt(2.0 / (d_in + d_out))
  elif scheme == 'kaiming':
    scale = math.sqrt(2.0 / d_in)
  elif scheme == 'fixed':
    scale = float(std)
  else:
    raise ValueError(f'Unknown init scheme: {scheme!r}')
  return jax.random.normal(key, (d_in, d_out), dtype=jnp.float32) * scale


def residual_scale(n_layers: int, sublayers_per_block: int = 2) -> float:
  """Returns 1.0 / math.sqrt(sublayers_per_block * n_layers)."""
  if n_layers <= 0 or sublayers_per_block <= 0:
    raise ValueError('n_layers and sublayers_per_block must be positive')
  return 1.0 / math.sqrt(sublayers_per_block * n_layers)


def spectral_norm_power_iter(
    w: jax.Array, key: jax.Array, num_iters: int = 16
) -> jax.Array:
  """Estimates the largest singular value sigma_max(w) via power iteration."""
  if num_iters <= 0:
    raise ValueError(f'num_iters must be positive, got {num_iters}')
  w32 = jnp.asarray(w, dtype=jnp.float32)
  v0 = jax.random.normal(key, (w32.shape[1],), dtype=jnp.float32)
  v0 = v0 / (jnp.linalg.norm(v0) + 1e-12)
  u0 = jnp.zeros((w32.shape[0],), dtype=jnp.float32)

  def body(_, carry: tuple[jax.Array, jax.Array]):
    _, v_cur = carry
    u_next = w32 @ v_cur
    u_next = u_next / (jnp.linalg.norm(u_next) + 1e-12)
    v_next = w32.T @ u_next
    v_next = v_next / (jnp.linalg.norm(v_next) + 1e-12)
    return u_next, v_next

  u, v = jax.lax.fori_loop(0, num_iters, body, (u0, v0))
  return u @ w32 @ v


def probe_residual_rms(
    key: jax.Array,
    n_layers: int,
    d_model: int,
    use_residual_scaling: bool,
    batch_size: int = 64,
) -> jax.Array:
  """Runs lax.scan over n_layers Pre-LN blocks and returns (n_layers,) RMS."""
  scale = residual_scale(n_layers) if use_residual_scaling else 1.0
  k_x, k_layers = jax.random.split(key)
  h0 = jax.random.normal(k_x, (batch_size, d_model), dtype=jnp.float32)
  layer_keys = jax.random.split(k_layers, n_layers)

  def block(h: jax.Array, lk: jax.Array) -> tuple[jax.Array, jax.Array]:
    k1, k2 = jax.random.split(lk)
    w1 = init_linear(k1, d_model, d_model, 'lecun') * scale
    h = h + _layer_norm(h) @ w1
    w2 = init_linear(k2, d_model, d_model, 'lecun') * scale
    h = h + _layer_norm(h) @ w2
    return h, tensor_rms(h)

  _, rms_trace = jax.lax.scan(block, h0, layer_keys)
  return rms_trace


def compare_pre_vs_post_ln_grads(
    key: jax.Array, n_layers: int = 24, d_model: int = 256
) -> dict[str, jax.Array]:
  """Returns layer-0 weight gradient norms for Pre-LN and Post-LN stacks."""
  k_x, k_t, k_w = jax.random.split(key, 3)
  x = jax.random.normal(k_x, (16, d_model), dtype=jnp.float32)
  target = jax.random.normal(k_t, (16, d_model), dtype=jnp.float32)
  w_keys = jax.random.split(k_w, n_layers)
  weights = jax.vmap(lambda k: init_linear(k, d_model, d_model, 'lecun'))(
      w_keys
  )

  def run_loss(ws: jax.Array, pre_ln: bool) -> jax.Array:
    def step(h: jax.Array, w: jax.Array):
      if pre_ln:
        return h + jnp.tanh(_layer_norm(h) @ w), None
      return _layer_norm(h + jnp.tanh(h @ w)), None

    h_final, _ = jax.lax.scan(step, x, ws)
    if pre_ln:
      h_final = _layer_norm(h_final)
    return jnp.mean(h_final * target)

  g_pre = jax.grad(lambda ws: run_loss(ws, True))(weights)
  g_post = jax.grad(lambda ws: run_loss(ws, False))(weights)
  return {
      'pre_ln': jnp.linalg.norm(g_pre[0]),
      'post_ln': jnp.linalg.norm(g_post[0]),
  }


# 5.3: Reproduce and diagnose a diverging run.
def safe_masked_softmax(
    logits: jax.Array, mask: jax.Array, axis: int = -1
) -> jax.Array:
  """Computes float32 softmax where boolean mask is True."""
  logits32 = jnp.asarray(logits, dtype=jnp.float32)
  mask_b = jnp.asarray(mask, dtype=jnp.bool_)
  any_valid = jnp.any(mask_b, axis=axis, keepdims=True)
  # Use finite sentinel and zero-masked shifted logits so VJP never sees inf.
  neg_sentinel = jnp.finfo(jnp.float32).min
  masked_for_max = jnp.where(mask_b, logits32, neg_sentinel)
  row_max = jnp.where(
      any_valid, jnp.max(masked_for_max, axis=axis, keepdims=True), 0.0
  )
  safe_shifted = jnp.where(mask_b, logits32 - row_max, 0.0)
  exp_vals = jnp.where(mask_b, jnp.exp(safe_shifted), 0.0)
  denom = jnp.sum(exp_vals, axis=axis, keepdims=True)
  return exp_vals / jnp.where(any_valid, denom, 1.0)


def cross_entropy_with_z_loss(
    logits: jax.Array, targets: jax.Array, z_loss_weight: float = 1e-4
) -> jax.Array:
  """Returns mean cross-entropy + z_loss_weight * mean(logsumexp(logits)**2)."""
  logits32 = jnp.asarray(logits, dtype=jnp.float32)
  targets_i = jnp.asarray(targets, dtype=jnp.int32)
  m = jnp.max(logits32, axis=-1, keepdims=True)
  shifted = logits32 - m
  lse_shifted = jnp.log(jnp.sum(jnp.exp(shifted), axis=-1))
  target_shifted = jnp.take_along_axis(shifted, targets_i[..., None], axis=-1)[
      ..., 0
  ]
  lse = m[..., 0] + lse_shifted
  return jnp.mean(
      (lse_shifted - target_shifted) + z_loss_weight * jnp.square(lse)
  )


def softcap_logits(logits: jax.typing.ArrayLike, cap: float) -> jax.Array:
  """Returns cap * jnp.tanh(logits / cap); reject nonpositive cap."""
  if cap <= 0.0:
    raise ValueError(f'cap must be positive, got {cap}')
  return cap * jnp.tanh(jnp.asarray(logits) / cap)


_TRACE_KEYS = (
    'loss',
    'act_rms',
    'max_attn_logit',
    'pre_clip_grad_norm',
    'update_ratio',
)


def diagnose_run_trace(
    trace: Mapping[str, Sequence[float]],
) -> tuple[int, str]:
  """Returns (step, tag) for the earliest failing step, or (-1, 'healthy')."""
  missing = [k for k in _TRACE_KEYS if k not in trace]
  if missing:
    raise ValueError(f'Missing trace keys: {missing}')
  lengths = {len(trace[k]) for k in _TRACE_KEYS}
  if len(lengths) != 1:
    raise ValueError('All trace series must have equal length')
  n_steps = lengths.pop()
  loss = trace['loss']
  act_rms = trace['act_rms']
  max_attn_logit = trace['max_attn_logit']
  grad_norm = trace['pre_clip_grad_norm']
  update_ratio = trace['update_ratio']

  for t in range(n_steps):
    loss_t = float(loss[t])
    act_rms_t = float(act_rms[t])
    max_logit_t = float(max_attn_logit[t])
    gnorm_t = float(grad_norm[t])
    ratio_t = float(update_ratio[t])
    if t == 0 and (
        not math.isfinite(loss_t)
        or not math.isfinite(act_rms_t)
        or act_rms_t > 100.0
    ):
      return 0, 'step0_overflow'
    if ratio_t > 1e-1:
      return t, 'lr_too_high'
    if ratio_t < 1e-6 and gnorm_t > 0.0:
      return t, 'bf16_swamping'
    if max_logit_t > 30.0:
      return t, 'logit_drift'
    if t >= 10:
      window = [float(grad_norm[i]) for i in range(t - 10, t)]
      if gnorm_t > 20.0 * float(np.median(window)):
        return t, 'grad_spike'
    if not all(
        math.isfinite(v)
        for v in (loss_t, act_rms_t, max_logit_t, gnorm_t, ratio_t)
    ):
      return t, 'nonfinite'
  return -1, 'healthy'


def bf16_swamping_demo(
    lr: float = 1e-4, steps: int = 100
) -> tuple[jax.Array, jax.Array]:
  """Runs GD on (w - 2)^2 from w = 1.0 in bfloat16 and in float32."""

  def run(dtype: jax.typing.DTypeLike) -> jax.Array:
    w0 = jnp.array(1.0, dtype=dtype)
    lr_d = jnp.array(lr, dtype=dtype)
    two = jnp.array(2.0, dtype=dtype)

    def body(_, w: jax.Array) -> jax.Array:
      grad = two * (w - two)
      return (w - lr_d * grad).astype(dtype)

    return jax.lax.fori_loop(0, steps, body, w0)

  return run(jnp.bfloat16), run(jnp.float32)


# 5.4: Global-norm clipping, warmup and the minimal fix.
def clip_by_global_norm(
    grads: Any, max_norm: float, eps: float = 1e-12
) -> tuple[Any, jax.Array, jax.Array]:
  """Clips gradients by global L2 norm, preserving each leaf's dtype."""
  if max_norm <= 0.0:
    raise ValueError(f'max_norm must be positive, got {max_norm}')
  pre_clip_norm = global_l2_norm(grads)
  was_clipped = pre_clip_norm > max_norm
  scale = jnp.minimum(1.0, max_norm / (pre_clip_norm + eps))
  clipped = jax.tree_util.tree_map(lambda g: g * scale.astype(g.dtype), grads)
  return clipped, pre_clip_norm, was_clipped


def warmup_cosine_lr(
    step: jax.typing.ArrayLike,
    peak_lr: float,
    warmup_steps: int,
    total_steps: int,
    min_lr: float = 0.0,
) -> jax.Array:
  """Pure, jit-safe linear warmup then cosine decay schedule."""
  s = jnp.asarray(step, dtype=jnp.float32)
  w = jnp.asarray(warmup_steps, dtype=jnp.float32)
  t = jnp.asarray(total_steps, dtype=jnp.float32)
  warmup_val = peak_lr * jnp.clip(s / jnp.maximum(w, 1.0), 0.0, 1.0)
  progress = jnp.clip((s - w) / jnp.maximum(t - w, 1.0), 0.0, 1.0)
  cosine_val = min_lr + 0.5 * (peak_lr - min_lr) * (
      1.0 + jnp.cos(jnp.pi * progress)
  )
  in_warmup = (w > 0.0) & (s < w)
  return jnp.where(in_warmup, warmup_val, cosine_val)


def stabilized_train_step(
    state: TrainState,
    batch: Any,
    loss_fn: Callable[[Any, Any], tuple[jax.Array, Mapping[str, jax.Array]]],
    tx: optax.GradientTransformation,
    max_norm: float = 1.0,
) -> tuple[TrainState, dict[str, jax.Array]]:
  """Runs value_and_grad(has_aux=True), clips globally, and updates state."""
  (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(
      state.params, batch
  )
  clipped_grads, pre_clip_norm, was_clipped = clip_by_global_norm(
      grads, max_norm
  )
  updates, new_opt_state = tx.update(
      clipped_grads, state.opt_state, state.params
  )
  new_params = optax.apply_updates(state.params, updates)
  ratio_leaves = jax.tree_util.tree_leaves(
      update_weight_ratios(updates, state.params)
  )
  if ratio_leaves:
    median_update_ratio = jnp.median(jnp.stack(ratio_leaves))
  else:
    median_update_ratio = jnp.array(0.0, dtype=jnp.float32)
  new_state = TrainState(
      params=new_params,
      opt_state=new_opt_state,
      step=state.step + 1,
      key=state.key,
  )
  metrics: dict[str, jax.Array] = dict(aux)
  metrics.update({
      'loss': loss,
      'pre_clip_norm': pre_clip_norm,
      'was_clipped': was_clipped,
      'median_update_ratio': median_update_ratio,
  })
  return new_state, metrics


def ablate_minimal_fix(
    config: Mapping[str, Any] | None = None,
) -> dict[str, tuple[int, str]]:
  """Reruns the rescued toy setup with each stabilizer disabled in turn."""
  cfg = dict(config) if config is not None else {}
  peak_lr = float(cfg.get('peak_lr', 3e-4))
  broken_lr = float(cfg.get('broken_lr', 3e-2))
  min_lr = float(cfg.get('min_lr', 3e-5))
  warmup_steps = int(cfg.get('warmup_steps', 40))
  total_steps = int(cfg.get('total_steps', 80))
  max_norm = float(cfg.get('max_norm', 1.0))
  d_model = int(cfg.get('d_model', 32))
  vocab_size = int(cfg.get('vocab_size', 16))
  batch_size = int(cfg.get('batch_size', 8))
  seed = int(cfg.get('seed', 0))

  key = jax.random.key(seed)
  k1, k2, k3, kx, ky, kloop = jax.random.split(key, 6)
  init_params = {
      'w1': init_linear(k1, d_model, d_model, 'fixed', std=0.02),
      'w2': init_linear(k2, d_model, d_model, 'fixed', std=0.02),
      'w_out': init_linear(k3, d_model, vocab_size, 'fixed', std=0.02),
  }
  x = jax.random.normal(kx, (batch_size, d_model), dtype=jnp.float32)
  y = jax.random.randint(ky, (batch_size,), 0, vocab_size)

  def loss_fn(params: dict[str, jax.Array], batch):
    bx, by = batch
    h = jnp.tanh(bx @ params['w1'])
    h = jnp.tanh(h @ params['w2'])
    logits = h @ params['w_out']
    aux = {
        'act_rms': tensor_rms(h),
        'max_attn_logit': jnp.max(jnp.abs(logits)),
    }
    return cross_entropy_with_z_loss(logits, by, z_loss_weight=0.0), aux

  def run_variant(lr: float, warm: int, clip_norm: float) -> tuple[int, str]:
    def schedule(step: Any) -> jax.Array:
      return warmup_cosine_lr(step + 1, lr, warm, total_steps, min_lr=min_lr)

    tx = optax.adamw(learning_rate=schedule, b1=0.9, b2=0.95, weight_decay=0.0)
    state = TrainState(
        params=init_params,
        opt_state=tx.init(init_params),
        step=jnp.array(0, dtype=jnp.int32),
        key=kloop,
    )

    def scan_body(st: TrainState, _):
      return stabilized_train_step(st, (x, y), loss_fn, tx, max_norm=clip_norm)

    _, hist = jax.lax.scan(scan_body, state, None, length=total_steps)
    trace = {
        'loss': np.asarray(hist['loss'], dtype=np.float32).tolist(),
        'act_rms': np.asarray(hist['act_rms'], dtype=np.float32).tolist(),
        'max_attn_logit': np.asarray(
            hist['max_attn_logit'], dtype=np.float32
        ).tolist(),
        'pre_clip_grad_norm': np.asarray(
            hist['pre_clip_norm'], dtype=np.float32
        ).tolist(),
        'update_ratio': np.asarray(
            hist['median_update_ratio'], dtype=np.float32
        ).tolist(),
    }
    return diagnose_run_trace(trace)

  variants = {
      'full_fix': (peak_lr, warmup_steps, max_norm),
      'no_lr_fix': (broken_lr, warmup_steps, max_norm),
      'no_warmup': (peak_lr, 0, max_norm),
      'no_clip': (peak_lr, warmup_steps, 1e9),
  }
  return {name: run_variant(*args) for name, args in variants.items()}
