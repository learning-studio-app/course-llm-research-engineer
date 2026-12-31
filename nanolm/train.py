"""Training loop, shifted-CE + z-loss, AdamW, multi-seed eval, and checkpoints."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
import pathlib
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .model import MATRIX_KEYS, NanoLMConfig, forward, init_params
from .tokenizer import BPETokenizer


@dataclass(frozen=True)
class TrainConfig:
  """Hyperparameters for NanoLM pure-JAX training."""

  learning_rate: float = 3e-3
  min_lr_ratio: float = 0.1
  weight_decay: float = 0.01
  beta1: float = 0.9
  beta2: float = 0.95
  eps: float = 1e-8
  grad_clip: float = 1.0
  z_loss_weight: float = 1e-4
  warmup_steps: int = 10
  total_steps: int = 120
  batch_size: int = 8
  seq_len: int = 32


class TrainState(NamedTuple):
  """Immutable pure-JAX optimizer and parameter state."""

  step: jax.Array
  params: dict[str, Any]
  m: dict[str, Any]
  v: dict[str, Any]


def shifted_ce_and_z_loss(
    logits: jax.Array,
    targets: jax.Array,
    z_loss_weight: float = 1e-4,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Computes shift-invariant cross-entropy and unshifted log-Z^2 z-loss.

  Target log-probabilities are gathered from shifted logits (z - max(z)) so
  large constant shifts (e.g. +1e6) do not lose precision in fp32, while z-loss
  penalizes the true unshifted logsumexp(z)^2.

  Args:
    logits: Array of shape (..., vocab_size).
    targets: Integer array of shape (...).
    z_loss_weight: Coefficient for the auxiliary z-loss penalty.

  Returns:
    Tuple of (total_loss, ce_loss, z_loss), each a scalar float32 array.
  """
  logits32 = logits.astype(jnp.float32)
  max_logit = jnp.max(logits32, axis=-1, keepdims=True)
  shifted = logits32 - max_logit
  lse_shifted = jax.scipy.special.logsumexp(shifted, axis=-1)
  target_shifted = jnp.take_along_axis(
      shifted, targets[..., None], axis=-1
  )[..., 0]
  ce_loss = jnp.mean(lse_shifted - target_shifted)
  lse_raw = max_logit[..., 0] + lse_shifted
  z_loss = jnp.asarray(z_loss_weight, dtype=jnp.float32) * jnp.mean(
      lse_raw * lse_raw
  )
  return ce_loss + z_loss, ce_loss, z_loss


def _decay_mask(params: dict[str, Any]) -> dict[str, Any]:
  """Builds a pytree mask matching params: True only for linear weight matrices."""
  mask: dict[str, Any] = {}
  for k, v in params.items():
    if k == 'blocks' and isinstance(v, dict):
      mask[k] = {bk: (bk in MATRIX_KEYS) for bk in v}
    elif k == 'lm_head':
      mask[k] = True
    else:
      mask[k] = False
  return mask


def _lr_schedule(step: jax.Array, cfg: TrainConfig) -> jax.Array:
  """Linear warmup followed by cosine decay down to min_lr_ratio * lr."""
  step_f = step.astype(jnp.float32)
  warmup = max(1, cfg.warmup_steps)
  total = max(warmup + 1, cfg.total_steps)
  warmup_lr = cfg.learning_rate * (step_f + 1.0) / float(warmup)
  progress = jnp.clip((step_f - warmup) / float(total - warmup), 0.0, 1.0)
  cosine = 0.5 * (1.0 + jnp.cos(jnp.pi * progress))
  decay_lr = cfg.learning_rate * (
      cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine
  )
  return jnp.where(step_f < warmup, warmup_lr, decay_lr)


def init_train_state(key: jax.Array, model_cfg: NanoLMConfig) -> TrainState:
  """Initializes parameters and zero AdamW moments."""
  params = init_params(key, model_cfg)
  zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
  return TrainState(
      step=jnp.asarray(0, dtype=jnp.int32),
      params=params,
      m=zeros,
      v=zeros,
  )


def make_train_step(model_cfg: NanoLMConfig, train_cfg: TrainConfig):
  """Creates a jitted pure-JAX training step with AdamW and grad clipping."""

  @jax.jit
  def train_step(
      state: TrainState, x: jax.Array, y: jax.Array
  ) -> tuple[TrainState, dict[str, jax.Array]]:
    def loss_fn(params):
      logits = forward(params, x, model_cfg)
      total, ce, z = shifted_ce_and_z_loss(
          logits, y, z_loss_weight=train_cfg.z_loss_weight
      )
      return total, (ce, z)

    (total_loss, (ce_loss, z_loss)), grads = jax.value_and_grad(
        loss_fn, has_aux=True
    )(state.params)

    grad_sq_norm = sum(
        jnp.sum(g.astype(jnp.float32) ** 2)
        for g in jax.tree_util.tree_leaves(grads)
    )
    grad_norm = jnp.sqrt(grad_sq_norm + 1e-12)
    clip_scale = jnp.minimum(1.0, train_cfg.grad_clip / grad_norm)
    grads = jax.tree_util.tree_map(lambda g: g * clip_scale, grads)

    next_step = state.step + 1
    lr = _lr_schedule(state.step, train_cfg)
    mask = _decay_mask(state.params)

    b1 = train_cfg.beta1
    b2 = train_cfg.beta2
    bc1 = 1.0 - b1 ** next_step.astype(jnp.float32)
    bc2 = 1.0 - b2 ** next_step.astype(jnp.float32)

    def update_leaf(p, m_old, v_old, g, apply_decay):
      m_new = b1 * m_old + (1.0 - b1) * g
      v_new = b2 * v_old + (1.0 - b2) * (g * g)
      m_hat = m_new / bc1
      v_hat = v_new / bc2
      step_update = m_hat / (jnp.sqrt(v_hat) + train_cfg.eps)
      if apply_decay:
        p_new = p * (1.0 - lr * train_cfg.weight_decay) - lr * step_update
      else:
        p_new = p - lr * step_update
      return p_new, m_new, v_new

    new_params = jax.tree_util.tree_map(
        lambda p, m_o, v_o, g, d: update_leaf(p, m_o, v_o, g, d)[0],
        state.params,
        state.m,
        state.v,
        grads,
        mask,
    )
    new_m = jax.tree_util.tree_map(
        lambda p, m_o, v_o, g, d: update_leaf(p, m_o, v_o, g, d)[1],
        state.params,
        state.m,
        state.v,
        grads,
        mask,
    )
    new_v = jax.tree_util.tree_map(
        lambda p, m_o, v_o, g, d: update_leaf(p, m_o, v_o, g, d)[2],
        state.params,
        state.m,
        state.v,
        grads,
        mask,
    )

    new_state = TrainState(step=next_step, params=new_params, m=new_m, v=new_v)
    metrics = {
        'loss': total_loss,
        'ce_loss': ce_loss,
        'z_loss': z_loss,
        'grad_norm': grad_norm,
        'lr': lr,
    }
    return new_state, metrics

  return train_step


def sample_batch(
    token_ids: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
) -> tuple[jax.Array, jax.Array]:
  """Samples a random contiguous (x, y) language-modeling batch."""
  max_start = len(token_ids) - seq_len - 1
  if max_start <= 0:
    raise ValueError(
        f'Need at least seq_len + 2 tokens ({seq_len + 2}), got {len(token_ids)}'
    )
  starts = rng.integers(0, max_start + 1, size=(batch_size,))
  offsets = np.arange(seq_len)[None, :]
  x = token_ids[starts[:, None] + offsets]
  y = token_ids[starts[:, None] + offsets + 1]
  return jnp.asarray(x, dtype=jnp.int32), jnp.asarray(y, dtype=jnp.int32)


def eval_loss(
    params: dict[str, Any],
    val_tokens: Sequence[int] | np.ndarray,
    model_cfg: NanoLMConfig,
    seq_len: int = 32,
) -> float:
  """Evaluates exact held-out cross-entropy loss over non-overlapping windows."""
  arr = np.asarray(val_tokens, dtype=np.int32)
  eff_len = min(seq_len, len(arr) - 1, model_cfg.max_seq_len)
  if eff_len <= 0:
    raise ValueError('Validation token sequence must contain at least 2 tokens')
  n_windows = (len(arr) - 1) // eff_len
  xs = np.stack(
      [arr[i * eff_len : (i + 1) * eff_len] for i in range(n_windows)], axis=0
  )
  ys = np.stack(
      [arr[i * eff_len + 1 : (i + 1) * eff_len + 1] for i in range(n_windows)],
      axis=0,
  )
  logits = forward(params, jnp.asarray(xs, dtype=jnp.int32), model_cfg)
  _, ce, _ = shifted_ce_and_z_loss(
      logits, jnp.asarray(ys, dtype=jnp.int32), z_loss_weight=0.0
  )
  return float(ce)


def train_model(
    train_tokens: Sequence[int] | np.ndarray,
    val_tokens: Sequence[int] | np.ndarray,
    model_cfg: NanoLMConfig,
    train_cfg: TrainConfig,
    seed: int = 0,
) -> tuple[TrainState, dict[str, Any]]:
  """Trains NanoLM for train_cfg.total_steps and tracks held-out val loss."""
  train_arr = np.asarray(train_tokens, dtype=np.int32)
  val_arr = np.asarray(val_tokens, dtype=np.int32)
  state = init_train_state(jax.random.key(seed), model_cfg)
  step_fn = make_train_step(model_cfg, train_cfg)
  rng = np.random.default_rng(seed)

  init_val = eval_loss(state.params, val_arr, model_cfg, seq_len=train_cfg.seq_len)
  train_losses: list[float] = []
  for _ in range(train_cfg.total_steps):
    x, y = sample_batch(
        train_arr, train_cfg.batch_size, train_cfg.seq_len, rng
    )
    state, metrics = step_fn(state, x, y)
    loss_val = float(metrics['ce_loss'])
    if not math.isfinite(loss_val):
      raise ValueError(f'Non-finite training loss at step {int(state.step)}')
    train_losses.append(loss_val)

  final_val = eval_loss(
      state.params, val_arr, model_cfg, seq_len=train_cfg.seq_len
  )
  history = {
      'seed': seed,
      'init_val_loss': init_val,
      'final_val_loss': final_val,
      'init_train_loss': train_losses[0] if train_losses else init_val,
      'final_train_loss': train_losses[-1] if train_losses else final_val,
      'train_losses': train_losses,
  }
  return state, history


def multi_seed_train(
    train_tokens: Sequence[int] | np.ndarray,
    val_tokens: Sequence[int] | np.ndarray,
    model_cfg: NanoLMConfig,
    train_cfg: TrainConfig,
    seeds: Sequence[int] = (0, 1),
) -> list[tuple[TrainState, dict[str, Any]]]:
  """Runs train_model across multiple independent seeds."""
  return [
      train_model(train_tokens, val_tokens, model_cfg, train_cfg, seed=s)
      for s in seeds
  ]


def _flatten_named_tree(tree: Any, prefix: str = '') -> dict[str, jax.Array]:
  """Flattens nested dict/NamedTuple pytree into dotted-key array entries."""
  out: dict[str, jax.Array] = {}
  if isinstance(tree, dict):
    for k in sorted(tree):
      sub = f'{prefix}.{k}' if prefix else str(k)
      out.update(_flatten_named_tree(tree[k], sub))
  elif isinstance(tree, TrainState):
    out.update(_flatten_named_tree(tree.step, 'step'))
    out.update(_flatten_named_tree(tree.params, 'params'))
    out.update(_flatten_named_tree(tree.m, 'm'))
    out.update(_flatten_named_tree(tree.v, 'v'))
  else:
    out[prefix] = jnp.asarray(tree)
  return out


def _unflatten_dict(flat: dict[str, jax.Array], root: str) -> dict[str, Any]:
  """Rebuilds a nested dict from dotted keys starting with root."""
  result: dict[str, Any] = {}
  prefix = f'{root}.'
  for key, arr in flat.items():
    if not key.startswith(prefix):
      continue
    parts = key[len(prefix) :].split('.')
    cursor = result
    for p in parts[:-1]:
      cursor = cursor.setdefault(p, {})
    cursor[parts[-1]] = arr
  return result


def _assert_all_finite(flat: dict[str, jax.Array]) -> None:
  for key, arr in flat.items():
    if jnp.issubdtype(arr.dtype, jnp.floating) and not bool(
        jnp.all(jnp.isfinite(arr))
    ):
      raise ValueError(f'Checkpoint leaf {key!r} contains non-finite values')


def save_checkpoint(
    path: str | pathlib.Path,
    state: TrainState,
    model_cfg: NanoLMConfig,
    tokenizer: BPETokenizer | None = None,
) -> pathlib.Path:
  """Serializes TrainState, NanoLMConfig, and optional BPETokenizer to .npz."""
  flat = _flatten_named_tree(state)
  _assert_all_finite(flat)
  arrays: dict[str, np.ndarray] = {}
  dtypes: dict[str, str] = {}
  for key, arr in flat.items():
    dtypes[key] = str(arr.dtype)
    if arr.dtype == jnp.bfloat16:
      arrays[key] = np.asarray(jax.lax.bitcast_convert_type(arr, jnp.uint16))
    else:
      arrays[key] = np.asarray(arr)

  meta = {
      'model_cfg': model_cfg.to_dict(),
      'dtypes': dtypes,
      'tokenizer': tokenizer.to_dict() if tokenizer is not None else None,
  }
  arrays['__meta__'] = np.asarray(json.dumps(meta))
  target = pathlib.Path(path)
  if target.suffix != '.npz':
    target = target.with_suffix('.npz')
  target.parent.mkdir(parents=True, exist_ok=True)
  np.savez(target, allow_pickle=False, **arrays)
  return target


def load_checkpoint(
    path: str | pathlib.Path,
) -> tuple[TrainState, NanoLMConfig, BPETokenizer | None]:
  """Restores TrainState, NanoLMConfig, and optional BPETokenizer from .npz."""
  with np.load(path, allow_pickle=False) as archive:
    meta = json.loads(str(archive['__meta__'].item()))
    dtypes: dict[str, str] = meta['dtypes']
    flat: dict[str, jax.Array] = {}
    for key, dtype_name in dtypes.items():
      raw = archive[key]
      if dtype_name == 'bfloat16':
        arr = jax.lax.bitcast_convert_type(
            jnp.asarray(raw, dtype=jnp.uint16), jnp.bfloat16
        )
      else:
        arr = jnp.asarray(raw, dtype=jnp.dtype(dtype_name))
      flat[key] = arr

  _assert_all_finite(flat)
  state = TrainState(
      step=flat['step'],
      params=_unflatten_dict(flat, 'params'),
      m=_unflatten_dict(flat, 'm'),
      v=_unflatten_dict(flat, 'v'),
  )
  model_cfg = NanoLMConfig.from_dict(meta['model_cfg'])
  tok_data = meta.get('tokenizer')
  tokenizer = BPETokenizer.from_dict(tok_data) if tok_data is not None else None
  return state, model_cfg, tokenizer
