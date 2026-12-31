"""Lecture 4: reference solutions for custom VJPs and FLOP/memory auditing."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.special

BlockParams = dict[str, jax.Array]
Params = dict[str, Any]


# ---------------------------------------------------------------------------
# Provided from Lectures 2 & 3 (ready to use so this lab runs standalone).
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TransformerConfig:
  """Structural hyperparameters for a bias-free GPT-2-style decoder."""

  vocab_size: int
  max_seq_len: int
  n_layers: int
  d_model: int
  n_heads: int
  d_ff: int
  tie_weights: bool = True
  eps: float = 1e-5


def _init_block(key: jax.Array, cfg: TransformerConfig) -> BlockParams:
  k_q, k_k, k_v, k_o, k_up, k_dn = jax.random.split(key, 6)
  d, f = cfg.d_model, cfg.d_ff
  s_d = 0.02
  s_res = 0.02 / math.sqrt(2.0 * cfg.n_layers)
  return {
      'ln1_g': jnp.ones((d,), dtype=jnp.float32),
      'ln1_b': jnp.zeros((d,), dtype=jnp.float32),
      'wq': jax.random.normal(k_q, (d, d), dtype=jnp.float32) * s_d,
      'wk': jax.random.normal(k_k, (d, d), dtype=jnp.float32) * s_d,
      'wv': jax.random.normal(k_v, (d, d), dtype=jnp.float32) * s_d,
      'wo': jax.random.normal(k_o, (d, d), dtype=jnp.float32) * s_res,
      'ln2_g': jnp.ones((d,), dtype=jnp.float32),
      'ln2_b': jnp.zeros((d,), dtype=jnp.float32),
      'w_up': jax.random.normal(k_up, (d, f), dtype=jnp.float32) * s_d,
      'w_down': jax.random.normal(k_dn, (f, d), dtype=jnp.float32) * s_res,
  }


def init_params(key: jax.Array, cfg: TransformerConfig) -> Params:
  """Initializes Lecture 2 Transformer parameters with stacked blocks."""
  if cfg.d_model % cfg.n_heads != 0:
    raise ValueError('d_model must be divisible by n_heads')
  k_te, k_pe, k_blk, k_head = jax.random.split(key, 4)
  v, s, d, n_layers = cfg.vocab_size, cfg.max_seq_len, cfg.d_model, cfg.n_layers
  blocks = jax.vmap(lambda k: _init_block(k, cfg))(
      jax.random.split(k_blk, n_layers)
  )
  params: Params = {
      'wte': jax.random.normal(k_te, (v, d), dtype=jnp.float32) * 0.02,
      'wpe': jax.random.normal(k_pe, (s, d), dtype=jnp.float32) * 0.02,
      'blocks': blocks,
      'ln_f_g': jnp.ones((d,), dtype=jnp.float32),
      'ln_f_b': jnp.zeros((d,), dtype=jnp.float32),
  }
  if not cfg.tie_weights:
    params['lm_head'] = (
        jax.random.normal(k_head, (d, v), dtype=jnp.float32) * 0.02
    )
  return params


def causal_mask(seq_len: int) -> jax.Array:
  """Returns a (seq_len, seq_len) lower-triangular boolean mask."""
  return jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))


def reference_layer_norm(
    x: jax.Array, gamma: jax.Array, beta: jax.Array, eps: float = 1e-5
) -> jax.Array:
  """Standard-JAX LayerNorm reference from Lecture 2."""
  mean = jnp.mean(x, axis=-1, keepdims=True)
  var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
  return gamma * (x - mean) * jax.lax.rsqrt(var + eps) + beta


def reference_transformer_block(
    bp: BlockParams, x: jax.Array, n_heads: int, eps: float, mask: jax.Array
) -> jax.Array:
  """Standard-JAX pre-norm Transformer block reference from Lecture 2."""
  t, d = x.shape
  d_h = d // n_heads
  split = lambda u: u.reshape(t, n_heads, d_h).transpose(1, 0, 2)
  h = reference_layer_norm(x, bp['ln1_g'], bp['ln1_b'], eps)
  q, k, v = split(h @ bp['wq']), split(h @ bp['wk']), split(h @ bp['wv'])
  scores = jnp.einsum('htd,hsd->hts', q, k) / math.sqrt(d_h)
  probs = jax.nn.softmax(jnp.where(mask[None], scores, -jnp.inf), axis=-1)
  ctx = jnp.einsum('hts,hsd->htd', probs, v).transpose(1, 0, 2).reshape(t, d)
  x = x + ctx @ bp['wo']
  h2 = reference_layer_norm(x, bp['ln2_g'], bp['ln2_b'], eps)
  return x + jax.nn.gelu(h2 @ bp['w_up'], approximate=False) @ bp['w_down']


def reference_loss_fn(
    params: Params, x: jax.Array, y: jax.Array, cfg: TransformerConfig
) -> jax.Array:
  """Standard-JAX next-token cross-entropy loss reference from Lecture 3."""

  def forward_one(seq_ids: jax.Array) -> jax.Array:
    t = seq_ids.shape[0]
    h = params['wte'][seq_ids] + params['wpe'][jnp.arange(t)]
    mask = causal_mask(t)
    h, _ = jax.lax.scan(
        lambda c, bp: (
            reference_transformer_block(bp, c, cfg.n_heads, cfg.eps, mask),
            None,
        ),
        h,
        params['blocks'],
    )
    h = reference_layer_norm(h, params['ln_f_g'], params['ln_f_b'], cfg.eps)
    return h @ (params['wte'].T if cfg.tie_weights else params['lm_head'])

  logits = jax.vmap(forward_one)(x)
  log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
  nll = -jnp.take_along_axis(log_probs, y[..., None], axis=-1)[..., 0]
  return jnp.mean(nll)


# ---------------------------------------------------------------------------
# 4.1: custom_vjp for matmul, embedding and fused softmax cross-entropy.
# ---------------------------------------------------------------------------
@jax.custom_vjp
def my_matmul(x: jax.Array, w: jax.Array) -> jax.Array:
  """Computes x @ w with a custom VJP supporting arbitrary leading dims on x."""
  return x @ w


def _my_matmul_fwd(
    x: jax.Array, w: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
  return x @ w, (x, w)


def _my_matmul_bwd(
    res: tuple[jax.Array, jax.Array], dy: jax.Array
) -> tuple[jax.Array, jax.Array]:
  x, w = res
  dx = dy @ w.T
  dw = jnp.einsum('...k,...n->kn', x, dy)
  return dx, dw


my_matmul.defvjp(_my_matmul_fwd, _my_matmul_bwd)


@jax.custom_vjp
def my_embedding(wte: jax.Array, ids: jax.Array) -> jax.Array:
  """Computes wte[ids] with a custom VJP scatter-adding into repeated rows."""
  return wte[ids]


def _my_embedding_fwd(
    wte: jax.Array, ids: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
  return wte[ids], (wte, ids)


def _my_embedding_bwd(
    res: tuple[jax.Array, jax.Array], dy: jax.Array
) -> tuple[jax.Array, None]:
  wte, ids = res
  dwte = jnp.zeros_like(wte).at[ids].add(dy)
  return dwte, None


my_embedding.defvjp(_my_embedding_fwd, _my_embedding_bwd)


def _lse_and_probs(
    logits: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  logits_f32 = logits.astype(jnp.float32)
  m = jnp.max(logits_f32, axis=-1, keepdims=True)
  shifted = logits_f32 - m
  exp_shifted = jnp.exp(shifted)
  denom = jnp.sum(exp_shifted, axis=-1, keepdims=True)
  lse_shifted = jnp.log(denom[..., 0])
  probs = exp_shifted / denom
  return shifted, lse_shifted, probs


@jax.custom_vjp
def fused_softmax_cross_entropy(
    logits: jax.Array, targets: jax.Array
) -> jax.Array:
  """Computes mean lse(z) - z_y in float32 with a fused custom VJP."""
  logits_f32, lse, _ = _lse_and_probs(logits)
  target_logits = jnp.take_along_axis(
      logits_f32, targets[..., None], axis=-1
  )[..., 0]
  return jnp.mean(lse - target_logits)


def _fused_ce_fwd(
    logits: jax.Array, targets: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
  logits_f32, lse, probs = _lse_and_probs(logits)
  target_logits = jnp.take_along_axis(
      logits_f32, targets[..., None], axis=-1
  )[..., 0]
  loss = jnp.mean(lse - target_logits)
  return loss, (probs, targets, jnp.zeros((), dtype=logits.dtype))


def _fused_ce_bwd(
    res: tuple[jax.Array, jax.Array, jax.Array], g: jax.Array
) -> tuple[jax.Array, None]:
  probs, targets, dtype_anchor = res
  n_tokens = targets.size
  one_hot = jax.nn.one_hot(targets, probs.shape[-1], dtype=probs.dtype)
  dlogits = (g.astype(probs.dtype) / n_tokens) * (probs - one_hot)
  return dlogits.astype(dtype_anchor.dtype), None


fused_softmax_cross_entropy.defvjp(_fused_ce_fwd, _fused_ce_bwd)


@jax.custom_vjp
def masked_fused_cross_entropy(
    logits: jax.Array, targets: jax.Array, mask: jax.Array
) -> jax.Array:
  """Masked fused softmax cross-entropy with zero cotangent on masked tokens."""
  logits_f32, lse, _ = _lse_and_probs(logits)
  target_logits = jnp.take_along_axis(
      logits_f32, targets[..., None], axis=-1
  )[..., 0]
  w = mask.astype(jnp.float32)
  return jnp.sum((lse - target_logits) * w) / jnp.maximum(jnp.sum(w), 1.0)


def _masked_fused_ce_fwd(
    logits: jax.Array, targets: jax.Array, mask: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
  logits_f32, lse, probs = _lse_and_probs(logits)
  target_logits = jnp.take_along_axis(
      logits_f32, targets[..., None], axis=-1
  )[..., 0]
  w = mask.astype(jnp.float32)
  loss = jnp.sum((lse - target_logits) * w) / jnp.maximum(jnp.sum(w), 1.0)
  return loss, (probs, targets, w, jnp.zeros((), dtype=logits.dtype))


def _masked_fused_ce_bwd(
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array], g: jax.Array
) -> tuple[jax.Array, None, None]:
  probs, targets, w, dtype_anchor = res
  denom = jnp.maximum(jnp.sum(w), 1.0)
  one_hot = jax.nn.one_hot(targets, probs.shape[-1], dtype=probs.dtype)
  dlogits = (g.astype(probs.dtype) / denom) * (probs - one_hot) * w[..., None]
  return dlogits.astype(dtype_anchor.dtype), None, None


masked_fused_cross_entropy.defvjp(_masked_fused_ce_fwd, _masked_fused_ce_bwd)


# ---------------------------------------------------------------------------
# 4.2: custom_vjp for softmax, LayerNorm and exact GELU.
# ---------------------------------------------------------------------------
@jax.custom_vjp
def my_softmax(s: jax.Array) -> jax.Array:
  """Stable softmax along axis=-1 with custom VJP saving only p."""
  m = jnp.max(s, axis=-1, keepdims=True)
  shifted = jnp.exp(s - m)
  return shifted / jnp.sum(shifted, axis=-1, keepdims=True)


def _my_softmax_fwd(s: jax.Array) -> tuple[jax.Array, jax.Array]:
  m = jnp.max(s, axis=-1, keepdims=True)
  shifted = jnp.exp(s - m)
  p = shifted / jnp.sum(shifted, axis=-1, keepdims=True)
  return p, p


def _my_softmax_bwd(p: jax.Array, dp: jax.Array) -> tuple[jax.Array]:
  dot = jnp.sum(p * dp, axis=-1, keepdims=True)
  return (p * (dp - dot),)


my_softmax.defvjp(_my_softmax_fwd, _my_softmax_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def my_layer_norm(
    x: jax.Array, gamma: jax.Array, beta: jax.Array, eps: float = 1e-5
) -> jax.Array:
  """LayerNorm with a hand-derived three-term pullback."""
  mean = jnp.mean(x, axis=-1, keepdims=True)
  var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
  r = jax.lax.rsqrt(var + eps)
  return gamma * (x - mean) * r + beta


def _my_layer_norm_fwd(
    x: jax.Array, gamma: jax.Array, beta: jax.Array, eps: float
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
  mean = jnp.mean(x, axis=-1, keepdims=True)
  var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
  r = jax.lax.rsqrt(var + eps)
  x_hat = (x - mean) * r
  return gamma * x_hat + beta, (x_hat, r, gamma)


def _my_layer_norm_bwd(
    eps: float,
    res: tuple[jax.Array, jax.Array, jax.Array],
    dy: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  del eps
  x_hat, r, gamma = res
  axes = tuple(range(dy.ndim - 1))
  dbeta = jnp.sum(dy, axis=axes)
  dgamma = jnp.sum(dy * x_hat, axis=axes)
  dx_hat = dy * gamma
  m1 = jnp.mean(dx_hat, axis=-1, keepdims=True)
  m2 = jnp.mean(dx_hat * x_hat, axis=-1, keepdims=True)
  dx = r * (dx_hat - m1 - x_hat * m2)
  return dx, dgamma, dbeta


my_layer_norm.defvjp(_my_layer_norm_fwd, _my_layer_norm_bwd)


@jax.custom_vjp
def my_gelu(x: jax.Array) -> jax.Array:
  """Exact GELU 0.5 * x * (1 + erf(x / sqrt(2))) with a custom VJP saving x."""
  cdf = 0.5 * (1.0 + jax.scipy.special.erf(x / math.sqrt(2.0)))
  return x * cdf


def _my_gelu_fwd(x: jax.Array) -> tuple[jax.Array, jax.Array]:
  cdf = 0.5 * (1.0 + jax.scipy.special.erf(x / math.sqrt(2.0)))
  return x * cdf, x


def _my_gelu_bwd(x: jax.Array, dy: jax.Array) -> tuple[jax.Array]:
  cdf = 0.5 * (1.0 + jax.scipy.special.erf(x / math.sqrt(2.0)))
  pdf = jnp.exp(-0.5 * jnp.square(x)) / math.sqrt(2.0 * math.pi)
  return (dy * (cdf + x * pdf),)


my_gelu.defvjp(_my_gelu_fwd, _my_gelu_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def my_rmsnorm(
    x: jax.Array, gamma: jax.Array, eps: float = 1e-6
) -> jax.Array:
  """RMSNorm with a custom VJP and no mean-centering term or beta."""
  r = jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + eps)
  return gamma * x * r


def _my_rmsnorm_fwd(
    x: jax.Array, gamma: jax.Array, eps: float
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
  r = jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + eps)
  x_hat = x * r
  return gamma * x_hat, (x_hat, r, gamma)


def _my_rmsnorm_bwd(
    eps: float,
    res: tuple[jax.Array, jax.Array, jax.Array],
    dy: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  del eps
  x_hat, r, gamma = res
  axes = tuple(range(dy.ndim - 1))
  dgamma = jnp.sum(dy * x_hat, axis=axes)
  dx_hat = dy * gamma
  m2 = jnp.mean(dx_hat * x_hat, axis=-1, keepdims=True)
  dx = r * (dx_hat - x_hat * m2)
  return dx, dgamma


my_rmsnorm.defvjp(_my_rmsnorm_fwd, _my_rmsnorm_bwd)


# ---------------------------------------------------------------------------
# 4.3: Causal attention and full Transformer-block custom_vjp.
# ---------------------------------------------------------------------------
@jax.custom_vjp
def causal_sdpa(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
  """Causal scaled dot-product attention on (H, T, d_h) with custom VJP."""
  t, d_h = q.shape[-2], q.shape[-1]
  scale = 1.0 / jnp.sqrt(jnp.asarray(d_h, dtype=q.dtype))
  mask = jnp.tril(jnp.ones((t, t), dtype=jnp.bool_))
  s = jnp.einsum('htd,hsd->hts', q, k) * scale
  p = jax.nn.softmax(jnp.where(mask[None], s, -jnp.inf), axis=-1)
  return jnp.einsum('hts,hsd->htd', p, v)


def _causal_sdpa_fwd(
    q: jax.Array, k: jax.Array, v: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
  t, d_h = q.shape[-2], q.shape[-1]
  scale = 1.0 / jnp.sqrt(jnp.asarray(d_h, dtype=q.dtype))
  mask = jnp.tril(jnp.ones((t, t), dtype=jnp.bool_))
  s = jnp.einsum('htd,hsd->hts', q, k) * scale
  p = jax.nn.softmax(jnp.where(mask[None], s, -jnp.inf), axis=-1)
  o = jnp.einsum('hts,hsd->htd', p, v)
  return o, (q, k, v, p)


def _causal_sdpa_bwd(
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array], do: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
  q, k, v, p = res
  scale = 1.0 / jnp.sqrt(jnp.asarray(q.shape[-1], dtype=q.dtype))
  dv = jnp.einsum('hts,htd->hsd', p, do)
  dp = jnp.einsum('htd,hsd->hts', do, v)
  row_dot = jnp.sum(p * dp, axis=-1, keepdims=True)
  ds = p * (dp - row_dot)
  dq = jnp.einsum('hts,hsd->htd', ds, k) * scale
  dk = jnp.einsum('hts,htd->hsd', ds, q) * scale
  return dq, dk, dv


causal_sdpa.defvjp(_causal_sdpa_fwd, _causal_sdpa_bwd)


def manual_transformer_block(
    block_params: BlockParams, x: jax.Array, n_heads: int, eps: float
) -> jax.Array:
  """Pre-norm block built exclusively from the custom-VJP primitives above."""
  t, d = x.shape
  if n_heads <= 0 or d % n_heads != 0:
    raise ValueError(f'd_model ({d}) must be divisible by n_heads ({n_heads})')
  d_h = d // n_heads

  def split_heads(u: jax.Array) -> jax.Array:
    return u.reshape(t, n_heads, d_h).transpose(1, 0, 2)

  h = my_layer_norm(x, block_params['ln1_g'], block_params['ln1_b'], eps)
  q = split_heads(my_matmul(h, block_params['wq']))
  k = split_heads(my_matmul(h, block_params['wk']))
  v = split_heads(my_matmul(h, block_params['wv']))
  ctx = causal_sdpa(q, k, v).transpose(1, 0, 2).reshape(t, d)
  x = x + my_matmul(ctx, block_params['wo'])

  h2 = my_layer_norm(x, block_params['ln2_g'], block_params['ln2_b'], eps)
  up = my_gelu(my_matmul(h2, block_params['w_up']))
  return x + my_matmul(up, block_params['w_down'])


def manual_loss_fn(
    params: Params, x: jax.Array, y: jax.Array, cfg: TransformerConfig
) -> jax.Array:
  """Full batched LM loss via lax.scan over manual_transformer_block."""

  def forward_one(seq_ids: jax.Array) -> jax.Array:
    t = seq_ids.shape[0]
    h = my_embedding(params['wte'], seq_ids) + my_embedding(
        params['wpe'], jnp.arange(t)
    )

    def body(carry: jax.Array, bp: BlockParams) -> tuple[jax.Array, None]:
      return manual_transformer_block(bp, carry, cfg.n_heads, cfg.eps), None

    h, _ = jax.lax.scan(body, h, params['blocks'])
    h = my_layer_norm(h, params['ln_f_g'], params['ln_f_b'], cfg.eps)
    out_w = params['wte'].T if cfg.tie_weights else params['lm_head']
    return my_matmul(h, out_w)

  logits = jax.vmap(forward_one)(x)
  return fused_softmax_cross_entropy(logits, y)


def verify_flash_rowdot_identity(
    p: jax.Array, dp: jax.Array, o: jax.Array, do: jax.Array
) -> float:
  """Returns max |sum(p * dp, axis=-1) - sum(o * do, axis=-1)|."""
  lhs = jnp.sum(p * dp, axis=-1)
  rhs = jnp.sum(o * do, axis=-1)
  return float(jnp.max(jnp.abs(lhs - rhs)))


# ---------------------------------------------------------------------------
# 4.4: Predicted vs. measured FLOPs and activation bytes.
# ---------------------------------------------------------------------------
def activation_bytes(
    cfg: TransformerConfig,
    batch_size: int,
    seq_len: int,
    bytes_per_elem: int = 2,
    logits_bytes_per_elem: int = 2,
) -> dict[str, int]:
  """Returns {'linear_blocks', 'attn_probs', 'norm_stats', 'logits_probs', 'total'}."""
  if min(batch_size, seq_len, bytes_per_elem, logits_bytes_per_elem) <= 0:
    raise ValueError('Sizes and byte widths must be positive')
  b, bl = bytes_per_elem, logits_bytes_per_elem
  bs, t = batch_size, seq_len
  n_layers, d, h, f, v = (
      cfg.n_layers,
      cfg.d_model,
      cfg.n_heads,
      cfg.d_ff,
      cfg.vocab_size,
  )
  linear_blocks = b * bs * t * n_layers * (6 * d + 2 * f)
  attn_probs = b * bs * h * t * t * n_layers
  norm_stats = b * 2 * bs * t * n_layers
  logits_probs = bl * bs * t * v
  return {
      'linear_blocks': linear_blocks,
      'attn_probs': attn_probs,
      'norm_stats': norm_stats,
      'logits_probs': logits_probs,
      'total': linear_blocks + attn_probs + norm_stats + logits_probs,
  }


def training_step_flops(
    cfg: TransformerConfig, batch_size: int, seq_len: int
) -> dict[str, int]:
  """Returns {'fwd', 'bwd', 'total', 'linear', 'attention', 'unembed'} FLOPs."""
  if batch_size <= 0 or seq_len <= 0:
    raise ValueError('batch_size and seq_len must be positive')
  n_layers, d, f, v = cfg.n_layers, cfg.d_model, cfg.d_ff, cfg.vocab_size
  linear_fwd = n_layers * batch_size * seq_len * (8 * d * d + 4 * d * f)
  attn_fwd = 4 * n_layers * batch_size * seq_len * seq_len * d
  unembed_fwd = 2 * batch_size * seq_len * d * v
  fwd = linear_fwd + attn_fwd + unembed_fwd
  return {
      'fwd': fwd,
      'bwd': 2 * fwd,
      'total': 3 * fwd,
      'linear': 3 * linear_fwd,
      'attention': 3 * attn_fwd,
      'unembed': 3 * unembed_fwd,
  }


def inspect_compiled_step(
    step_fn: Callable[..., Any], state: Any, x: jax.Array, y: jax.Array
) -> dict[str, int | float]:
  """Lowers and compiles step_fn, returning flops, temp/arg/output bytes."""
  jitted = step_fn if hasattr(step_fn, 'lower') else jax.jit(step_fn)
  compiled = jitted.lower(state, x, y).compile()

  try:
    cost = compiled.cost_analysis()
  except NotImplementedError:
    cost = None
  if isinstance(cost, list):
    cost = cost[0] if cost else None
  flops = float(cost.get('flops', 0.0)) if isinstance(cost, dict) else 0.0

  try:
    mem = compiled.memory_analysis()
  except NotImplementedError:
    mem = None
  if isinstance(mem, list):
    mem = mem[0] if mem else None
  if mem is None:
    temp_bytes = arg_bytes = output_bytes = 0
  else:
    temp_bytes = int(getattr(mem, 'temp_size_in_bytes', 0))
    arg_bytes = int(getattr(mem, 'argument_size_in_bytes', 0))
    output_bytes = int(getattr(mem, 'output_size_in_bytes', 0))

  return {
      'flops': flops,
      'temp_bytes': temp_bytes,
      'arg_bytes': arg_bytes,
      'output_bytes': output_bytes,
  }


def format_audit_table(
    predicted: Mapping[str, float | int], measured: Mapping[str, float | int]
) -> str:
  """Formats a Markdown table of predicted, measured, and measured / predicted."""
  lines = [
      '| Quantity | Predicted | Measured | Ratio |',
      '| --- | ---: | ---: | ---: |',
  ]
  keys = list(predicted.keys()) + [k for k in measured if k not in predicted]
  for key in keys:
    pred = predicted.get(key)
    meas = measured.get(key)
    pred_str = 'n/a' if pred is None else f'{pred:,.3f}' if isinstance(pred, float) else f'{pred:,}'
    meas_str = 'n/a' if meas is None else f'{meas:,.3f}' if isinstance(meas, float) else f'{meas:,}'
    if pred is not None and meas is not None and pred != 0:
      ratio_str = f'{meas / pred:.3f}'
    else:
      ratio_str = 'n/a'
    lines.append(f'| {key} | {pred_str} | {meas_str} | {ratio_str} |')
  return '\n'.join(lines)
