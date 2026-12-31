"""Lecture 4: starter exercises for custom VJPs and FLOP/memory auditing."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp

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
# Replace each stub with a @jax.custom_vjp function and call .defvjp(fwd, bwd).
# ---------------------------------------------------------------------------
def my_matmul(x: jax.Array, w: jax.Array) -> jax.Array:
  """Computes x @ w with a custom VJP supporting arbitrary leading dims on x.

  Save res = (x, w). In bwd, return (dy @ w.T, einsum('...k,...n->kn', x, dy)).
  """
  raise NotImplementedError('my_matmul')


def my_embedding(wte: jax.Array, ids: jax.Array) -> jax.Array:
  """Computes wte[ids] with a custom VJP scatter-adding into repeated rows.

  Return (dwte, None) where dwte = jnp.zeros_like(wte).at[ids].add(dy).
  """
  raise NotImplementedError('my_embedding')


def fused_softmax_cross_entropy(
    logits: jax.Array, targets: jax.Array
) -> jax.Array:
  """Computes mean lse(z) - z_y in float32 with a fused custom VJP.

  Save (probs, targets) and return ((g / N) * (probs - one_hot(targets, V)), None).
  """
  raise NotImplementedError('fused_softmax_cross_entropy')


def masked_fused_cross_entropy(
    logits: jax.Array, targets: jax.Array, mask: jax.Array
) -> jax.Array:
  """Masked fused softmax cross-entropy with zero cotangent on masked tokens."""
  raise NotImplementedError('masked_fused_cross_entropy')


# ---------------------------------------------------------------------------
# 4.2: custom_vjp for softmax, LayerNorm and exact GELU.
# ---------------------------------------------------------------------------
def my_softmax(s: jax.Array) -> jax.Array:
  """Stable softmax along axis=-1 with custom VJP saving only p."""
  raise NotImplementedError('my_softmax')


def my_layer_norm(
    x: jax.Array, gamma: jax.Array, beta: jax.Array, eps: float = 1e-5
) -> jax.Array:
  """LayerNorm with @partial(jax.custom_vjp, nondiff_argnums=(3,)).

  Save (x_hat, r, gamma). In bwd(eps, res, dy), return (dx, dgamma, dbeta)
  summing parameter grads over all leading axes.
  """
  raise NotImplementedError('my_layer_norm')


def my_gelu(x: jax.Array) -> jax.Array:
  """Exact GELU 0.5 * x * (1 + erf(x / sqrt(2))) with a custom VJP saving x."""
  raise NotImplementedError('my_gelu')


def my_rmsnorm(
    x: jax.Array, gamma: jax.Array, eps: float = 1e-6
) -> jax.Array:
  """RMSNorm with @partial(jax.custom_vjp, nondiff_argnums=(2,)) and no beta."""
  raise NotImplementedError('my_rmsnorm')


# ---------------------------------------------------------------------------
# 4.3: Causal attention and full Transformer-block custom_vjp.
# ---------------------------------------------------------------------------
def causal_sdpa(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
  """Causal scaled dot-product attention on (H, T, d_h) with custom VJP.

  Save only the 4-tuple (q, k, v, p) -- do not save the score matrix s.
  Return (dq, dk, dv) via the five-line pullback.
  """
  raise NotImplementedError('causal_sdpa')


def manual_transformer_block(
    block_params: BlockParams, x: jax.Array, n_heads: int, eps: float
) -> jax.Array:
  """Pre-norm block built exclusively from the custom-VJP primitives above."""
  raise NotImplementedError('manual_transformer_block')


def manual_loss_fn(
    params: Params, x: jax.Array, y: jax.Array, cfg: TransformerConfig
) -> jax.Array:
  """Full batched LM loss via lax.scan over manual_transformer_block."""
  raise NotImplementedError('manual_loss_fn')


def verify_flash_rowdot_identity(
    p: jax.Array, dp: jax.Array, o: jax.Array, do: jax.Array
) -> float:
  """Returns max |sum(p * dp, axis=-1) - sum(o * do, axis=-1)|."""
  raise NotImplementedError('verify_flash_rowdot_identity')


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
  raise NotImplementedError('activation_bytes')


def training_step_flops(
    cfg: TransformerConfig, batch_size: int, seq_len: int
) -> dict[str, int]:
  """Returns {'fwd', 'bwd', 'total', 'linear', 'attention', 'unembed'} FLOPs."""
  raise NotImplementedError('training_step_flops')


def inspect_compiled_step(
    step_fn: Callable[..., Any], state: Any, x: jax.Array, y: jax.Array
) -> dict[str, int | float]:
  """Lowers and compiles step_fn, returning flops, temp/arg/output bytes."""
  raise NotImplementedError('inspect_compiled_step')


def format_audit_table(
    predicted: Mapping[str, float | int], measured: Mapping[str, float | int]
) -> str:
  """Formats a Markdown table of predicted, measured, and measured / predicted."""
  raise NotImplementedError('format_audit_table')
