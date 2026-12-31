"""Lecture 2: reference solutions for a pure-JAX Transformer forward pass."""

from dataclasses import dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp

N_SPECIAL = 8

BlockParams = dict[str, jax.Array]
Params = dict[str, Any]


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


def _validate_config(cfg: TransformerConfig) -> None:
  if min(cfg.vocab_size, cfg.max_seq_len, cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.d_ff) <= 0:
    raise ValueError('All TransformerConfig dimensions must be positive')
  if cfg.d_model % cfg.n_heads != 0:
    raise ValueError(
        f'd_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads})'
    )


# 2.1: Parameter pytree initialization and token embeddings.
def init_block(key: jax.Array, cfg: TransformerConfig) -> BlockParams:
  """Initializes one pre-norm Transformer block's bias-free weight dict."""
  if min(cfg.n_layers, cfg.d_model, cfg.d_ff) <= 0:
    raise ValueError('n_layers, d_model and d_ff must be positive')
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
  """Initializes the full parameter pytree with vmap-stacked blocks."""
  _validate_config(cfg)
  k_te, k_pe, k_blk, k_head = jax.random.split(key, 4)
  v, s, d, n_layers = cfg.vocab_size, cfg.max_seq_len, cfg.d_model, cfg.n_layers
  blocks = jax.vmap(lambda k: init_block(k, cfg))(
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


def embed_tokens(params: Params, ids: jax.Array) -> jax.Array:
  """Returns wte[ids] + wpe[arange(T)] for a 1D sequence ids of shape (T,)."""
  if ids.ndim != 1:
    raise ValueError(f'Expected 1D ids of shape (T,), got {ids.shape}')
  seq_len = ids.shape[0]
  max_seq_len = params['wpe'].shape[0]
  if seq_len > max_seq_len:
    raise ValueError(
        f'Sequence length {seq_len} exceeds max_seq_len {max_seq_len}'
    )
  return params['wte'][ids] + params['wpe'][jnp.arange(seq_len)]


def unstack_blocks(params: Params) -> list[BlockParams]:
  """Splits stacked params['blocks'] into a list of n_layers per-layer dicts."""
  blocks = params['blocks']
  leaves = jax.tree_util.tree_leaves(blocks)
  if not leaves:
    return []
  n_layers = leaves[0].shape[0]
  return [
      jax.tree_util.tree_map(lambda leaf, i=i: leaf[i], blocks)
      for i in range(n_layers)
  ]


# 2.2: Stable softmax and causal multi-head self-attention.
def stable_softmax(logits: jax.Array, axis: int = -1) -> jax.Array:
  """Computes max-shifted softmax along axis without overflow on large shifts."""
  m = jnp.max(logits, axis=axis, keepdims=True)
  shifted = jnp.exp(logits - m)
  return shifted / jnp.sum(shifted, axis=axis, keepdims=True)


def causal_mask(seq_len: int) -> jax.Array:
  """Returns a (seq_len, seq_len) bool mask with True where j <= i."""
  if seq_len <= 0:
    raise ValueError(f'seq_len must be positive, got {seq_len}')
  return jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))


def _causal_mha_impl(
    block_params: BlockParams,
    x: jax.Array,
    n_heads: int,
    mask: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  seq_len, d_model = x.shape
  if n_heads <= 0 or d_model % n_heads != 0:
    raise ValueError(
        f'd_model ({d_model}) must be divisible by positive n_heads ({n_heads})'
    )
  d_h = d_model // n_heads

  def split_heads(u: jax.Array) -> jax.Array:
    return u.reshape(seq_len, n_heads, d_h).transpose(1, 0, 2)

  q = split_heads(x @ block_params['wq'])
  k = split_heads(x @ block_params['wk'])
  v = split_heads(x @ block_params['wv'])
  scale = jnp.sqrt(jnp.asarray(d_h, dtype=x.dtype))
  scores = jnp.einsum('htd,hsd->hts', q, k) / scale
  scores = jnp.where(mask[None, :, :], scores, -jnp.inf)
  probs = stable_softmax(scores, axis=-1)
  ctx = jnp.einsum('hts,hsd->htd', probs, v)
  ctx = ctx.transpose(1, 0, 2).reshape(seq_len, d_model)
  return ctx @ block_params['wo'], probs


def causal_mha(
    block_params: BlockParams,
    x: jax.Array,
    n_heads: int,
    mask: jax.Array,
) -> jax.Array:
  """Applies causal multi-head self-attention to x of shape (T, D)."""
  out, _ = _causal_mha_impl(block_params, x, n_heads, mask)
  return out


def causal_mha_with_weights(
    block_params: BlockParams,
    x: jax.Array,
    n_heads: int,
    mask: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Like causal_mha, returning (out, probs) where probs has shape (H, T, T)."""
  return _causal_mha_impl(block_params, x, n_heads, mask)


# 2.3: Pre-norm residual block and forward pass via lax.scan.
def layer_norm(
    x: jax.Array,
    gamma: jax.Array,
    beta: jax.Array,
    eps: float = 1e-5,
) -> jax.Array:
  """Normalizes x across its last axis and applies scale gamma and shift beta."""
  mean = jnp.mean(x, axis=-1, keepdims=True)
  var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
  return gamma * (x - mean) * jax.lax.rsqrt(var + eps) + beta


def mlp(block_params: BlockParams, x: jax.Array) -> jax.Array:
  """Computes jax.nn.gelu(x @ w_up, approximate=False) @ w_down."""
  h = jax.nn.gelu(x @ block_params['w_up'], approximate=False)
  return h @ block_params['w_down']


def transformer_block(
    block_params: BlockParams,
    x: jax.Array,
    n_heads: int,
    eps: float,
    mask: jax.Array,
) -> jax.Array:
  """Runs one pre-norm attention residual followed by one pre-norm MLP residual."""
  x = x + causal_mha(
      block_params,
      layer_norm(x, block_params['ln1_g'], block_params['ln1_b'], eps),
      n_heads,
      mask,
  )
  x = x + mlp(
      block_params,
      layer_norm(x, block_params['ln2_g'], block_params['ln2_b'], eps),
  )
  return x


def forward_single(
    params: Params, ids: jax.Array, cfg: TransformerConfig
) -> jax.Array:
  """Maps one token sequence ids of shape (T,) to logits of shape (T, V)."""
  x = embed_tokens(params, ids)
  mask = causal_mask(ids.shape[0])

  def body(h: jax.Array, bp: BlockParams) -> tuple[jax.Array, None]:
    return transformer_block(bp, h, cfg.n_heads, cfg.eps, mask), None

  x, _ = jax.lax.scan(body, x, params['blocks'])
  x = layer_norm(x, params['ln_f_g'], params['ln_f_b'], cfg.eps)
  if cfg.tie_weights:
    return x @ params['wte'].T
  return x @ params['lm_head']


def forward(
    params: Params, ids: jax.Array, cfg: TransformerConfig
) -> jax.Array:
  """Maps a batch of token IDs (B, T) to logits (B, T, V) using jax.vmap."""
  return jax.vmap(lambda seq: forward_single(params, seq, cfg))(ids)


def forward_unrolled_reference(
    params: Params, ids: jax.Array, cfg: TransformerConfig
) -> jax.Array:
  """Reference single-sequence forward pass using a plain Python for loop."""
  x = embed_tokens(params, ids)
  mask = causal_mask(ids.shape[0])
  for bp in unstack_blocks(params):
    x = transformer_block(bp, x, cfg.n_heads, cfg.eps, mask)
  x = layer_norm(x, params['ln_f_g'], params['ln_f_b'], cfg.eps)
  if cfg.tie_weights:
    return x @ params['wte'].T
  return x @ params['lm_head']


# 2.4: Parameter and forward-FLOP audit plus causality verification.
def expected_params(cfg: TransformerConfig) -> dict[str, int]:
  """Returns {'nonemb', 'embeddings', 'total'} exact bias-free param counts."""
  _validate_config(cfg)
  d, f, n_layers = cfg.d_model, cfg.d_ff, cfg.n_layers
  v, s = cfg.vocab_size, cfg.max_seq_len
  nonemb = n_layers * (4 * d * d + 2 * d * f + 4 * d) + 2 * d
  embeddings = v * d + s * d + (0 if cfg.tie_weights else v * d)
  return {
      'nonemb': nonemb,
      'embeddings': embeddings,
      'total': nonemb + embeddings,
  }


def forward_flops(
    cfg: TransformerConfig,
    batch_size: int,
    seq_len: int,
    include_unembed: bool = True,
) -> int:
  """Returns exact dense forward matmul FLOPs (2 * M * N * K) for (B, T)."""
  _validate_config(cfg)
  if batch_size <= 0 or seq_len <= 0:
    raise ValueError('batch_size and seq_len must be positive')
  d, f, n_layers, v = cfg.d_model, cfg.d_ff, cfg.n_layers, cfg.vocab_size
  qkv_and_o = 8 * batch_size * seq_len * d * d
  attn = 4 * batch_size * seq_len * seq_len * d
  mlp_cost = 4 * batch_size * seq_len * d * f
  total = n_layers * (qkv_and_o + attn + mlp_cost)
  if include_unembed:
    total += 2 * batch_size * seq_len * d * v
  return total


def check_causality(
    params: Params,
    ids: jax.Array,
    cfg: TransformerConfig,
    perturb_pos: int,
) -> float:
  """Alters ids[:, perturb_pos] and returns max |diff| in logits[:, :perturb_pos]."""
  seq_len = ids.shape[1]
  if not 0 <= perturb_pos < seq_len:
    raise ValueError(
        f'perturb_pos ({perturb_pos}) must be in [0, {seq_len - 1}]'
    )
  if cfg.vocab_size < 2:
    raise ValueError('vocab_size must be at least 2 to perturb a token')
  if perturb_pos == 0:
    return 0.0
  base = forward(params, ids, cfg)
  perturbed_ids = ids.at[:, perturb_pos].set(
      (ids[:, perturb_pos] + 1) % cfg.vocab_size
  )
  perturbed = forward(params, perturbed_ids, cfg)
  return float(jnp.max(jnp.abs(base[:, :perturb_pos] - perturbed[:, :perturb_pos])))


def attention_crossover_len(cfg: TransformerConfig) -> int:
  """Returns T where dense attention FLOPs equal projection + MLP FLOPs."""
  _validate_config(cfg)
  return 2 * cfg.d_model + cfg.d_ff
