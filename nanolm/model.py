"""Modern pure-JAX Transformer (RMSNorm, RoPE, QK-Norm, SwiGLU, GQA, KV cache)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

# Stacked matrix parameter keys eligible for decoupled weight decay.
# Keeping an explicit set avoids the classic pitfall of checking `p.ndim >= 2`,
# which falsely includes stacked 1D norm gains of shape (n_layers, d_model).
MATRIX_KEYS: frozenset[str] = frozenset({
    'wq',
    'wk',
    'wv',
    'wo',
    'w_gate',
    'w_up',
    'w_down',
})


@dataclass(frozen=True)
class NanoLMConfig:
  """Configuration for the NanoLM modern Transformer."""

  vocab_size: int = 384
  d_model: int = 64
  n_layers: int = 2
  n_q_heads: int = 4
  n_kv_heads: int = 2
  d_ff: int = 128
  max_seq_len: int = 128
  rope_base: float = 10000.0
  eps: float = 1e-6
  qk_norm: bool = True
  tie_weights: bool = True

  def __post_init__(self) -> None:
    if self.d_model % self.n_q_heads != 0:
      raise ValueError('d_model must be divisible by n_q_heads')
    if self.n_q_heads % self.n_kv_heads != 0:
      raise ValueError('n_q_heads must be divisible by n_kv_heads')
    if (self.d_model // self.n_q_heads) % 2 != 0:
      raise ValueError('head_dim must be even for RoPE')

  @property
  def head_dim(self) -> int:
    return self.d_model // self.n_q_heads

  @property
  def kv_groups(self) -> int:
    return self.n_q_heads // self.n_kv_heads

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> NanoLMConfig:
    return cls(**data)


class KVCache(NamedTuple):
  """Stacked per-layer KV cache for autoregressive decoding.

  Attributes:
    k: Key tensor of shape (n_layers, batch, n_kv_heads, max_seq_len, head_dim).
    v: Value tensor of shape (n_layers, batch, n_kv_heads, max_seq_len, head_dim).
  """

  k: jax.Array
  v: jax.Array


def count_params(params: Any) -> int:
  """Returns exact parameter count using Python integers."""
  return sum(math.prod(np.shape(x)) for x in jax.tree_util.tree_leaves(params))


def rms_norm(x: jax.Array, gamma: jax.Array, eps: float = 1e-6) -> jax.Array:
  """Applies RMSNorm over the last axis with float32 variance accumulation."""
  x32 = x.astype(jnp.float32)
  inv_rms = jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + eps)
  return (x32 * inv_rms).astype(x.dtype) * gamma


def rope_cos_sin(
    positions: jax.Array, head_dim: int, base: float = 10000.0
) -> tuple[jax.Array, jax.Array]:
  """Computes float32 RoPE (cos, sin) of shape (*positions.shape, head_dim // 2)."""
  idx = jnp.arange(0, head_dim, 2, dtype=jnp.float32)
  inv_freq = base ** (-idx / head_dim)
  angles = jnp.asarray(positions, dtype=jnp.float32)[..., None] * inv_freq
  return jnp.cos(angles), jnp.sin(angles)


def apply_rope(
    x: jax.Array, cos: jax.Array, sin: jax.Array
) -> jax.Array:
  """Applies rotary embeddings to x of shape (..., seq_len, head_dim)."""
  half = x.shape[-1] // 2
  x1 = x[..., :half]
  x2 = x[..., half:]
  c = cos.astype(x.dtype)
  s = sin.astype(x.dtype)
  out1 = x1 * c - x2 * s
  out2 = x1 * s + x2 * c
  return jnp.concatenate([out1, out2], axis=-1)


def init_params(key: jax.Array, cfg: NanoLMConfig) -> dict[str, Any]:
  """Initializes NanoLM weights with stacked layers for jax.lax.scan."""
  k_emb, k_lm, k_blocks = jax.random.split(key, 3)
  layer_keys = jax.random.split(k_blocks, cfg.n_layers)

  std = 1.0 / math.sqrt(cfg.d_model)
  resid_std = std / math.sqrt(2.0 * cfg.n_layers)
  kv_dim = cfg.n_kv_heads * cfg.head_dim

  def init_block(bk: jax.Array) -> dict[str, jax.Array]:
    kq, kk, kv, ko, kg, ku, kd = jax.random.split(bk, 7)
    block = {
        'attn_norm_g': jnp.ones((cfg.d_model,), dtype=jnp.float32),
        'mlp_norm_g': jnp.ones((cfg.d_model,), dtype=jnp.float32),
        'wq': jax.random.normal(kq, (cfg.d_model, cfg.d_model)) * std,
        'wk': jax.random.normal(kk, (cfg.d_model, kv_dim)) * std,
        'wv': jax.random.normal(kv, (cfg.d_model, kv_dim)) * std,
        'wo': jax.random.normal(ko, (cfg.d_model, cfg.d_model)) * resid_std,
        'w_gate': jax.random.normal(kg, (cfg.d_model, cfg.d_ff)) * std,
        'w_up': jax.random.normal(ku, (cfg.d_model, cfg.d_ff)) * std,
        'w_down': jax.random.normal(kd, (cfg.d_ff, cfg.d_model)) * resid_std,
    }
    if cfg.qk_norm:
      block['q_norm_g'] = jnp.ones((cfg.head_dim,), dtype=jnp.float32)
      block['k_norm_g'] = jnp.ones((cfg.head_dim,), dtype=jnp.float32)
    return block

  blocks = jax.vmap(init_block)(layer_keys)
  params: dict[str, Any] = {
      'wte': jax.random.normal(k_emb, (cfg.vocab_size, cfg.d_model)) * std,
      'blocks': blocks,
      'final_norm_g': jnp.ones((cfg.d_model,), dtype=jnp.float32),
  }
  if not cfg.tie_weights:
    params['lm_head'] = (
        jax.random.normal(k_lm, (cfg.d_model, cfg.vocab_size)) * std
    )
  return params


def init_kv_cache(
    cfg: NanoLMConfig,
    batch_size: int,
    dtype: jax.typing.DTypeLike = jnp.float32,
) -> KVCache:
  """Allocates zero-initialized per-layer KV cache tensors."""
  shape = (
      cfg.n_layers,
      batch_size,
      cfg.n_kv_heads,
      cfg.max_seq_len,
      cfg.head_dim,
  )
  return KVCache(
      k=jnp.zeros(shape, dtype=dtype),
      v=jnp.zeros(shape, dtype=dtype),
  )


def _swiglu(
    x: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
) -> jax.Array:
  return (jax.nn.silu(x @ w_gate) * (x @ w_up)) @ w_down


def _project_qkv(
    h: jax.Array,
    block: dict[str, jax.Array],
    cos: jax.Array,
    sin: jax.Array,
    cfg: NanoLMConfig,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Projects h (B, T, D) into RoPE'd q (B, Hq, T, Dh) and k, v (B, Hkv, T, Dh)."""
  bsz, seq_len, _ = h.shape
  q = (h @ block['wq']).reshape(bsz, seq_len, cfg.n_q_heads, cfg.head_dim)
  k = (h @ block['wk']).reshape(bsz, seq_len, cfg.n_kv_heads, cfg.head_dim)
  v = (h @ block['wv']).reshape(bsz, seq_len, cfg.n_kv_heads, cfg.head_dim)

  q = jnp.swapaxes(q, 1, 2)  # (B, Hq, T, Dh)
  k = jnp.swapaxes(k, 1, 2)  # (B, Hkv, T, Dh)
  v = jnp.swapaxes(v, 1, 2)  # (B, Hkv, T, Dh)

  if cfg.qk_norm:
    q = rms_norm(q, block['q_norm_g'], eps=cfg.eps)
    k = rms_norm(k, block['k_norm_g'], eps=cfg.eps)

  # cos, sin have shape (T, Dh // 2) -> broadcast across (B, H, T, Dh // 2).
  q = apply_rope(q, cos[None, None, :, :], sin[None, None, :, :])
  k = apply_rope(k, cos[None, None, :, :], sin[None, None, :, :])
  return q, k, v


def _gqa_sdpa(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask: jax.Array,
    cfg: NanoLMConfig,
) -> jax.Array:
  """Grouped-query scaled dot-product attention returning (B, Tq, D)."""
  bsz, _, t_q, _ = q.shape
  if cfg.kv_groups > 1:
    k_rep = jnp.repeat(k, cfg.kv_groups, axis=1)
    v_rep = jnp.repeat(v, cfg.kv_groups, axis=1)
  else:
    k_rep, v_rep = k, v

  scale = 1.0 / math.sqrt(cfg.head_dim)
  scores = jnp.einsum('bhqd,bhkd->bhqk', q, k_rep) * scale
  neg_inf = jnp.array(-1e9, dtype=scores.dtype)
  scores = jnp.where(mask, scores, neg_inf)
  weights = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(q.dtype)
  out = jnp.einsum('bhqk,bhkd->bhqd', weights, v_rep)
  return jnp.swapaxes(out, 1, 2).reshape(bsz, t_q, cfg.d_model)


def _logits_head(
    x: jax.Array, params: dict[str, Any], cfg: NanoLMConfig
) -> jax.Array:
  h = rms_norm(x, params['final_norm_g'], eps=cfg.eps)
  if cfg.tie_weights:
    return h @ params['wte'].T
  return h @ params['lm_head']


def forward(
    params: dict[str, Any],
    tokens: jax.Array,
    cfg: NanoLMConfig,
) -> jax.Array:
  """Full-sequence causal forward pass returning logits (B, T, V)."""
  _, seq_len = tokens.shape
  if seq_len > cfg.max_seq_len:
    raise ValueError(
        f'seq_len {seq_len} exceeds cfg.max_seq_len {cfg.max_seq_len}'
    )
  positions = jnp.arange(seq_len, dtype=jnp.int32)
  cos, sin = rope_cos_sin(positions, cfg.head_dim, base=cfg.rope_base)
  causal_mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))[
      None, None, :, :
  ]

  x = params['wte'][tokens]

  def body(carry: jax.Array, block: dict[str, jax.Array]):
    h = rms_norm(carry, block['attn_norm_g'], eps=cfg.eps)
    q, k, v = _project_qkv(h, block, cos, sin, cfg)
    attn_out = _gqa_sdpa(q, k, v, causal_mask, cfg) @ block['wo']
    carry = carry + attn_out
    h_mlp = rms_norm(carry, block['mlp_norm_g'], eps=cfg.eps)
    carry = carry + _swiglu(
        h_mlp, block['w_gate'], block['w_up'], block['w_down']
    )
    return carry, None

  x, _ = jax.lax.scan(body, x, params['blocks'])
  return _logits_head(x, params, cfg)


def prefill_cache(
    params: dict[str, Any],
    prompt_tokens: jax.Array,
    cfg: NanoLMConfig,
) -> tuple[jax.Array, KVCache, int]:
  """Prefills the KV cache on prompt_tokens (B, T) and returns (logits, cache, T)."""
  bsz, seq_len = prompt_tokens.shape
  if seq_len > cfg.max_seq_len:
    raise ValueError(
        f'prompt length {seq_len} exceeds cfg.max_seq_len {cfg.max_seq_len}'
    )
  positions = jnp.arange(seq_len, dtype=jnp.int32)
  cos, sin = rope_cos_sin(positions, cfg.head_dim, base=cfg.rope_base)
  causal_mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))[
      None, None, :, :
  ]

  x = params['wte'][prompt_tokens]
  cache = init_kv_cache(cfg, batch_size=bsz, dtype=x.dtype)

  def body(carry: jax.Array, layer_inputs):
    block, layer_k, layer_v = layer_inputs
    h = rms_norm(carry, block['attn_norm_g'], eps=cfg.eps)
    q, k, v = _project_qkv(h, block, cos, sin, cfg)
    new_k = jax.lax.dynamic_update_slice(layer_k, k, (0, 0, 0, 0))
    new_v = jax.lax.dynamic_update_slice(layer_v, v, (0, 0, 0, 0))
    attn_out = _gqa_sdpa(q, k, v, causal_mask, cfg) @ block['wo']
    carry = carry + attn_out
    h_mlp = rms_norm(carry, block['mlp_norm_g'], eps=cfg.eps)
    carry = carry + _swiglu(
        h_mlp, block['w_gate'], block['w_up'], block['w_down']
    )
    return carry, (new_k, new_v)

  x, (all_k, all_v) = jax.lax.scan(
      body, x, (params['blocks'], cache.k, cache.v)
  )
  logits = _logits_head(x, params, cfg)
  return logits, KVCache(k=all_k, v=all_v), seq_len


def forward_cached_step(
    params: dict[str, Any],
    token: jax.Array,
    pos: jax.Array | int,
    cache: KVCache,
    cfg: NanoLMConfig,
) -> tuple[jax.Array, KVCache]:
  """Runs one autoregressive decode step for token (B, 1) at position pos."""
  pos_arr = jnp.asarray(pos, dtype=jnp.int32)
  cos, sin = rope_cos_sin(pos_arr[None], cfg.head_dim, base=cfg.rope_base)
  cache_indices = jnp.arange(cfg.max_seq_len, dtype=jnp.int32)
  valid_mask = (cache_indices <= pos_arr)[None, None, None, :]

  x = params['wte'][token]  # (B, 1, D)

  def body(carry: jax.Array, layer_inputs):
    block, layer_k, layer_v = layer_inputs
    h = rms_norm(carry, block['attn_norm_g'], eps=cfg.eps)
    q, k, v = _project_qkv(h, block, cos, sin, cfg)
    new_k = jax.lax.dynamic_update_slice(layer_k, k, (0, 0, pos_arr, 0))
    new_v = jax.lax.dynamic_update_slice(layer_v, v, (0, 0, pos_arr, 0))
    attn_out = _gqa_sdpa(q, new_k, new_v, valid_mask, cfg) @ block['wo']
    carry = carry + attn_out
    h_mlp = rms_norm(carry, block['mlp_norm_g'], eps=cfg.eps)
    carry = carry + _swiglu(
        h_mlp, block['w_gate'], block['w_up'], block['w_down']
    )
    return carry, (new_k, new_v)

  x, (all_k, all_v) = jax.lax.scan(
      body, x, (params['blocks'], cache.k, cache.v)
  )
  logits = _logits_head(x, params, cfg)
  return logits, KVCache(k=all_k, v=all_v)
