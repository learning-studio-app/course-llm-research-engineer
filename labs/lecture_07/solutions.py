"""Lecture 7: reference solutions for RMSNorm, RoPE, SwiGLU and GQA."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp

MATRIX_KEYS: frozenset[str] = frozenset({
    'wq',
    'wk',
    'wv',
    'wo',
    'w_up',
    'w_down',
    'w_gate',
})


@dataclass(frozen=True)
class ModelConfig:
  """Frozen v2 Transformer configuration shared across ablations and scaling."""

  vocab_size: int = 8192
  d_model: int = 384
  n_layers: int = 6
  n_q_heads: int = 8
  n_kv_heads: int = 2
  d_ff: int = 1024
  max_seq_len: int = 512
  norm: str = 'rmsnorm'
  qk_norm: bool = True
  pos_enc: str = 'rope'
  rope_base: float = 10000.0
  mlp: str = 'swiglu'
  use_bias: bool = False
  tie_weights: bool = True
  eps: float = 1e-6

  @property
  def head_dim(self) -> int:
    return self.d_model // self.n_q_heads


# 7.1: fp32-safe RMSNorm and QK-Norm.
def rms_norm(x: jax.Array, gamma: jax.Array, eps: float = 1e-6) -> jax.Array:
  """Applies RMSNorm over the last axis using float32 accumulation."""
  x32 = x.astype(jnp.float32)
  inv_rms = jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + eps)
  return (x32 * inv_rms).astype(x.dtype) * gamma


def apply_qk_norm(
    q: jax.Array,
    k: jax.Array,
    q_norm_g: jax.Array,
    k_norm_g: jax.Array,
    eps: float = 1e-6,
) -> tuple[jax.Array, jax.Array]:
  """Applies rms_norm across the last axis of q and k with shared head gains."""
  return rms_norm(q, q_norm_g, eps=eps), rms_norm(k, k_norm_g, eps=eps)


def pre_norm_residual(
    x: jax.Array,
    gamma: jax.Array,
    sublayer_fn: Callable[[jax.Array], jax.Array],
    eps: float = 1e-6,
) -> jax.Array:
  """Returns x + sublayer_fn(rms_norm(x, gamma, eps))."""
  return x + sublayer_fn(rms_norm(x, gamma, eps=eps))


def sandwich_norm_residual(
    x: jax.Array,
    pre_gamma: jax.Array,
    post_gamma: jax.Array,
    sublayer_fn: Callable[[jax.Array], jax.Array],
    eps: float = 1e-6,
) -> jax.Array:
  """Returns x + rms_norm(sublayer_fn(rms_norm(x, pre_gamma, eps)), post_gamma, eps)."""
  hidden = sublayer_fn(rms_norm(x, pre_gamma, eps=eps))
  return x + rms_norm(hidden, post_gamma, eps=eps)


# 7.2: RoPE frequencies, rotation and relative-offset invariance.
def rope_cos_sin(
    positions: jax.Array, head_dim: int, base: float = 10000.0
) -> tuple[jax.Array, jax.Array]:
  """Returns float32 (cos, sin) of shape (*positions.shape, head_dim // 2)."""
  if head_dim <= 0 or head_dim % 2 != 0:
    raise ValueError(
        f'head_dim must be a positive even integer, got {head_dim}'
    )
  idx = jnp.arange(0, head_dim, 2, dtype=jnp.float32)
  inv_freq = base ** (-idx / head_dim)
  angles = jnp.asarray(positions, dtype=jnp.float32)[..., None] * inv_freq
  return jnp.cos(angles), jnp.sin(angles)


def apply_rope_half_split(
    x: jax.Array, cos: jax.Array, sin: jax.Array
) -> jax.Array:
  """Rotates half-split pairs (x[..., i], x[..., i + d_h // 2]) in float32."""
  x1, x2 = jnp.split(x.astype(jnp.float32), 2, axis=-1)
  c = cos.astype(jnp.float32)[..., None, :, :]
  s = sin.astype(jnp.float32)[..., None, :, :]
  out = jnp.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)
  return out.astype(x.dtype)


def apply_rope_interleaved(
    x: jax.Array, cos: jax.Array, sin: jax.Array
) -> jax.Array:
  """Rotates adjacent pairs (x[..., 2i], x[..., 2i + 1]) in float32."""
  x32 = x.astype(jnp.float32)
  x_even = x32[..., 0::2]
  x_odd = x32[..., 1::2]
  c = cos.astype(jnp.float32)[..., None, :, :]
  s = sin.astype(jnp.float32)[..., None, :, :]
  out = jnp.stack([x_even * c - x_odd * s, x_even * s + x_odd * c], axis=-1)
  return out.reshape(x.shape).astype(x.dtype)


def rope_long_range_decay_probe(
    offsets: jax.Array,
    head_dim: int = 64,
    bases: Sequence[float] = (10000.0, 500000.0),
) -> dict[float, jax.Array]:
  """Measures dot(R_0 1, R_offset 1) across offsets for each RoPE base."""
  off = jnp.asarray(offsets, dtype=jnp.float32)
  ones = jnp.ones((1, 1, off.shape[0], head_dim), dtype=jnp.float32)
  zeros_pos = jnp.zeros_like(off)
  results: dict[float, jax.Array] = {}
  for base in bases:
    cq, sq = rope_cos_sin(zeros_pos, head_dim, base=base)
    ck, sk = rope_cos_sin(off, head_dim, base=base)
    q_rot = apply_rope_half_split(ones, cq, sq)
    k_rot = apply_rope_half_split(ones, ck, sk)
    results[float(base)] = jnp.sum(q_rot * k_rot, axis=-1)[0, 0]
  return results


# 7.3: SwiGLU MLP and parameter-parity sizing.
def swiglu_hidden_dim(d_model: int, multiple_of: int = 256) -> int:
  """Returns ceil((8 * d_model / 3) / multiple_of) * multiple_of via ints."""
  if d_model <= 0 or multiple_of <= 0:
    raise ValueError('d_model and multiple_of must be positive')
  raw = (8 * d_model + 2) // 3
  return multiple_of * ((raw + multiple_of - 1) // multiple_of)


def swiglu_mlp(
    x: jax.Array, w_gate: jax.Array, w_up: jax.Array, w_down: jax.Array
) -> jax.Array:
  """Returns (jax.nn.silu(x @ w_gate) * (x @ w_up)) @ w_down."""
  return (jax.nn.silu(x @ w_gate) * (x @ w_up)) @ w_down


def swiglu_mlp_fused(
    x: jax.Array, w_gate_up: jax.Array, w_down: jax.Array
) -> jax.Array:
  """Fused-GEMM SwiGLU where w_gate_up = concat([w_gate, w_up], axis=-1)."""
  gate, up = jnp.split(x @ w_gate_up, 2, axis=-1)
  return (jax.nn.silu(gate) * up) @ w_down


def mlp_param_and_flop_report(
    d_model: int, multiple_of: int = 256, n_tokens: int = 1
) -> dict[str, int | float]:
  """Compares bias-free 4*d_model GELU MLP and SwiGLU params and forward FLOPs."""
  if n_tokens <= 0:
    raise ValueError(f'n_tokens must be positive, got {n_tokens}')
  d_ff = swiglu_hidden_dim(d_model, multiple_of=multiple_of)
  gelu_params = 8 * d_model * d_model
  swiglu_params = 3 * d_model * d_ff
  return {
      'swiglu_d_ff': d_ff,
      'gelu_params': gelu_params,
      'swiglu_params': swiglu_params,
      'gelu_flops': 2 * n_tokens * gelu_params,
      'swiglu_flops': 2 * n_tokens * swiglu_params,
      'param_ratio': swiglu_params / gelu_params,
  }


# 7.4: Grouped-query attention and the v2 block.
def gqa_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    causal: bool = True,
    scale: float | None = None,
) -> jax.Array:
  """Zero-copy grouped-query attention using reshaped Q and einsum broadcast."""
  b, n_q, seq_q, d_h = q.shape
  n_kv, seq_k = k.shape[1], k.shape[2]
  if n_q % n_kv != 0:
    raise ValueError(f'n_q ({n_q}) must be divisible by n_kv ({n_kv})')
  g = n_q // n_kv
  attn_scale = d_h**-0.5 if scale is None else scale
  q_g = q.reshape(b, n_kv, g, seq_q, d_h)
  scores = (
      jnp.einsum('bngld,bnsd->bngls', q_g, k).astype(jnp.float32) * attn_scale
  )
  if causal:
    mask = jnp.tril(jnp.ones((seq_q, seq_k), dtype=jnp.bool_))
    scores = jnp.where(mask, scores, jnp.finfo(jnp.float32).min)
  probs = jax.nn.softmax(scores, axis=-1).astype(q.dtype)
  out = jnp.einsum('bngls,bnsd->bngld', probs, v)
  return out.reshape(b, n_q, seq_q, d_h)


def kv_cache_bytes(
    batch_size: int,
    seq_len: int,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    bytes_per_elem: int = 2,
) -> int:
  """Returns exact Python int KV-cache bytes across K, V and all layers."""
  if (
      min(batch_size, seq_len, n_layers, n_kv_heads, head_dim) < 0
      or bytes_per_elem <= 0
  ):
    raise ValueError('Invalid KV-cache dimension or bytes_per_elem')
  return (
      int(batch_size)
      * int(seq_len)
      * int(n_layers)
      * 2
      * int(n_kv_heads)
      * int(head_dim)
      * int(bytes_per_elem)
  )


def modern_block_params(
    d_model: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    d_ff: int,
    qk_norm: bool = True,
) -> int:
  """Returns exact parameter count of one bias-free RMSNorm+GQA+SwiGLU block."""
  norms = 2 * d_model + (2 * head_dim if qk_norm else 0)
  q_dim = n_q_heads * head_dim
  kv_dim = n_kv_heads * head_dim
  attn = d_model * q_dim + 2 * d_model * kv_dim + q_dim * d_model
  mlp = 3 * d_model * d_ff
  return int(norms + attn + mlp)


def modern_block_forward(
    block_params: Mapping[str, jax.Array],
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    cfg: ModelConfig,
    scale: float | None = None,
) -> jax.Array:
  """Runs one un-stacked v2 block slice on x of shape (B, L, d_model)."""
  b, seq_len, _ = x.shape
  h_dim = cfg.head_dim

  def attn_sublayer(h: jax.Array) -> jax.Array:
    q = (
        (h @ block_params['wq'])
        .reshape(b, seq_len, cfg.n_q_heads, h_dim)
        .transpose(0, 2, 1, 3)
    )
    k = (
        (h @ block_params['wk'])
        .reshape(b, seq_len, cfg.n_kv_heads, h_dim)
        .transpose(0, 2, 1, 3)
    )
    v = (
        (h @ block_params['wv'])
        .reshape(b, seq_len, cfg.n_kv_heads, h_dim)
        .transpose(0, 2, 1, 3)
    )
    if cfg.qk_norm:
      q, k = apply_qk_norm(
          q,
          k,
          block_params['q_norm_g'],
          block_params['k_norm_g'],
          eps=cfg.eps,
      )
    q = apply_rope_half_split(q, cos, sin)
    k = apply_rope_half_split(k, cos, sin)
    ctx = gqa_attention(q, k, v, causal=True, scale=scale)
    ctx = ctx.transpose(0, 2, 1, 3).reshape(b, seq_len, cfg.n_q_heads * h_dim)
    return ctx @ block_params['wo']

  x = pre_norm_residual(x, block_params['norm1_g'], attn_sublayer, eps=cfg.eps)
  return pre_norm_residual(
      x,
      block_params['norm2_g'],
      lambda h: swiglu_mlp(
          h,
          block_params['w_gate'],
          block_params['w_up'],
          block_params['w_down'],
      ),
      eps=cfg.eps,
  )


def iso_param_d_ff_for_gqa(
    d_model: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    base_d_ff: int,
) -> int:
  """Returns d_ff keeping modern_block_params constant when shrinking n_kv_heads."""
  del d_model
  if n_kv_heads <= 0 or n_q_heads < n_kv_heads:
    raise ValueError('Require 0 < n_kv_heads <= n_q_heads')
  extra = round(2 * (n_q_heads - n_kv_heads) * head_dim / 3)
  return int(base_d_ff + extra)


def _layer_norm(
    x: jax.Array, gamma: jax.Array, beta: jax.Array, eps: float = 1e-6
) -> jax.Array:
  x32 = x.astype(jnp.float32)
  mean = jnp.mean(x32, axis=-1, keepdims=True)
  var = jnp.mean(jnp.square(x32 - mean), axis=-1, keepdims=True)
  return ((x32 - mean) * jax.lax.rsqrt(var + eps)).astype(x.dtype) * gamma + beta


def _cross_entropy(logits: jax.Array, targets: jax.Array) -> jax.Array:
  """Shifted-logit float32 cross-entropy resistant to large constant offsets."""
  logits32 = logits.astype(jnp.float32)
  shifted = logits32 - jnp.max(logits32, axis=-1, keepdims=True)
  lse = jax.nn.logsumexp(shifted, axis=-1)
  tgt = jnp.take_along_axis(shifted, targets[..., None], axis=-1)[..., 0]
  return jnp.mean(lse - tgt)


def run_ablation_ladder(
    steps: int = 10, seed: int = 0
) -> list[dict[str, Any]]:
  """Trains a tiny 5-rung cumulative ablation ladder (GPT-2 -> modern block)."""
  # d_model=24, n_q=4 -> head_dim=6, so (8/3)*24=64 and GQA(n_kv=2) d_ff=72
  # give exact integer parameter parity across GELU, SwiGLU and GQA.
  d_model, n_q, h_dim, vocab, seq_len, batch_size = 24, 4, 6, 16, 8, 8
  key = jax.random.key(seed)
  kx, ky, kinit = jax.random.split(key, 3)
  ids = jax.random.randint(kx, (batch_size, seq_len), 0, vocab)
  targets = jax.random.randint(ky, (batch_size, seq_len), 0, vocab)
  cos, sin = rope_cos_sin(jnp.arange(seq_len), h_dim)

  rungs = [
      ('baseline_gpt2', 'layernorm', 'learned', 'gelu', 4, 4 * d_model),
      ('plus_rmsnorm', 'rmsnorm', 'learned', 'gelu', 4, 4 * d_model),
      ('plus_rope', 'rmsnorm', 'rope', 'gelu', 4, 4 * d_model),
      ('plus_swiglu', 'rmsnorm', 'rope', 'swiglu', 4, (8 * d_model) // 3),
      (
          'plus_gqa',
          'rmsnorm',
          'rope',
          'swiglu',
          2,
          iso_param_d_ff_for_gqa(d_model, n_q, 2, h_dim, (8 * d_model) // 3),
      ),
  ]

  def train_rung(name, norm, pos_enc, mlp, n_kv, d_ff) -> dict[str, Any]:
    ks = jax.random.split(kinit, 10)
    s_d = 1.0 / math.sqrt(d_model)
    s_ff = 1.0 / math.sqrt(d_ff)
    block: dict[str, jax.Array] = {
        'norm1_g': jnp.ones((d_model,), jnp.float32),
        'norm2_g': jnp.ones((d_model,), jnp.float32),
        'wq': jax.random.normal(ks[0], (d_model, n_q * h_dim)) * s_d,
        'wk': jax.random.normal(ks[1], (d_model, n_kv * h_dim)) * s_d,
        'wv': jax.random.normal(ks[2], (d_model, n_kv * h_dim)) * s_d,
        'wo': jax.random.normal(ks[3], (n_q * h_dim, d_model)) * s_d,
        'w_up': jax.random.normal(ks[4], (d_model, d_ff)) * s_d,
        'w_down': jax.random.normal(ks[5], (d_ff, d_model)) * s_ff,
    }
    if norm == 'layernorm':
      block['norm1_b'] = jnp.zeros((d_model,), jnp.float32)
      block['norm2_b'] = jnp.zeros((d_model,), jnp.float32)
    if mlp == 'swiglu':
      block['w_gate'] = jax.random.normal(ks[6], (d_model, d_ff)) * s_d

    params: dict[str, Any] = {
        'wte': jax.random.normal(ks[7], (vocab, d_model)) * 0.1,
        'block': block,
        'norm_f_g': jnp.ones((d_model,), jnp.float32),
    }
    if pos_enc == 'learned':
      params['wpe'] = jax.random.normal(ks[8], (seq_len, d_model)) * 0.02

    block_params = sum(
        math.prod(leaf.shape) for leaf in jax.tree_util.tree_leaves(block)
    )

    def apply_norm(x: jax.Array, g: jax.Array, b_opt: jax.Array | None) -> jax.Array:
      if norm == 'layernorm':
        assert b_opt is not None
        return _layer_norm(x, g, b_opt)
      return rms_norm(x, g)

    def loss_fn(p):
      blk = p['block']
      h = p['wte'][ids]
      if pos_enc == 'learned':
        h = h + p['wpe'][None, :, :]
      h_n = apply_norm(h, blk['norm1_g'], blk.get('norm1_b'))
      q = (h_n @ blk['wq']).reshape(batch_size, seq_len, n_q, h_dim).transpose(0, 2, 1, 3)
      k = (h_n @ blk['wk']).reshape(batch_size, seq_len, n_kv, h_dim).transpose(0, 2, 1, 3)
      v = (h_n @ blk['wv']).reshape(batch_size, seq_len, n_kv, h_dim).transpose(0, 2, 1, 3)
      if pos_enc == 'rope':
        q = apply_rope_half_split(q, cos, sin)
        k = apply_rope_half_split(k, cos, sin)
      ctx = gqa_attention(q, k, v, causal=True)
      h = h + ctx.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, d_model) @ blk['wo']
      h_n2 = apply_norm(h, blk['norm2_g'], blk.get('norm2_b'))
      if mlp == 'swiglu':
        h = h + swiglu_mlp(h_n2, blk['w_gate'], blk['w_up'], blk['w_down'])
      else:
        h = h + jax.nn.gelu(h_n2 @ blk['w_up']) @ blk['w_down']
      logits = rms_norm(h, p['norm_f_g']) @ p['wte'].T
      return _cross_entropy(logits, targets)

    def step(p, _):
      val, grads = jax.value_and_grad(loss_fn)(p)
      return jax.tree_util.tree_map(lambda w, g: w - 0.1 * g, p, grads), val

    _, hist = jax.lax.scan(step, params, None, length=steps)
    return {
        'name': name,
        'block_params': int(block_params),
        'final_loss': float(hist[-1]),
    }

  return [train_rung(*spec) for spec in rungs]
