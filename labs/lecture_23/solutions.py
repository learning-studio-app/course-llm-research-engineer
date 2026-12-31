"""Lecture 23: reference solutions for frontier Transformer architectures."""

from collections.abc import Mapping
import math
from typing import Any, Literal

import jax
import jax.numpy as jnp

MlaCache = tuple[jax.Array, jax.Array]


# ---------------------------------------------------------------------------
# Provided reference helpers for MLA.
# ---------------------------------------------------------------------------
def rms_norm(
    x: jax.Array, weight: jax.Array, eps: float = 1e-6
) -> jax.Array:
  """Applies RMSNorm along the trailing dimension."""
  x_f = x.astype(jnp.float32)
  inv_rms = jax.lax.rsqrt(
      jnp.mean(jnp.square(x_f), axis=-1, keepdims=True) + eps
  )
  return (x_f * inv_rms).astype(x.dtype) * weight


def rope_cos_sin(
    positions: jax.Array, d_head: int, base: float = 10000.0
) -> tuple[jax.Array, jax.Array]:
  """Computes float32 RoPE cos/sin tables of shape [..., d_head // 2]."""
  if d_head % 2 != 0 or d_head < 2:
    raise ValueError('d_head must be a positive even integer')
  idx = jnp.arange(0, d_head, 2, dtype=jnp.float32)
  inv_freq = jnp.exp((-idx / d_head) * math.log(base))
  angles = positions.astype(jnp.float32)[..., None] * inv_freq
  return jnp.cos(angles), jnp.sin(angles)


def apply_rope(
    x: jax.Array, cos: jax.Array, sin: jax.Array
) -> jax.Array:
  """Applies half-split RoPE to x of shape [B, S, H, d_r]."""
  c = cos[None, :, None, :] if cos.ndim == 2 else cos[None, None, None, :]
  s = sin[None, :, None, :] if sin.ndim == 2 else sin[None, None, None, :]
  x1, x2 = jnp.split(x.astype(jnp.float32), 2, axis=-1)
  return jnp.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1).astype(
      x.dtype
  )


def init_mla_params(
    key: jax.Array,
    d_model: int,
    n_heads: int,
    d_c: int,
    d_h_c: int,
    d_h_v: int,
    d_r: int,
    d_c_q: int | None = None,
) -> dict[str, jax.Array]:
  """Initializes MLA projection weights in row-vector layout."""
  keys = jax.random.split(key, 10)
  s_d = 1.0 / math.sqrt(d_model)
  s_c = 1.0 / math.sqrt(d_c)
  params: dict[str, jax.Array] = {
      'w_dkv': jax.random.normal(keys[0], (d_model, d_c)) * s_d,
      'kv_norm_g': jnp.ones((d_c,), dtype=jnp.float32),
      'w_uk': jax.random.normal(keys[1], (n_heads, d_c, d_h_c)) * s_c,
      'w_uv': jax.random.normal(keys[2], (n_heads, d_c, d_h_v)) * s_c,
      'w_kr': jax.random.normal(keys[3], (d_model, d_r)) * s_d,
      'w_qc': jax.random.normal(keys[4], (d_model, n_heads, d_h_c)) * s_d,
      'w_qr': jax.random.normal(keys[5], (d_model, n_heads, d_r)) * s_d,
      'w_o': jax.random.normal(keys[6], (n_heads * d_h_v, d_model))
      * (1.0 / math.sqrt(n_heads * d_h_v)),
  }
  if d_c_q is not None:
    s_q = 1.0 / math.sqrt(d_c_q)
    params['w_dq'] = jax.random.normal(keys[7], (d_model, d_c_q)) * s_d
    params['q_norm_g'] = jnp.ones((d_c_q,), dtype=jnp.float32)
    params['w_uqc'] = jax.random.normal(keys[8], (d_c_q, n_heads, d_h_c)) * s_q
    params['w_uqr'] = jax.random.normal(keys[9], (d_c_q, n_heads, d_r)) * s_q
  return params


# ---------------------------------------------------------------------------
# 23.1: Sparse top-k MoE layer and load balancing.
# ---------------------------------------------------------------------------
def switch_aux_loss(
    router_probs: jax.Array, top_idx: jax.Array, alpha: float = 0.01
) -> jax.Array:
  """Returns alpha * E * sum(f * P) for softmax router_probs[T, E] and idx."""
  num_experts = router_probs.shape[-1]
  counts = jax.nn.one_hot(top_idx, num_experts, dtype=jnp.float32).sum(
      axis=(0, 1)
  )
  f = counts / jnp.maximum(jnp.sum(counts), 1.0)
  p = jnp.mean(router_probs.astype(jnp.float32), axis=0)
  return jnp.asarray(alpha, dtype=jnp.float32) * num_experts * jnp.sum(f * p)


def update_routing_bias(
    bias: jax.Array, counts: jax.Array, gamma: float = 1e-3
) -> jax.Array:
  """Returns bias - gamma * sign(counts - mean(counts)) outside autograd."""
  counts_f = counts.astype(jnp.float32)
  return bias - gamma * jnp.sign(counts_f - jnp.mean(counts_f))


def moe_forward(
    x: jax.Array,
    params: Mapping[str, Any],
    k: int = 2,
    bias: jax.Array | None = None,
    aux_alpha: float = 0.01,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Dense reference for top-k routed three-matrix SwiGLU experts."""
  w_router = params['w_router']
  w_gate = params['w_gate']
  w_up = params['w_up']
  w_down = params['w_down']
  num_experts = w_router.shape[1]
  if not 1 <= k <= num_experts:
    raise ValueError(f'k={k} must be in [1, {num_experts}]')

  logits = x.astype(jnp.float32) @ w_router.astype(jnp.float32)
  if bias is None:
    probs = jax.nn.softmax(logits, axis=-1)
    scores = probs
    log_weights = logits
  else:
    probs = None
    scores = jax.nn.sigmoid(logits) + bias[None, :]
    log_weights = jax.nn.log_sigmoid(logits)

  _, idx = jax.lax.top_k(scores, k)
  selected = jnp.take_along_axis(log_weights, idx, axis=-1)
  weights = jax.nn.softmax(selected, axis=-1)

  gate = jax.nn.silu(jnp.einsum('td,edf->tef', x, w_gate))
  h = gate * jnp.einsum('td,edf->tef', x, w_up)
  all_y = jnp.einsum('tef,efd->ted', h, w_down)
  y_sel = jnp.take_along_axis(all_y, idx[:, :, None], axis=1)
  y = (y_sel * weights[:, :, None]).sum(axis=1).astype(x.dtype)

  shared = params.get('shared')
  if shared is not None:
    sh = jax.nn.silu(jnp.einsum('td,sdf->tsf', x, shared['w_gate'])) * (
        jnp.einsum('td,sdf->tsf', x, shared['w_up'])
    )
    y = y + jnp.einsum('tsf,sfd->td', sh, shared['w_down']).astype(x.dtype)

  counts = jax.nn.one_hot(idx, num_experts, dtype=jnp.float32).sum(axis=(0, 1))
  if probs is not None:
    loss = switch_aux_loss(probs, idx, alpha=aux_alpha)
  else:
    loss = jnp.float32(0.0)
  return y, {'counts': counts, 'aux_loss': loss}


def moe_param_and_flop_summary(
    d_model: int,
    d_ff_expert: int,
    n_experts: int,
    k: int,
    n_shared: int = 0,
    d_ff_shared: int = 0,
) -> tuple[int, int, float]:
  """Returns (total_ffn_params, active_ffn_params, b_crit_multiplier)."""
  if d_model < 1 or d_ff_expert < 1 or n_experts < 1:
    raise ValueError('d_model, d_ff_expert, and n_experts must be positive')
  if not 1 <= k <= n_experts:
    raise ValueError(f'k={k} must be in [1, {n_experts}]')
  if n_shared < 0 or d_ff_shared < 0:
    raise ValueError('n_shared and d_ff_shared must be nonnegative')
  shared = 3 * n_shared * d_model * d_ff_shared
  total = 3 * n_experts * d_model * d_ff_expert + shared
  active = 3 * k * d_model * d_ff_expert + shared
  return total, active, n_experts / k


def capacity_factor_dispatch(
    top_idx: jax.Array, n_experts: int, capacity_factor: float
) -> tuple[jax.Array, int, int]:
  """After-class stretch: returns (keep_mask[T, k], dropped_count, capacity)."""
  if n_experts < 1 or capacity_factor <= 0.0:
    raise ValueError('n_experts must be >= 1 and capacity_factor > 0')
  t_tokens, k = top_idx.shape
  total = t_tokens * k
  capacity = max(1, math.ceil(capacity_factor * total / n_experts))
  flat = top_idx.reshape(-1)
  one_hot = jax.nn.one_hot(flat, n_experts, dtype=jnp.int32)
  pos_in_expert = jnp.cumsum(one_hot, axis=0) - 1
  assigned_pos = pos_in_expert[jnp.arange(total), flat]
  keep_mask = (assigned_pos < capacity).reshape(t_tokens, k)
  dropped = total - int(jnp.sum(keep_mask))
  return keep_mask, dropped, capacity


# ---------------------------------------------------------------------------
# 23.2: Multi-Head Latent Attention with matrix absorption.
# ---------------------------------------------------------------------------
def _mla_attend_unabsorbed(
    q_c: jax.Array,
    q_r: jax.Array,
    c_kv: jax.Array,
    k_rope: jax.Array,
    params: Mapping[str, jax.Array],
    dtype: jax.typing.DTypeLike,
) -> jax.Array:
  batch, seq_len = c_kv.shape[:2]
  d_h_c = params['w_uk'].shape[2]
  d_r = params['w_kr'].shape[1]
  k_c = jnp.einsum('bsc,hcd->bshd', c_kv, params['w_uk'])
  v_c = jnp.einsum('bsc,hcv->bshv', c_kv, params['w_uv'])
  scale = 1.0 / math.sqrt(d_h_c + d_r)
  scores_c = jnp.einsum(
      'bshd,bthd->bhst', q_c.astype(jnp.float32), k_c.astype(jnp.float32)
  )
  scores_r = jnp.einsum(
      'bshr,btr->bhst',
      q_r.astype(jnp.float32),
      k_rope[:, :, 0, :].astype(jnp.float32),
  )
  scores = (scores_c + scores_r) * scale
  mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))
  scores = jnp.where(mask[None, None, :, :], scores, -jnp.inf)
  attn = jax.nn.softmax(scores, axis=-1).astype(dtype)
  ctx = jnp.einsum('bhst,bthv->bshv', attn, v_c.astype(dtype)).reshape(
      batch, seq_len, -1
  )
  return ctx @ params['w_o']


def mla_prefill_unabsorbed(
    h: jax.Array,
    params: Mapping[str, jax.Array],
    rope_cos: jax.Array,
    rope_sin: jax.Array,
) -> tuple[jax.Array, MlaCache]:
  """Causal MLA prefill returning (out[B, S, D], (c_kv, k_rope))."""
  seq_len = h.shape[1]
  c_kv = rms_norm(h @ params['w_dkv'], params['kv_norm_g'])
  k_r_raw = (h @ params['w_kr'])[:, :, None, :]
  k_rope = apply_rope(k_r_raw, rope_cos, rope_sin)
  if seq_len == 0:
    return jnp.zeros_like(h), (c_kv, k_rope)
  q_c = jnp.einsum('bsd,dhc->bshc', h, params['w_qc'])
  q_r = apply_rope(jnp.einsum('bsd,dhr->bshr', h, params['w_qr']), rope_cos, rope_sin)
  out = _mla_attend_unabsorbed(q_c, q_r, c_kv, k_rope, params, h.dtype)
  return out, (c_kv, k_rope)


def mla_decode_absorbed(
    h_t: jax.Array,
    cache: MlaCache,
    params: Mapping[str, jax.Array],
    rope_cos_t: jax.Array,
    rope_sin_t: jax.Array,
) -> tuple[jax.Array, MlaCache]:
  """Single-step absorbed MLA decode for h_t[B, 1, D]."""
  batch = h_t.shape[0]
  if h_t.shape[1] != 1:
    raise ValueError(f'Expected h_t sequence length 1, got {h_t.shape[1]}')
  cos_t = rope_cos_t if rope_cos_t.ndim == 2 else rope_cos_t[None, :]
  sin_t = rope_sin_t if rope_sin_t.ndim == 2 else rope_sin_t[None, :]
  c_kv_prev, k_rope_prev = cache

  c_new = rms_norm(h_t @ params['w_dkv'], params['kv_norm_g'])
  k_r_new = apply_rope((h_t @ params['w_kr'])[:, :, None, :], cos_t, sin_t)
  c_kv = jnp.concatenate([c_kv_prev, c_new], axis=1)
  k_rope = jnp.concatenate([k_rope_prev, k_r_new], axis=1)

  q_c = jnp.einsum('bd,dhc->bhc', h_t[:, 0, :], params['w_qc'])
  q_r = apply_rope(
      jnp.einsum('bsd,dhr->bshr', h_t, params['w_qr']), cos_t, sin_t
  )[:, 0, :, :]
  q_absorbed = jnp.einsum('bhd,hcd->bhc', q_c, params['w_uk'])

  scale = 1.0 / math.sqrt(params['w_uk'].shape[2] + params['w_kr'].shape[1])
  scores_c = jnp.einsum(
      'bhc,btc->bht', q_absorbed.astype(jnp.float32), c_kv.astype(jnp.float32)
  )
  scores_r = jnp.einsum(
      'bhr,btr->bht',
      q_r.astype(jnp.float32),
      k_rope[:, :, 0, :].astype(jnp.float32),
  )
  attn = jax.nn.softmax((scores_c + scores_r) * scale, axis=-1).astype(h_t.dtype)
  o_latent = jnp.einsum('bht,btc->bhc', attn, c_kv.astype(h_t.dtype))
  o_heads = jnp.einsum('bhc,hcv->bhv', o_latent, params['w_uv']).reshape(
      batch, 1, -1
  )
  return o_heads @ params['w_o'], (c_kv, k_rope)


def mla_kv_bytes_per_token_layer(
    d_c: int, d_r: int, bytes_per_elem: int = 2
) -> int:
  """Returns (d_c + d_r) * bytes_per_elem."""
  if d_c < 0 or d_r < 0 or bytes_per_elem < 1:
    raise ValueError('d_c, d_r must be >= 0 and bytes_per_elem >= 1')
  return (d_c + d_r) * bytes_per_elem


def compare_kv_compression(
    n_h: int,
    n_kv: int,
    d_h: int,
    d_c: int,
    d_r: int,
    bytes_per_elem: int = 2,
) -> dict[str, int | float]:
  """Returns dict with mha_bytes, gqa_bytes, mla_bytes, vs_mha, and vs_gqa."""
  if min(n_h, n_kv, d_h, bytes_per_elem) < 1 or d_c + d_r < 1:
    raise ValueError('Counts must be positive and d_c + d_r >= 1')
  mha_bytes = 2 * n_h * d_h * bytes_per_elem
  gqa_bytes = 2 * n_kv * d_h * bytes_per_elem
  mla_bytes = mla_kv_bytes_per_token_layer(d_c, d_r, bytes_per_elem)
  return {
      'mha_bytes': mha_bytes,
      'gqa_bytes': gqa_bytes,
      'mla_bytes': mla_bytes,
      'vs_mha': mha_bytes / mla_bytes,
      'vs_gqa': gqa_bytes / mla_bytes,
  }


def mla_with_query_compression(
    h: jax.Array,
    params: Mapping[str, jax.Array],
    rope_cos: jax.Array,
    rope_sin: jax.Array,
) -> tuple[jax.Array, MlaCache]:
  """After-class stretch: MLA prefill using low-rank query compression."""
  seq_len = h.shape[1]
  c_kv = rms_norm(h @ params['w_dkv'], params['kv_norm_g'])
  k_rope = apply_rope((h @ params['w_kr'])[:, :, None, :], rope_cos, rope_sin)
  if seq_len == 0:
    return jnp.zeros_like(h), (c_kv, k_rope)
  c_q = rms_norm(h @ params['w_dq'], params['q_norm_g'])
  q_c = jnp.einsum('bsq,qhc->bshc', c_q, params['w_uqc'])
  q_r = apply_rope(
      jnp.einsum('bsq,qhr->bshr', c_q, params['w_uqr']), rope_cos, rope_sin
  )
  out = _mla_attend_unabsorbed(q_c, q_r, c_kv, k_rope, params, h.dtype)
  return out, (c_kv, k_rope)


# ---------------------------------------------------------------------------
# 23.3: RoPE frequency scaling and hybrid sliding-window KV audit.
# ---------------------------------------------------------------------------
def rope_inv_freq(
    d_head: int,
    base: float = 10000.0,
    scale: float = 1.0,
    method: Literal['none', 'pi', 'ntk'] = 'none',
) -> jax.Array:
  """Returns inverse frequencies [d_head // 2] for even d_head > 2, scale > 0."""
  if d_head <= 2 or d_head % 2 != 0:
    raise ValueError('d_head must be an even integer greater than 2')
  if base <= 0.0 or scale <= 0.0:
    raise ValueError('base and scale must be positive')
  idx = jnp.arange(0, d_head, 2, dtype=jnp.float32)
  log_base = math.log(base)
  if method == 'none':
    return jnp.exp((-idx / d_head) * log_base).astype(jnp.float32)
  if method == 'pi':
    return (jnp.exp((-idx / d_head) * log_base) / scale).astype(jnp.float32)
  if method == 'ntk':
    log_scaled_base = log_base + (d_head / (d_head - 2)) * math.log(scale)
    return jnp.exp((-idx / d_head) * log_scaled_base).astype(jnp.float32)
  raise ValueError(f'Unknown RoPE scaling method: {method}')


def sliding_window_causal_mask(seq_len: int, window_size: int) -> jax.Array:
  """Returns boolean [seq_len, seq_len] where 0 <= q - k < window_size."""
  if seq_len < 0 or window_size < 1:
    raise ValueError('seq_len must be >= 0 and window_size >= 1')
  q = jnp.arange(seq_len, dtype=jnp.int32)[:, None]
  k = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
  diff = q - k
  return (diff >= 0) & (diff < window_size)


def hybrid_kv_cache_bytes(
    n_local: int,
    n_global: int,
    window_size: int,
    seq_len: int,
    bytes_per_tok_layer: int,
) -> int:
  """Returns total KV bytes with local layers capped at min(seq_len, window)."""
  if min(n_local, n_global, window_size, seq_len, bytes_per_tok_layer) < 0:
    raise ValueError('All counts and sizes must be nonnegative')
  return (
      n_local * min(seq_len, window_size) + n_global * seq_len
  ) * bytes_per_tok_layer


def zigzag_ring_partition(seq_len: int, n_ranks: int) -> list[list[int]]:
  """After-class stretch: pairs early and late chunks for balanced causal work."""
  if n_ranks < 1 or seq_len % (2 * n_ranks) != 0:
    raise ValueError('n_ranks must be >= 1 and seq_len divisible by 2 * n_ranks')
  chunk = seq_len // (2 * n_ranks)
  partitions: list[list[int]] = []
  for rank in range(n_ranks):
    early = range(rank * chunk, (rank + 1) * chunk)
    late_start = (2 * n_ranks - 1 - rank) * chunk
    late = range(late_start, late_start + chunk)
    partitions.append(list(early) + list(late))
  return partitions


# ---------------------------------------------------------------------------
# 23.4: Image patch projector and prefix-LM multimodal fusion.
# ---------------------------------------------------------------------------
def patchify(images: jax.Array, patch_size: int) -> jax.Array:
  """Reshapes [B, H, W, C] into row-major patches [B, (H//P)*(W//P), P*P*C]."""
  if images.ndim != 4 or patch_size < 1:
    raise ValueError('Expected [B, H, W, C] images and positive patch_size')
  batch, height, width, channels = images.shape
  if height % patch_size != 0 or width % patch_size != 0:
    raise ValueError(f'Image ({height}, {width}) not divisible by {patch_size}')
  gh, gw = height // patch_size, width // patch_size
  patches = images.reshape(batch, gh, patch_size, gw, patch_size, channels)
  patches = patches.transpose(0, 1, 3, 2, 4, 5)
  return patches.reshape(batch, gh * gw, patch_size * patch_size * channels)


def mlp_projector(
    vis_feats: jax.Array,
    w1: jax.Array,
    b1: jax.Array,
    w2: jax.Array,
    b2: jax.Array,
) -> jax.Array:
  """Applies a 2-layer GELU MLP mapping [B, N_p, d_vis] to [B, N_p, d_llm]."""
  return jax.nn.gelu(vis_feats @ w1 + b1) @ w2 + b2


def prefix_lm_mask(seq_len: int, prefix_len: int) -> jax.Array:
  """Returns boolean [seq_len, seq_len] with (k <= q) | (k < prefix_len)."""
  if seq_len < 0 or not 0 <= prefix_len <= seq_len:
    raise ValueError('Require seq_len >= 0 and 0 <= prefix_len <= seq_len')
  q = jnp.arange(seq_len, dtype=jnp.int32)[:, None]
  k = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
  return (k <= q) | (k < prefix_len)


def build_multimodal_inputs(
    img_embeds: jax.Array,
    prompt_embeds: jax.Array,
    suffix_embeds: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Concatenates [img, prompt, suffix] and returns (x, mask, loss_mask)."""
  if img_embeds.ndim != 3 or prompt_embeds.ndim != 3 or suffix_embeds.ndim != 3:
    raise ValueError('Expected 3D embeddings [B, S, D]')
  batch = img_embeds.shape[0]
  d_model = img_embeds.shape[2]
  if prompt_embeds.shape[0] != batch or suffix_embeds.shape[0] != batch:
    raise ValueError('Batch sizes must match')
  if prompt_embeds.shape[2] != d_model or suffix_embeds.shape[2] != d_model:
    raise ValueError('Embedding widths must match')
  x = jnp.concatenate([img_embeds, prompt_embeds, suffix_embeds], axis=1)
  prefix_len = img_embeds.shape[1] + prompt_embeds.shape[1]
  suffix_len = suffix_embeds.shape[1]
  mask = prefix_lm_mask(prefix_len + suffix_len, prefix_len)
  loss_mask = jnp.concatenate(
      [
          jnp.zeros((batch, prefix_len), dtype=jnp.float32),
          jnp.ones((batch, suffix_len), dtype=jnp.float32),
      ],
      axis=1,
  )
  return x, mask, loss_mask


def pixel_shuffle_2x2(
    tokens: jax.Array, grid_h: int, grid_w: int
) -> jax.Array:
  """After-class stretch: folds 2x2 spatial groups into 4*D feature width."""
  if grid_h % 2 != 0 or grid_w % 2 != 0 or grid_h < 2 or grid_w < 2:
    raise ValueError('grid_h and grid_w must be positive even integers')
  batch, n_tokens, width = tokens.shape
  if n_tokens != grid_h * grid_w:
    raise ValueError(f'Expected {grid_h * grid_w} tokens, got {n_tokens}')
  folded = tokens.reshape(batch, grid_h // 2, 2, grid_w // 2, 2, width)
  folded = folded.transpose(0, 1, 3, 2, 4, 5)
  return folded.reshape(batch, (grid_h // 2) * (grid_w // 2), 4 * width)
