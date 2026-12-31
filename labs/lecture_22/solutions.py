"""Lecture 22: reference solutions for speculative decoding and quantization."""

from collections.abc import Callable, Mapping, Sequence
import math
from typing import Any, Literal, NamedTuple, TypeVar

import jax
import jax.numpy as jnp
import numpy as np

_Tree = TypeVar('_Tree')

# Attention and MLP projection keys matching the Lecture 7 model pytree.
PROJECTION_KEYS = frozenset(
    {'wq', 'wk', 'wv', 'wo', 'w_gate', 'w_up', 'w_down'}
)


class KVCache(NamedTuple):
  """Static-shape single-sequence (or batched) KV cache."""

  k: jax.Array
  v: jax.Array
  pos: jax.Array


class QuantizedWeight(NamedTuple):
  """Unpacked symmetric int8 tensor paired with float32 group scales."""

  q: jax.Array
  scales: jax.Array


class QuantModelSpec(NamedTuple):
  """Analytical model specification for quantized/speculative rooflines."""

  n_params: int
  n_layers: int
  n_q: int
  n_kv: int
  d_head: int


class QuantHardware(NamedTuple):
  """Single-chip HBM bandwidth and capacity."""

  hbm_bw: float
  hbm_bytes: int


class SpecQuantConfig(NamedTuple):
  """Joint quantization and speculative-decoding candidate configuration."""

  name: str
  w_bits: int
  kv_bits: int
  compute_peak_flops: float
  group_size: int | None = 128
  gamma: int = 0
  alpha: float = 0.0
  draft_itl_s: float = 0.0
  draft_weight_bytes: int = 0
  draft_kv_bytes_per_tok: int = 0
  n_chips: int = 1
  ppl_delta: float = 0.0
  ppl_source: Literal['measured', 'example'] = 'example'


class CandidateResult(NamedTuple):
  """Modeled serving metrics paired with perplexity provenance."""

  name: str
  itl_s: float
  tok_per_s: float
  chip_sec_per_tok: float
  total_hbm_bytes: float
  b_crit: float
  ppl_delta: float
  ppl_source: Literal['measured', 'example']


# ---------------------------------------------------------------------------
# 22.1: Accept/resample rule and speculative speedup analytics.
# ---------------------------------------------------------------------------
def residual_distribution(p: jax.Array, q: jax.Array) -> jax.Array:
  """Returns normalized max(0, p - q) in float32; falls back to p when Z == 0."""
  p_f = jnp.asarray(p, dtype=jnp.float32)
  q_f = jnp.asarray(q, dtype=jnp.float32)
  residual = jnp.maximum(0.0, p_f - q_f)
  mass = jnp.sum(residual, axis=-1, keepdims=True)
  norm = residual / jnp.where(mass > 0.0, mass, 1.0)
  return jnp.where(mass > 0.0, norm, p_f)


def verify_draft_tokens(
    draft_ids: jax.Array,
    p_probs: jax.Array,
    q_probs: jax.Array,
    u_draws: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Verifies gamma drafts with strict `<` and returns (n_acc, next_dist)."""
  draft_ids = jnp.asarray(draft_ids, dtype=jnp.int32)
  p_probs = jnp.asarray(p_probs, dtype=jnp.float32)
  q_probs = jnp.asarray(q_probs, dtype=jnp.float32)
  u_draws = jnp.asarray(u_draws, dtype=jnp.float32)
  gamma = draft_ids.shape[0]
  idx = (jnp.arange(gamma), draft_ids)
  p_at_d = p_probs[idx]
  q_at_d = q_probs[idx]
  ratio = p_at_d / jnp.where(q_at_d > 0.0, q_at_d, 1.0)
  accepted = (q_at_d > 0.0) & (u_draws < jnp.minimum(1.0, ratio))
  n_acc = jnp.sum(jnp.cumprod(accepted.astype(jnp.int32)), dtype=jnp.int32)
  # Pad q with zeros so the all-accepted case returns the bonus target law.
  q_pad = jnp.concatenate([q_probs, jnp.zeros_like(p_probs[-1:])], axis=0)
  return n_acc, residual_distribution(p_probs[n_acc], q_pad[n_acc])


def expected_tokens_per_step(alpha: float, gamma: int) -> float:
  """Returns (1 - alpha^(gamma + 1)) / (1 - alpha), or gamma + 1 at alpha=1."""
  if not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0):
    raise ValueError('alpha must be in [0, 1]')
  if gamma < 0:
    raise ValueError('gamma must be nonnegative')
  if abs(alpha - 1.0) < 1e-12:
    return float(gamma + 1)
  return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def speculative_speedup(
    alpha: float, gamma: int, cost_ratio: float, verify_ratio: float = 1.0
) -> float:
  """Returns idealized E[#tokens] / (gamma * cost_ratio + verify_ratio)."""
  if cost_ratio < 0.0 or verify_ratio <= 0.0:
    raise ValueError('cost_ratio must be >= 0 and verify_ratio > 0')
  return expected_tokens_per_step(alpha, gamma) / (
      gamma * cost_ratio + verify_ratio
  )


def optimal_gamma(
    alpha: float, cost_ratio: float, max_gamma: int = 16
) -> int:
  """Returns integer gamma in [0, max_gamma] maximizing speculative_speedup."""
  if max_gamma < 0:
    raise ValueError('max_gamma must be nonnegative')
  return max(
      range(max_gamma + 1),
      key=lambda g: speculative_speedup(alpha, g, cost_ratio),
  )


def verify_marginal_exactness(
    p: jax.Array, q: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """After-class stretch: returns (emitted_dist, max_abs_error) vs target p."""
  p_f = jnp.asarray(p, dtype=jnp.float32)
  q_f = jnp.asarray(q, dtype=jnp.float32)
  accepted = jnp.minimum(p_f, q_f)
  reject_prob = 1.0 - jnp.sum(accepted, axis=-1, keepdims=True)
  emitted = accepted + reject_prob * residual_distribution(p_f, q_f)
  return emitted, jnp.max(jnp.abs(emitted - p_f))


# ---------------------------------------------------------------------------
# 22.2: Speculative decoding loop with KV rollback and parity test.
# ---------------------------------------------------------------------------
ModelFn = Callable[[jax.Array, Any], tuple[jax.Array, Any]]


def _logits_to_probs(logits: jax.Array, temperature: float) -> jax.Array:
  z = logits.astype(jnp.float32)
  t = jnp.asarray(temperature, dtype=jnp.float32)
  greedy = jax.nn.one_hot(z.argmax(-1), z.shape[-1], dtype=jnp.float32)
  return jnp.where(
      t == 0.0, greedy, jax.nn.softmax(z / jnp.where(t > 0.0, t, 1.0), axis=-1)
  )


def _draw_categorical(key: jax.Array, dist: jax.Array) -> jax.Array:
  return jax.random.categorical(
      key, jnp.log(dist), mode='high'
  ).astype(jnp.int32)


def speculative_round(
    target_fn: ModelFn,
    draft_fn: ModelFn,
    t_cache: Any,
    d_cache: Any,
    last_tok: int | jax.Array,
    key: jax.Array,
    gamma: int,
    temperature: float = 1.0,
) -> tuple[jax.Array, jax.Array, Any, Any]:
  """Runs one speculative round for gamma >= 1 with lax.cond draft catch-up."""
  if gamma < 1:
    raise ValueError('Use ordinary decoding for zero lookahead')
  if isinstance(temperature, (int, float)) and temperature < 0.0:
    raise ValueError('temperature must be nonnegative')

  def draft_body(carry: tuple[jax.Array, Any], k: jax.Array):
    tok, cache = carry
    logits, cache = draft_fn(tok[None, None], cache)
    q = _logits_to_probs(logits[0, 0], temperature)
    nxt = _draw_categorical(k, q)
    return (nxt, cache), (nxt, q)

  last_arr = jnp.asarray(last_tok, dtype=jnp.int32)
  keys = jax.random.split(key, gamma + 2)
  (_, dc), (drafts, q_probs) = jax.lax.scan(
      draft_body, (last_arr, d_cache), keys[:gamma]
  )
  inputs = jnp.concatenate([last_arr[None], drafts], axis=0)
  logits, tc = target_fn(inputs[None, :], t_cache)
  p_probs = _logits_to_probs(logits[0], temperature)
  u_draws = jax.random.uniform(keys[gamma], (gamma,), dtype=jnp.float32)
  n_acc, dist = verify_draft_tokens(drafts, p_probs, q_probs, u_draws)
  corr_tok = _draw_categorical(keys[gamma + 1], dist)

  # The scan consumed last_tok and drafts[:-1], not drafts[-1].
  dc = jax.lax.cond(
      n_acc == gamma,
      lambda c: draft_fn(drafts[-1][None, None], c)[1],
      lambda c: c,
      dc,
  )
  pos = t_cache.pos + jnp.int32(1) + n_acc
  emitted = jnp.full((gamma + 1,), -1, dtype=jnp.int32)
  kept = jnp.where(jnp.arange(gamma) < n_acc, drafts, -1)
  emitted = emitted.at[:gamma].set(kept).at[n_acc].set(corr_tok)
  return emitted, n_acc, tc._replace(pos=pos), dc._replace(pos=pos)


def _check_cache_capacity(cache: Any, required: int, label: str) -> None:
  if hasattr(cache, 'k') and cache.k.ndim >= 3 and cache.k.size > 0:
    if cache.k.shape[2] < required:
      raise ValueError(
          f'{label} max_len={cache.k.shape[2]} is smaller than required '
          f'capacity {required}'
      )


def speculative_generate(
    target_fn: ModelFn,
    draft_fn: ModelFn,
    prompt_ids: jax.typing.ArrayLike,
    max_new_tokens: int,
    gamma: int,
    key: jax.Array,
    temperature: float = 1.0,
    *,
    t_cache: Any = None,
    d_cache: Any = None,
) -> tuple[jax.Array, float, int]:
  """Generates max_new_tokens and returns (tokens, accept_rate, target_calls)."""
  prompt = jnp.asarray(prompt_ids, dtype=jnp.int32)
  if prompt.ndim != 1 or prompt.shape[0] < 1:
    raise ValueError('prompt_ids must be a nonempty 1D sequence')
  if max_new_tokens < 0 or gamma < 0 or temperature < 0.0:
    raise ValueError('max_new_tokens, gamma, and temperature must be >= 0')
  if max_new_tokens == 0:
    return jnp.empty((0,), dtype=jnp.int32), 0.0, 0

  prompt_len = int(prompt.shape[0])
  required = (prompt_len - 1) + (max_new_tokens - 1) + (gamma + 1)
  if t_cache is None:
    t_cache = KVCache(
        jnp.zeros((0, 1, required, 0, 0), dtype=jnp.float32),
        jnp.zeros((0, 1, required, 0, 0), dtype=jnp.float32),
        jnp.int32(0),
    )
  if d_cache is None:
    d_cache = KVCache(
        jnp.zeros((0, 1, required, 0, 0), dtype=jnp.float32),
        jnp.zeros((0, 1, required, 0, 0), dtype=jnp.float32),
        jnp.int32(0),
    )
  _check_cache_capacity(t_cache, required, 't_cache')
  _check_cache_capacity(d_cache, required, 'd_cache')

  if prompt_len > 1:
    prefix = prompt[:-1][None, :]
    _, t_cache = target_fn(prefix, t_cache)
    if gamma > 0:
      _, d_cache = draft_fn(prefix, d_cache)

  last_tok = prompt[-1]
  generated: list[int] = []
  total_accepted = 0
  total_drafted = 0
  target_calls = 0

  while len(generated) < max_new_tokens:
    key, round_key = jax.random.split(key)
    if gamma == 0:
      logits, t_cache = target_fn(last_tok[None, None], t_cache)
      probs = _logits_to_probs(logits[0, 0], temperature)
      nxt = _draw_categorical(round_key, probs)
      generated.append(int(nxt))
      last_tok = nxt
      target_calls += 1
    else:
      emitted, n_acc, t_cache, d_cache = speculative_round(
          target_fn, draft_fn, t_cache, d_cache, last_tok, round_key, gamma,
          temperature=temperature,
      )
      k_acc = int(n_acc)
      for i in range(k_acc + 1):
        generated.append(int(emitted[i]))
      last_tok = emitted[k_acc]
      total_accepted += k_acc
      total_drafted += gamma
      target_calls += 1

  accept_rate = total_accepted / total_drafted if total_drafted > 0 else 0.0
  return jnp.array(generated[:max_new_tokens], dtype=jnp.int32), accept_rate, target_calls


def chi_squared_parity_test(
    spec_counts: jax.typing.ArrayLike, target_probs: jax.typing.ArrayLike
) -> tuple[float, int]:
  """Computes Pearson's chi-squared statistic and df with pre-count bin pooling."""
  counts = np.asarray(spec_counts, dtype=np.float64)
  probs = np.asarray(target_probs, dtype=np.float64)
  if counts.ndim != 1 or probs.ndim != 1 or counts.shape != probs.shape:
    raise ValueError('spec_counts and target_probs must be matching 1D arrays')
  if counts.size == 0 or np.any(counts < 0.0) or np.any(probs < 0.0):
    raise ValueError('Counts and probabilities must be nonempty and nonnegative')
  if abs(float(probs.sum()) - 1.0) > 1e-4:
    raise ValueError('target_probs must sum to 1')
  total = float(counts.sum())
  if total <= 0.0:
    raise ValueError('Total observed count must be positive')
  if np.any((probs == 0.0) & (counts > 0.0)):
    raise ValueError('Observed positive count in a zero-probability bin')

  pos_idx = [int(i) for i in np.flatnonzero(probs > 0.0)]
  expected = total * probs[pos_idx]
  small = [pos_idx[i] for i, e in enumerate(expected) if e < 5.0]
  groups = [[pos_idx[i]] for i, e in enumerate(expected) if e >= 5.0]
  group_exp = [float(e) for e in expected if e >= 5.0]

  if small:
    small_exp = float(sum(total * probs[i] for i in small))
    if small_exp < 5.0 and groups:
      best = max(
          range(len(group_exp)), key=lambda j: (group_exp[j], -groups[j][0])
      )
      groups[best].extend(small)
      group_exp[best] += small_exp
    else:
      groups.append(small)
      group_exp.append(small_exp)

  if len(groups) < 2:
    raise ValueError(
        'Fewer than two usable pooled bins; use an exact multinomial test'
    )

  chi2 = sum(
      (float(counts[g].sum()) - e) ** 2 / e for g, e in zip(groups, group_exp)
  )
  return float(chi2), len(groups) - 1


def ngram_prompt_lookup_drafter(
    history: Sequence[int], n: int, gamma: int
) -> list[int]:
  """After-class stretch: proposes up to gamma tokens after latest n-gram hit."""
  if n < 1 or gamma < 0:
    raise ValueError('n must be >= 1 and gamma >= 0')
  if gamma == 0 or len(history) < n + 1:
    return []
  suffix = tuple(history[-n:])
  for start in range(len(history) - n - 1, -1, -1):
    if tuple(history[start : start + n]) == suffix:
      return list(history[start + n : start + n + gamma])
  return []


# ---------------------------------------------------------------------------
# 22.3: Symmetric and group-wise INT8/INT4 quantization and STE.
# ---------------------------------------------------------------------------
def quantize_symmetric(
    w: jax.Array, bits: int, group_size: int | None = None
) -> tuple[jax.Array, jax.Array]:
  """Quantizes w[in_dim, out_dim] into (int8 q, float32 scales[in//g, out])."""
  if w.ndim != 2:
    raise ValueError(f'Expected 2D weight matrix [in_dim, out_dim], got {w.shape}')
  if not 2 <= bits <= 8:
    raise ValueError('bits must be in [2, 8]')
  in_dim, out_dim = w.shape
  g = in_dim if group_size is None else group_size
  if g <= 0 or in_dim % g != 0:
    raise ValueError(f'group_size={g} must divide in_dim={in_dim}')
  q_max = (1 << (bits - 1)) - 1
  grouped = w.astype(jnp.float32).reshape(in_dim // g, g, out_dim)
  scales = jnp.maximum(jnp.max(jnp.abs(grouped), axis=1) / q_max, 1e-8).astype(
      jnp.float32
  )
  q = jnp.clip(jnp.round(grouped / scales[:, None, :]), -q_max, q_max)
  return q.reshape(w.shape).astype(jnp.int8), scales


def dequantize_symmetric(
    q: jax.Array, scales: jax.Array, dtype: jax.typing.DTypeLike = jnp.float32
) -> jax.Array:
  """Reconstructs w_hat matching q.shape from int8 q and group scales."""
  if q.ndim != 2 or scales.ndim != 2:
    raise ValueError('Expected 2D q and scales')
  if q.shape[1] != scales.shape[1] or q.shape[0] % scales.shape[0] != 0:
    raise ValueError(f'Incompatible shapes q={q.shape}, scales={scales.shape}')
  g = q.shape[0] // scales.shape[0]
  expanded = jnp.repeat(scales.astype(jnp.float32), g, axis=0)
  return (q.astype(jnp.float32) * expanded).astype(dtype)


def fake_quant_ste(
    w: jax.Array, bits: int, group_size: int | None = None
) -> jax.Array:
  """Applies w + stop_gradient(w_hat - w) with identity gradient w.r.t. w."""
  q, scales = quantize_symmetric(w, bits, group_size)
  w_hat = dequantize_symmetric(q, scales, dtype=w.dtype)
  return w + jax.lax.stop_gradient(w_hat - w)


def quantize_linear_pytree(
    params: _Tree, bits: int, group_size: int | None = 128
) -> Any:
  """Quantizes 2D and stacked 3D projection leaves matching PROJECTION_KEYS."""

  def _transform(path: tuple[Any, ...], leaf: Any) -> Any:
    if not path or not isinstance(path[-1], jax.tree_util.DictKey):
      return leaf
    if path[-1].key not in PROJECTION_KEYS or not isinstance(leaf, jax.Array):
      return leaf
    if leaf.ndim == 2:
      return QuantizedWeight(*quantize_symmetric(leaf, bits, group_size))
    if leaf.ndim == 3:
      q, scales = jax.vmap(lambda m: quantize_symmetric(m, bits, group_size))(
          leaf
      )
      return QuantizedWeight(q, scales)
    return leaf

  return jax.tree_util.tree_map_with_path(_transform, params)


def effective_bits_per_weight(
    bits: int,
    group_size: int | None,
    scale_bits: int = 16,
    symmetric: bool = True,
) -> float:
  """Returns effective storage bits/weight including scale (and zero-point)."""
  if bits < 1 or scale_bits < 0:
    raise ValueError('bits must be >= 1 and scale_bits >= 0')
  if group_size is None:
    return float(bits)
  if group_size < 1:
    raise ValueError('group_size must be positive')
  n_meta = 1 if symmetric else 2
  return float(bits) + (n_meta * scale_bits) / group_size


def smoothquant_scale(
    activations: jax.Array, weights: jax.Array, alpha: float = 0.5
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """After-class stretch: returns (scale, scaled_activations, scaled_weights)."""
  if not 0.0 <= alpha <= 1.0:
    raise ValueError('alpha must be in [0, 1]')
  if weights.ndim != 2 or activations.shape[-1] != weights.shape[0]:
    raise ValueError('Incompatible activation and weight shapes')
  act_axes = tuple(range(activations.ndim - 1))
  act_max = jnp.maximum(
      jnp.max(jnp.abs(activations.astype(jnp.float32)), axis=act_axes), 1e-8
  )
  w_max = jnp.maximum(
      jnp.max(jnp.abs(weights.astype(jnp.float32)), axis=1), 1e-8
  )
  scale = jnp.maximum((act_max**alpha) / (w_max ** (1.0 - alpha)), 1e-8)
  return scale, activations / scale, weights * scale[:, None]


# ---------------------------------------------------------------------------
# 22.4: Quality-latency-memory Pareto table and recommender.
# ---------------------------------------------------------------------------
def quantized_decode_step(
    model: QuantModelSpec,
    hw: QuantHardware,
    w_bits: int,
    kv_bits: int,
    compute_peak_flops: float,
    batch: int,
    seq_len: int,
    group_size: int | None = 128,
) -> tuple[float, float, float, float]:
  """Returns (itl_s, tok_per_s, total_hbm_bytes, b_crit) for one decode step."""
  if batch < 1 or seq_len < 0 or kv_bits < 1:
    raise ValueError('Invalid batch, seq_len, or kv_bits')
  if compute_peak_flops <= 0.0 or hw.hbm_bw <= 0.0:
    raise ValueError('Hardware rates must be positive')
  eff_w_bytes = effective_bits_per_weight(w_bits, group_size) / 8.0
  kv_elem_bytes = kv_bits / 8.0
  weight_bytes = model.n_params * eff_w_bytes
  kv_bytes = (
      2 * model.n_layers * batch * seq_len * model.n_kv * model.d_head
      * kv_elem_bytes
  )
  total_hbm_bytes = weight_bytes + kv_bytes
  t_math = (
      2.0 * model.n_params * batch
      + 4.0 * model.n_layers * batch * seq_len * model.n_q * model.d_head
  ) / compute_peak_flops
  t_hbm = total_hbm_bytes / hw.hbm_bw
  itl_s = max(t_math, t_hbm)
  tok_per_s = batch / itl_s
  b_crit = (compute_peak_flops / hw.hbm_bw) * (eff_w_bytes / 2.0)
  return itl_s, tok_per_s, total_hbm_bytes, b_crit


def joint_spec_quant_metrics(
    model: QuantModelSpec,
    hw: QuantHardware,
    cfg: SpecQuantConfig,
    batch: int,
    seq_len: int,
) -> CandidateResult:
  """Models joint quantization + speculative decoding including draft catch-up."""
  if batch < 1 or seq_len < 0 or cfg.gamma < 0 or cfg.n_chips < 1:
    raise ValueError('Invalid batch, seq_len, gamma, or n_chips')
  eff_w_bytes = effective_bits_per_weight(cfg.w_bits, cfg.group_size) / 8.0
  kv_elem_bytes = cfg.kv_bits / 8.0
  eff_seq = seq_len + (cfg.gamma + 1 if cfg.gamma > 0 else 0)
  verify_tokens = batch * (cfg.gamma + 1)
  weight_bytes = model.n_params * eff_w_bytes
  kv_bytes = (
      2 * model.n_layers * batch * eff_seq * model.n_kv * model.d_head
      * kv_elem_bytes
  )
  t_math = (
      2.0 * model.n_params * verify_tokens
      + 4.0 * model.n_layers * batch * eff_seq * (cfg.gamma + 1)
      * model.n_q * model.d_head
  ) / cfg.compute_peak_flops
  t_hbm = (weight_bytes + kv_bytes) / hw.hbm_bw
  target_round_s = max(t_math, t_hbm)

  if cfg.gamma > 0:
    draft_round_s = (cfg.gamma + cfg.alpha ** cfg.gamma) * cfg.draft_itl_s
    draft_hbm = (
        cfg.draft_weight_bytes + batch * eff_seq * cfg.draft_kv_bytes_per_tok
    )
    e_tok = expected_tokens_per_step(cfg.alpha, cfg.gamma)
  else:
    draft_round_s = 0.0
    draft_hbm = 0.0
    e_tok = 1.0

  itl_s = (target_round_s + draft_round_s) / e_tok
  tok_per_s = batch / itl_s
  b_crit = (cfg.compute_peak_flops / hw.hbm_bw) * (eff_w_bytes / 2.0)
  return CandidateResult(
      name=cfg.name,
      itl_s=itl_s,
      tok_per_s=tok_per_s,
      chip_sec_per_tok=cfg.n_chips / tok_per_s,
      total_hbm_bytes=weight_bytes + kv_bytes + draft_hbm,
      b_crit=b_crit,
      ppl_delta=cfg.ppl_delta,
      ppl_source=cfg.ppl_source,
  )


def recommend_config(
    candidates: Sequence[CandidateResult],
    max_itl_s: float,
    max_hbm_bytes: float,
    max_ppl_delta: float,
) -> CandidateResult | None:
  """Returns lowest chip_sec_per_tok candidate meeting all three SLO caps."""
  feasible: list[CandidateResult] = []
  for cand in candidates:
    if cand.ppl_source not in ('measured', 'example'):
      raise ValueError(f'Unknown ppl_source: {cand.ppl_source}')
    if (
        cand.itl_s <= max_itl_s
        and cand.total_hbm_bytes <= max_hbm_bytes
        and cand.ppl_delta <= max_ppl_delta
    ):
      feasible.append(cand)
  if not feasible:
    return None
  return min(feasible, key=lambda c: (c.chip_sec_per_tok, c.itl_s))


def sensitivity_per_layer_table(
    weights_by_layer: Mapping[str, jax.Array],
    activations_by_layer: Mapping[str, jax.Array],
    bits: int,
    group_size: int | None = None,
) -> list[dict[str, Any]]:
  """After-class stretch: ranks layers by relative output Frobenius error."""
  rows: list[dict[str, Any]] = []
  for name, w in weights_by_layer.items():
    q, scales = quantize_symmetric(w, bits, group_size)
    w_hat = dequantize_symmetric(q, scales, dtype=jnp.float32)
    w_f = w.astype(jnp.float32)
    x_f = activations_by_layer[name].astype(jnp.float32)
    rel_w = float(
        jnp.linalg.norm(w_f - w_hat) / jnp.maximum(jnp.linalg.norm(w_f), 1e-12)
    )
    y = x_f @ w_f
    y_hat = x_f @ w_hat
    rel_y = float(
        jnp.linalg.norm(y - y_hat) / jnp.maximum(jnp.linalg.norm(y), 1e-12)
    )
    rows.append({
        'layer': name,
        'rel_weight_err': rel_w,
        'rel_output_err': rel_y,
    })
  return sorted(rows, key=lambda r: r['rel_output_err'], reverse=True)
