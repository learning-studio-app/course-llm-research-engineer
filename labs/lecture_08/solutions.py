"""Lecture 8: reference solutions for scaling laws, Chinchilla and muP."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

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
  """Frozen v2 Transformer configuration matching Lecture 7's schema."""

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


def _leaf_key(path: tuple[Any, ...]) -> Any:
  entry = path[-1]
  if isinstance(entry, jax.tree_util.DictKey):
    return entry.key
  return None


# 8.1: IsoFLOP parabola fitting and parametric L(N, D) fit.
def fit_isoflop_vertex(
    ns: jax.typing.ArrayLike, losses: jax.typing.ArrayLike
) -> tuple[float, float]:
  """Fits c2*u^2 + c1*u + c0 to (u = log(N), L) and returns (n_opt, min_loss)."""
  n_arr = np.asarray(ns, dtype=np.float64)
  y = np.asarray(losses, dtype=np.float64)
  if n_arr.ndim != 1 or n_arr.size < 3 or y.shape != n_arr.shape:
    raise ValueError('Expected 1D arrays of equal length >= 3')
  if np.any(n_arr <= 0.0):
    raise ValueError('Model sizes ns must be strictly positive')
  u = np.log(n_arr)
  u_mean = float(np.mean(u))
  uc = u - u_mean
  design = np.stack([uc * uc, uc, np.ones_like(uc)], axis=1)
  coeffs, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
  c2, c1, c0 = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
  if c2 <= 0.0:
    raise ValueError(f'Expected upward-opening parabola (c2 > 0), got {c2}')
  uc_opt = -c1 / (2.0 * c2)
  min_loss = float(c2 * uc_opt * uc_opt + c1 * uc_opt + c0)
  n_opt = float(math.exp(u_mean + uc_opt))
  return n_opt, min_loss


def fit_isoflop_power_law(
    budgets_c: jax.typing.ArrayLike, n_opts: jax.typing.ArrayLike
) -> tuple[float, float]:
  """Fits log(N_opt) = a * log(C) + log(k) and returns (a, k)."""
  c = np.asarray(budgets_c, dtype=np.float64)
  n = np.asarray(n_opts, dtype=np.float64)
  if c.ndim != 1 or c.size < 2 or n.shape != c.shape:
    raise ValueError('Expected 1D arrays of equal length >= 2')
  if np.any(c <= 0.0) or np.any(n <= 0.0):
    raise ValueError('budgets_c and n_opts must be strictly positive')
  x = np.log(c)
  y = np.log(n)
  x_mean = float(np.mean(x))
  xc = x - x_mean
  design = np.stack([xc, np.ones_like(xc)], axis=1)
  coeffs, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
  a, intercept = float(coeffs[0]), float(coeffs[1])
  log_k = intercept - a * x_mean
  return a, float(math.exp(log_k))


def chinchilla_loss(
    n: jax.typing.ArrayLike,
    d: jax.typing.ArrayLike,
    E: float,
    A: float,
    B: float,
    alpha: float,
    beta: float,
) -> jax.Array:
  """Evaluates E + A * n**(-alpha) + B * d**(-beta)."""
  n32 = jnp.asarray(n, dtype=jnp.float32)
  d32 = jnp.asarray(d, dtype=jnp.float32)
  return (
      E
      + A * jnp.exp(-alpha * jnp.log(n32))
      + B * jnp.exp(-beta * jnp.log(d32))
  )


def fit_chinchilla_parametric(
    ns: jax.typing.ArrayLike,
    ds: jax.typing.ArrayLike,
    losses: jax.typing.ArrayLike,
    steps: int = 2000,
    num_restarts: int = 5,
    seed: int = 0,
) -> tuple[float, float, float, float, float]:
  """Fits (E, A, B, alpha, beta) in log-loss space with Huber loss (delta=1e-3)."""
  log_n = np.log(np.asarray(ns, dtype=np.float64)).ravel()
  log_d = np.log(np.asarray(ds, dtype=np.float64)).ravel()
  loss_arr = np.asarray(losses, dtype=np.float64).ravel()
  log_l = jnp.asarray(np.log(loss_arr), dtype=jnp.float32)

  # Center log_n and log_d so intercept terms are orthogonal to (alpha, beta).
  u_mean = float(np.mean(log_n))
  v_mean = float(np.mean(log_d))
  u = jnp.asarray(log_n - u_mean, dtype=jnp.float32)
  v = jnp.asarray(log_d - v_mean, dtype=jnp.float32)

  min_loss = float(np.min(loss_arr))
  base_init = jnp.array(
      [
          math.log(max(min_loss * 0.7, 1e-6)),
          math.log(max(min_loss * 0.2, 1e-6)),
          math.log(max(min_loss * 0.2, 1e-6)),
          -0.87,  # softplus(-0.87) ≈ 0.35
          -1.05,  # softplus(-1.05) ≈ 0.30
      ],
      dtype=jnp.float32,
  )
  jitter = (
      jax.random.normal(jax.random.key(seed), (num_restarts, 5), jnp.float32)
      * 0.2
  )
  inits = base_init[None, :] + jitter

  schedule = optax.cosine_decay_schedule(
      init_value=0.05, decay_steps=max(steps, 1), alpha=2e-3
  )
  tx = optax.adam(learning_rate=schedule)

  def huber_obj(theta: jax.Array) -> jax.Array:
    e, a_c, b_c, raw_a, raw_b = theta[0], theta[1], theta[2], theta[3], theta[4]
    alpha = jax.nn.softplus(raw_a)
    beta = jax.nn.softplus(raw_b)
    terms = jnp.stack(
        jnp.broadcast_arrays(e, a_c - alpha * u, b_c - beta * v), axis=0
    )
    pred_log_l = jax.nn.logsumexp(terms, axis=0)
    return jnp.mean(optax.huber_loss(pred_log_l, log_l, delta=1e-3))

  def fit_one(theta0: jax.Array) -> tuple[jax.Array, jax.Array]:
    opt_state0 = tx.init(theta0)

    def body(carry, _):
      th, st = carry
      grads = jax.grad(huber_obj)(th)
      upd, st_new = tx.update(grads, st, th)
      return (optax.apply_updates(th, upd), st_new), None

    (theta_f, _), _ = jax.lax.scan(body, (theta0, opt_state0), None, length=steps)
    return theta_f, huber_obj(theta_f)

  thetas, final_losses = jax.jit(jax.vmap(fit_one))(inits)
  best_idx = int(jnp.argmin(final_losses))
  best = np.asarray(thetas[best_idx], dtype=np.float64)
  e_val, a_c_val, b_c_val = float(best[0]), float(best[1]), float(best[2])
  alpha_val = float(math.log1p(math.exp(-abs(best[3]))) + max(best[3], 0.0))
  beta_val = float(math.log1p(math.exp(-abs(best[4]))) + max(best[4], 0.0))
  e_out = math.exp(e_val)
  a_out = math.exp(a_c_val + alpha_val * u_mean)
  b_out = math.exp(b_c_val + beta_val * v_mean)
  return e_out, a_out, b_out, alpha_val, beta_val


def run_toy_isoflop_sweep(
    budgets_c: Sequence[float] = (1e17, 1e18, 1e19),
    n_points: int = 7,
    E: float = 1.69,
    A: float = 406.4,
    B: float = 410.7,
    alpha: float = 0.34,
    beta: float = 0.28,
) -> dict[str, Any]:
  """Runs a synthetic IsoFLOP sweep across budgets_c and fits N_opt(C) = k*C^a."""
  n_opts: list[float] = []
  min_losses: list[float] = []
  for budget in budgets_c:
    n_center = compute_optimal_split(budget, A, B, alpha, beta)[0]
    ns = np.geomspace(n_center / 3.0, n_center * 3.0, n_points)
    ds = budget / (6.0 * ns)
    losses = E + A * np.power(ns, -alpha) + B * np.power(ds, -beta)
    n_opt, min_loss = fit_isoflop_vertex(ns, losses)
    n_opts.append(n_opt)
    min_losses.append(min_loss)
  a, k = fit_isoflop_power_law(budgets_c, n_opts)
  return {
      'budgets_c': [float(b) for b in budgets_c],
      'n_opts': n_opts,
      'min_losses': min_losses,
      'a': a,
      'k': k,
  }


# 8.2: Compute-optimal and inference-optimal budget planner.
def compute_optimal_split(
    budget_flops: float, A: float, B: float, alpha: float, beta: float
) -> tuple[float, float, float, float]:
  """Returns (n_opt, d_opt, a, b) minimizing L(N, D) subject to 6*N*D = C."""
  if min(budget_flops, A, B, alpha, beta) <= 0.0:
    raise ValueError('All inputs to compute_optimal_split must be positive')
  a = beta / (alpha + beta)
  b = alpha / (alpha + beta)
  log_g = (math.log(alpha * A) - math.log(beta * B)) / (alpha + beta)
  log_c6 = math.log(budget_flops / 6.0)
  n_opt = math.exp(log_g + a * log_c6)
  d_opt = math.exp(-log_g + b * log_c6)
  return n_opt, d_opt, a, b


def tokens_for_target_loss(
    n: float,
    target_loss: float,
    E: float,
    A: float,
    B: float,
    alpha: float,
    beta: float,
) -> float:
  """Inverts chinchilla_loss to return required tokens D for model size n."""
  if min(n, A, B, alpha, beta) <= 0.0:
    raise ValueError('n, A, B, alpha and beta must be positive')
  floor = E + A * math.exp(-alpha * math.log(n))
  gap = target_loss - floor
  if gap <= 0.0:
    raise ValueError(
        f'target_loss={target_loss} is infeasible for n={n} (floor={floor})'
    )
  return math.exp((math.log(B) - math.log(gap)) / beta)


def plan_lifecycle_optimal(
    target_loss: float,
    inference_tokens: float,
    E: float,
    A: float,
    B: float,
    alpha: float,
    beta: float,
    n_grid: jax.typing.ArrayLike,
) -> tuple[float, float, float]:
  """Returns (best_n, best_d, min_total_flops) minimizing 6*N*D + 2*N*D_inf."""
  if inference_tokens < 0.0:
    raise ValueError('inference_tokens must be nonnegative')
  best: tuple[float, float, float] | None = None
  for n_val in np.asarray(n_grid, dtype=np.float64).ravel():
    n = float(n_val)
    if n <= 0.0:
      continue
    try:
      d = tokens_for_target_loss(n, target_loss, E, A, B, alpha, beta)
    except ValueError:
      continue
    total = 6.0 * n * d + 2.0 * n * float(inference_tokens)
    if best is None or total < best[2]:
      best = (n, d, total)
  if best is None:
    raise ValueError('No model size in n_grid can reach target_loss')
  return best


def estimate_cluster_days(
    total_flops: float,
    num_chips: int,
    chip_peak_flops: float = 989e12,
    mfu: float = 0.40,
) -> float:
  """Returns wall-clock days to execute total_flops on num_chips at mfu."""
  if total_flops < 0.0 or num_chips <= 0 or chip_peak_flops <= 0.0:
    raise ValueError('Invalid FLOP count, chip count or peak FLOP/s')
  if not 0.0 < mfu <= 1.0:
    raise ValueError(f'mfu must lie in (0, 1], got {mfu}')
  return float(total_flops / (num_chips * chip_peak_flops * mfu * 86400.0))


# 8.3: muP parameterization and optax.multi_transform.
def mup_init_std(kind: str, sigma_base: float, width_mult: float) -> float:
  """Returns muP init std for kind in {'embed', 'hidden', 'head_untied', 'norm'}."""
  if width_mult <= 0.0:
    raise ValueError(f'width_mult must be positive, got {width_mult}')
  if kind == 'embed':
    return float(sigma_base)
  if kind == 'hidden':
    return float(sigma_base / math.sqrt(width_mult))
  if kind == 'head_untied':
    return float(sigma_base / width_mult)
  if kind == 'norm':
    return 0.0
  raise ValueError(f'Unknown parameter kind: {kind!r}')


def mup_label_fn(params: Any) -> Any:
  """Labels leaves by key (never ndim): 'hidden', 'embed', 'head' or 'norm'."""

  def label(path: tuple[Any, ...], _leaf: Any) -> str:
    key = _leaf_key(path)
    if key in MATRIX_KEYS:
      return 'hidden'
    if key in ('wte', 'wpe'):
      return 'embed'
    if key == 'lm_head':
      return 'head'
    return 'norm'

  return jax.tree_util.tree_map_with_path(label, params)


def mup_adamw(
    eta_base: float | Callable[[Any], Any],
    width_mult: float,
    b1: float = 0.9,
    b2: float = 0.95,
    wd_base: float = 0.1,
    independent_wd: bool = True,
) -> optax.GradientTransformation:
  """Returns optax.multi_transform implementing the AdamW muP scaling table."""
  if width_mult <= 0.0:
    raise ValueError(f'width_mult must be positive, got {width_mult}')
  m = float(width_mult)
  if callable(eta_base):
    base_lr: Any = eta_base
    scaled_lr: Any = lambda s: eta_base(s) / m
  else:
    base_lr = float(eta_base)
    scaled_lr = float(eta_base) / m
  wd_hidden = wd_base * m if independent_wd else wd_base
  transforms = {
      'embed': optax.adamw(base_lr, b1=b1, b2=b2, weight_decay=0.0),
      'norm': optax.adamw(base_lr, b1=b1, b2=b2, weight_decay=0.0),
      'hidden': optax.adamw(scaled_lr, b1=b1, b2=b2, weight_decay=wd_hidden),
      'head': optax.adamw(scaled_lr, b1=b1, b2=b2, weight_decay=0.0),
  }
  return optax.multi_transform(transforms, mup_label_fn)


def mup_attention_scale(head_dim: int, base_head_dim: int) -> float:
  """Returns (1 / sqrt(base_head_dim)) * (base_head_dim / head_dim)."""
  if head_dim <= 0 or base_head_dim <= 0:
    raise ValueError('head_dim and base_head_dim must be positive')
  return (1.0 / math.sqrt(base_head_dim)) * (base_head_dim / head_dim)


def mup_readout_logits(
    h: jax.Array, w_out: jax.Array, width_mult: float, tied: bool = False
) -> jax.Array:
  """Returns (h @ w_out) / width_mult if tied else h @ w_out."""
  if width_mult <= 0.0:
    raise ValueError(f'width_mult must be positive, got {width_mult}')
  logits = h @ w_out
  return logits / width_mult if tied else logits


def init_mup_transformer_params(
    key: jax.Array,
    cfg: ModelConfig,
    d_base: int,
    sigma_base: float = 0.02,
) -> dict[str, Any]:
  """Initializes Lecture 7's v2 parameter tree with muP and 1/sqrt(2*L) scaling."""
  m = cfg.d_model / d_base
  emb_std = mup_init_std('embed', sigma_base, m)
  hid_std = mup_init_std('hidden', sigma_base, m)
  head_std = mup_init_std('head_untied', sigma_base, m)
  res_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)

  k_emb, k_pos, k_blk, k_head = jax.random.split(key, 4)
  d = cfg.d_model
  h_dim = cfg.head_dim
  q_dim = cfg.n_q_heads * h_dim
  kv_dim = cfg.n_kv_heads * h_dim

  def init_block(lk: jax.Array) -> dict[str, jax.Array]:
    ks = jax.random.split(lk, 7)
    blk = {
        'norm1_g': jnp.ones((d,), jnp.float32),
        'norm2_g': jnp.ones((d,), jnp.float32),
        'wq': jax.random.normal(ks[0], (d, q_dim), jnp.float32) * hid_std,
        'wk': jax.random.normal(ks[1], (d, kv_dim), jnp.float32) * hid_std,
        'wv': jax.random.normal(ks[2], (d, kv_dim), jnp.float32) * hid_std,
        'wo': (
            jax.random.normal(ks[3], (q_dim, d), jnp.float32)
            * (hid_std * res_scale)
        ),
        'w_gate': (
            jax.random.normal(ks[4], (d, cfg.d_ff), jnp.float32) * hid_std
        ),
        'w_up': jax.random.normal(ks[5], (d, cfg.d_ff), jnp.float32) * hid_std,
        'w_down': (
            jax.random.normal(ks[6], (cfg.d_ff, d), jnp.float32)
            * (hid_std * res_scale)
        ),
    }
    if cfg.qk_norm:
      blk['q_norm_g'] = jnp.ones((h_dim,), jnp.float32)
      blk['k_norm_g'] = jnp.ones((h_dim,), jnp.float32)
    return blk

  params: dict[str, Any] = {
      'wte': (
          jax.random.normal(k_emb, (cfg.vocab_size, d), jnp.float32) * emb_std
      ),
      'blocks': jax.vmap(init_block)(jax.random.split(k_blk, cfg.n_layers)),
      'norm_f_g': jnp.ones((d,), jnp.float32),
  }
  if cfg.pos_enc == 'learned':
    params['wpe'] = (
        jax.random.normal(k_pos, (cfg.max_seq_len, d), jnp.float32) * emb_std
    )
  if not cfg.tie_weights:
    params['lm_head'] = (
        jax.random.normal(k_head, (d, cfg.vocab_size), jnp.float32) * head_std
    )
  return params


# 8.4: Coordinate check and zero-shot LR transfer.
def loglog_slope(
    widths: jax.typing.ArrayLike,
    magnitudes: jax.typing.ArrayLike,
    eps: float = 1e-12,
) -> float:
  """Fits the slope s of log(magnitudes + eps) = s * log(widths) + c."""
  w = np.asarray(widths, dtype=np.float64)
  y = np.asarray(magnitudes, dtype=np.float64)
  if w.ndim != 1 or w.size < 2 or y.shape != w.shape:
    raise ValueError('Expected 1D arrays of equal length >= 2')
  if np.any(w <= 0.0):
    raise ValueError('widths must be strictly positive')
  lx = np.log(w)
  ly = np.log(np.maximum(y, 0.0) + eps)
  lxc = lx - np.mean(lx)
  lyc = ly - np.mean(ly)
  denom = float(np.dot(lxc, lxc))
  if denom == 0.0:
    raise ValueError('widths must not all be identical')
  return float(np.dot(lxc, lyc) / denom)


def _init_toy_mlp_and_tx(
    key: jax.Array,
    width: int,
    d_base: int,
    eta_base: float,
    parameterization: str,
    vocab_size: int,
    num_classes: int,
) -> tuple[dict[str, jax.Array], optax.GradientTransformation]:
  m = width / d_base
  k1, k2, k3 = jax.random.split(key, 3)
  emb_std = 1.0
  hid_std = mup_init_std('hidden', 1.0 / math.sqrt(d_base), m)
  if parameterization == 'sp':
    head_std = 1.0 / math.sqrt(width)
    tx: optax.GradientTransformation = optax.adamw(
        eta_base, b1=0.9, b2=0.95, weight_decay=0.0
    )
  elif parameterization == 'mup':
    head_std = mup_init_std('head_untied', 1.0 / d_base, m)
    tx = mup_adamw(eta_base, m, b1=0.9, b2=0.95, wd_base=0.0)
  elif parameterization == 'mup_buggy_head':
    head_std = mup_init_std('head_untied', 1.0 / d_base, m)
    tx = optax.multi_transform(
        {
            'embed': optax.adamw(eta_base, b1=0.9, b2=0.95, weight_decay=0.0),
            'norm': optax.adamw(eta_base, b1=0.9, b2=0.95, weight_decay=0.0),
            'hidden': optax.adamw(
                eta_base / m, b1=0.9, b2=0.95, weight_decay=0.0
            ),
            # Bug: missing 1/m LR factor on lm_head.
            'head': optax.adamw(eta_base, b1=0.9, b2=0.95, weight_decay=0.0),
        },
        mup_label_fn,
    )
  else:
    raise ValueError(f'Unknown parameterization: {parameterization!r}')

  params = {
      'wte': jax.random.normal(k1, (vocab_size, width), jnp.float32) * emb_std,
      'w_up': jax.random.normal(k2, (width, width), jnp.float32) * hid_std,
      'lm_head': (
          jax.random.normal(k3, (width, num_classes), jnp.float32) * head_std
      ),
  }
  return params, tx


def _toy_mlp_acts(
    params: dict[str, jax.Array], x_ids: jax.Array
) -> dict[str, jax.Array]:
  h_emb = params['wte'][x_ids]
  h_hid = h_emb @ params['w_up']
  logits = jax.nn.gelu(h_hid) @ params['lm_head']
  return {'embed': h_emb, 'hidden': h_hid, 'logits': logits}


def run_mlp_coord_check(
    widths: Sequence[int],
    d_base: int,
    eta_base: float,
    parameterization: str,
    num_steps: int = 5,
    seed: int = 0,
) -> dict[tuple[str, int], list[float]]:
  """Records mean(|h_t - h_{t-1}|) across widths for embed, hidden and logits."""
  vocab_size, num_classes = 16, 8
  key = jax.random.key(seed)
  ky, kw = jax.random.split(key)
  x_ids = jnp.tile(jnp.arange(vocab_size, dtype=jnp.int32), 2)
  y_base = jax.random.randint(ky, (vocab_size,), 0, num_classes)
  y_ids = jnp.tile(y_base, 2)

  table: dict[tuple[str, int], list[float]] = {
      (layer, step): []
      for layer in ('embed', 'hidden', 'logits')
      for step in range(1, num_steps + 1)
  }

  def loss_fn(p: dict[str, jax.Array]) -> jax.Array:
    logits = _toy_mlp_acts(p, x_ids)['logits']
    return jnp.mean(
        optax.softmax_cross_entropy_with_integer_labels(logits, y_ids)
    )

  for width in widths:
    params, tx = _init_toy_mlp_and_tx(
        jax.random.fold_in(kw, int(width)),
        int(width),
        d_base,
        eta_base,
        parameterization,
        vocab_size,
        num_classes,
    )
    opt_state = tx.init(params)
    prev_acts = _toy_mlp_acts(params, x_ids)
    for step in range(1, num_steps + 1):
      grads = jax.grad(loss_fn)(params)
      upd, opt_state = tx.update(grads, opt_state, params)
      params = optax.apply_updates(params, upd)
      acts = _toy_mlp_acts(params, x_ids)
      for layer in ('embed', 'hidden', 'logits'):
        delta = float(jnp.mean(jnp.abs(acts[layer] - prev_acts[layer])))
        table[(layer, step)].append(delta)
      prev_acts = acts

  return table


def check_mup_invariance(
    coord_table: Mapping[tuple[str, int], Sequence[float]],
    widths: Sequence[int],
    max_abs_slope: float = 0.15,
) -> tuple[bool, dict[tuple[str, int], float]]:
  """Returns (passed, slopes_dict) where passed holds iff all |slope| <= max."""
  slopes = {
      key: loglog_slope(widths, mags) for key, mags in coord_table.items()
  }
  passed = all(abs(s) <= max_abs_slope for s in slopes.values())
  return passed, slopes


def sweep_lr_sp_vs_mup(
    widths: Sequence[int] = (128, 256, 512, 1024),
    lrs: Sequence[float] = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1),
    d_base: int = 128,
    num_steps: int = 15,
    seed: int = 0,
) -> dict[str, dict[int, float]]:
  """Returns {'sp': {w: best_lr}, 'mup': {w: best_lr}} over the LR sweep."""
  vocab_size, num_classes = 16, 8
  key = jax.random.key(seed)
  ky, kw = jax.random.split(key)
  x_ids = jnp.tile(jnp.arange(vocab_size, dtype=jnp.int32), 2)
  y_ids = jnp.tile(jax.random.randint(ky, (vocab_size,), 0, num_classes), 2)

  def loss_fn(p: dict[str, jax.Array]) -> jax.Array:
    logits = _toy_mlp_acts(p, x_ids)['logits']
    return jnp.mean(
        optax.softmax_cross_entropy_with_integer_labels(logits, y_ids)
    )

  results: dict[str, dict[int, float]] = {'sp': {}, 'mup': {}}
  for param_kind in ('sp', 'mup'):
    for width in widths:
      w_int = int(width)
      best_lr = float(lrs[0])
      best_loss = float('inf')
      for lr in lrs:
        params, tx = _init_toy_mlp_and_tx(
            jax.random.fold_in(kw, w_int),
            w_int,
            d_base,
            float(lr),
            param_kind,
            vocab_size,
            num_classes,
        )
        opt_state = tx.init(params)
        for _ in range(num_steps):
          grads = jax.grad(loss_fn)(params)
          upd, opt_state = tx.update(grads, opt_state, params)
          params = optax.apply_updates(params, upd)
        val = float(loss_fn(params))
        if not math.isfinite(val):
          val = float('inf')
        if val < best_loss:
          best_loss = val
          best_lr = float(lr)
      results[param_kind][w_int] = best_lr
  return results
