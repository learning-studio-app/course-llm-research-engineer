"""Lecture 8: starter exercises for scaling laws, Chinchilla and muP."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import jax
import jax.numpy as jnp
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


# 8.1: IsoFLOP parabola fitting and parametric L(N, D) fit.
def fit_isoflop_vertex(
    ns: jax.typing.ArrayLike, losses: jax.typing.ArrayLike
) -> tuple[float, float]:
  """Fits c2*u^2 + c1*u + c0 to (u = log(N), L) and returns (n_opt, min_loss).

  Require 1D arrays of equal length >= 3, strictly positive ns, and c2 > 0
  (otherwise raise ValueError).
  """
  raise NotImplementedError('fit_isoflop_vertex')


def fit_isoflop_power_law(
    budgets_c: jax.typing.ArrayLike, n_opts: jax.typing.ArrayLike
) -> tuple[float, float]:
  """Fits log(N_opt) = a * log(C) + log(k) and returns (a, k)."""
  raise NotImplementedError('fit_isoflop_power_law')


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
  raise NotImplementedError('chinchilla_loss')


def fit_chinchilla_parametric(
    ns: jax.typing.ArrayLike,
    ds: jax.typing.ArrayLike,
    losses: jax.typing.ArrayLike,
    steps: int = 2000,
    num_restarts: int = 5,
    seed: int = 0,
) -> tuple[float, float, float, float, float]:
  """Fits (E, A, B, alpha, beta) in log-loss space with Huber loss (delta=1e-3).

  Predict log_L_hat via jax.nn.logsumexp over broadcast terms, enforce
  positivity of alpha and beta via jax.nn.softplus (or exp), minimize Huber
  loss with optax.adam across num_restarts restarts, and return the best
  (E, A, B, alpha, beta).
  """
  raise NotImplementedError('fit_chinchilla_parametric')


def run_toy_isoflop_sweep(
    budgets_c: Sequence[float] = (1e17, 1e18, 1e19),
    n_points: int = 7,
    E: float = 1.69,
    A: float = 406.4,
    B: float = 410.7,
    alpha: float = 0.34,
    beta: float = 0.28,
) -> dict[str, Any]:
  """Runs a synthetic IsoFLOP sweep across budgets_c and fits N_opt(C) = k*C^a.

  Returns:
    Dict with keys 'budgets_c', 'n_opts', 'min_losses', 'a' and 'k'.
  """
  raise NotImplementedError('run_toy_isoflop_sweep')


# 8.2: Compute-optimal and inference-optimal budget planner.
def compute_optimal_split(
    budget_flops: float, A: float, B: float, alpha: float, beta: float
) -> tuple[float, float, float, float]:
  """Returns (n_opt, d_opt, a, b) minimizing L(N, D) subject to 6*N*D = C."""
  raise NotImplementedError('compute_optimal_split')


def tokens_for_target_loss(
    n: float,
    target_loss: float,
    E: float,
    A: float,
    B: float,
    alpha: float,
    beta: float,
) -> float:
  """Inverts chinchilla_loss to return required tokens D for model size n.

  Raise ValueError if target_loss <= E + A * n**(-alpha).
  """
  raise NotImplementedError('tokens_for_target_loss')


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
  """Returns (best_n, best_d, min_total_flops) minimizing 6*N*D + 2*N*D_inf.

  Skip infeasible model sizes in n_grid; raise ValueError if none is feasible.
  """
  raise NotImplementedError('plan_lifecycle_optimal')


def estimate_cluster_days(
    total_flops: float,
    num_chips: int,
    chip_peak_flops: float = 989e12,
    mfu: float = 0.40,
) -> float:
  """Returns wall-clock days to execute total_flops on num_chips at mfu."""
  raise NotImplementedError('estimate_cluster_days')


# 8.3: muP parameterization and optax.multi_transform.
def mup_init_std(kind: str, sigma_base: float, width_mult: float) -> float:
  """Returns muP init std for kind in {'embed', 'hidden', 'head_untied', 'norm'}."""
  raise NotImplementedError('mup_init_std')


def mup_label_fn(params: Any) -> Any:
  """Labels leaves by key (never ndim): 'hidden', 'embed', 'head' or 'norm'."""
  raise NotImplementedError('mup_label_fn')


def mup_adamw(
    eta_base: float | Callable[[Any], Any],
    width_mult: float,
    b1: float = 0.9,
    b2: float = 0.95,
    wd_base: float = 0.1,
    independent_wd: bool = True,
) -> optax.GradientTransformation:
  """Returns optax.multi_transform implementing the AdamW muP scaling table.

  LR is eta_base for 'embed'/'norm' and eta_base / m for 'hidden'/'head'.
  Decay only 'hidden' (wd_base * m when independent_wd else wd_base); other
  groups use weight_decay=0.0.
  """
  raise NotImplementedError('mup_adamw')


def mup_attention_scale(head_dim: int, base_head_dim: int) -> float:
  """Returns (1 / sqrt(base_head_dim)) * (base_head_dim / head_dim)."""
  raise NotImplementedError('mup_attention_scale')


def mup_readout_logits(
    h: jax.Array, w_out: jax.Array, width_mult: float, tied: bool = False
) -> jax.Array:
  """Returns (h @ w_out) / width_mult if tied else h @ w_out."""
  raise NotImplementedError('mup_readout_logits')


def init_mup_transformer_params(
    key: jax.Array,
    cfg: ModelConfig,
    d_base: int,
    sigma_base: float = 0.02,
) -> dict[str, Any]:
  """Initializes Lecture 7's v2 parameter tree with muP and 1/sqrt(2*L) scaling."""
  raise NotImplementedError('init_mup_transformer_params')


# 8.4: Coordinate check and zero-shot LR transfer.
def loglog_slope(
    widths: jax.typing.ArrayLike,
    magnitudes: jax.typing.ArrayLike,
    eps: float = 1e-12,
) -> float:
  """Fits the slope s of log(magnitudes + eps) = s * log(widths) + c."""
  raise NotImplementedError('loglog_slope')


def _init_toy_mlp_and_tx(
    key: jax.Array,
    width: int,
    d_base: int,
    eta_base: float,
    parameterization: str,
    vocab_size: int,
    num_classes: int,
) -> tuple[dict[str, jax.Array], optax.GradientTransformation]:
  """Provided toy 2-layer MLP + optimizer factory for section 8.4."""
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
  """Provided forward pass returning {'embed', 'hidden', 'logits'} activations."""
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
  """Records mean(|h_t - h_{t-1}|) across widths for embed, hidden and logits.

  Use the provided `_init_toy_mlp_and_tx` and `_toy_mlp_acts` helpers above.
  parameterization must be one of {'mup', 'sp', 'mup_buggy_head'}.

  Returns:
    Dict mapping (layer, step) for layer in ('embed', 'hidden', 'logits') and
    step in 1..num_steps to a list of floats aligned with widths.
  """
  raise NotImplementedError('run_mlp_coord_check')


def check_mup_invariance(
    coord_table: Mapping[tuple[str, int], Sequence[float]],
    widths: Sequence[int],
    max_abs_slope: float = 0.15,
) -> tuple[bool, dict[tuple[str, int], float]]:
  """Returns (passed, slopes_dict) where passed holds iff all |slope| <= max."""
  raise NotImplementedError('check_mup_invariance')


def sweep_lr_sp_vs_mup(
    widths: Sequence[int] = (128, 256, 512, 1024),
    lrs: Sequence[float] = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1),
    d_base: int = 128,
    num_steps: int = 15,
    seed: int = 0,
) -> dict[str, dict[int, float]]:
  """Returns {'sp': {w: best_lr}, 'mup': {w: best_lr}} over the LR sweep.

  Use the provided `_init_toy_mlp_and_tx` and `_toy_mlp_acts` helpers above.
  """
  raise NotImplementedError('sweep_lr_sp_vs_mup')
