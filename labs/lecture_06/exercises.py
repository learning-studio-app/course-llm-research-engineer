"""Lecture 6: starter exercises for optimizers from SGD to AdamW and Muon."""

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import optax

# Projection-matrix parameter keys decayed by AdamW and routed to Muon.
# Matching by key (not leaf.ndim) avoids misclassifying stacked (L, D) norms.
MATRIX_KEYS: frozenset[str] = frozenset({
    'wq',
    'wk',
    'wv',
    'wo',
    'w_up',
    'w_down',
    'w_gate',
})


class Transform(NamedTuple):
  """Pure gradient transformation matching Optax's (init, update) protocol.

  Attributes:
    init: Maps params pytree to an initial optimizer state pytree.
    update: Maps (grads, state, params=None) to (updates, new_state).
  """

  init: Callable[[Any], Any]
  update: Callable[..., tuple[Any, Any]]


def _leaf_key(path: tuple[Any, ...]) -> Any:
  entry = path[-1]
  if isinstance(entry, jax.tree_util.DictKey):
    return entry.key
  return None


def decay_mask(params: Any) -> Any:
  """Returns a boolean pytree that is True only for MATRIX_KEYS leaves."""
  return jax.tree_util.tree_map_with_path(
      lambda path, _: _leaf_key(path) in MATRIX_KEYS, params
  )


# 6.1: SGD-momentum and AdamW matching Optax.
def sgd_momentum(
    lr: float, beta: float = 0.9, nesterov: bool = False
) -> Transform:
  """Returns a Transform matching optax.sgd(lr, momentum=beta, nesterov=...)."""
  raise NotImplementedError('sgd_momentum')


def adamw(
    learning_rate: float | Callable[[Any], Any],
    b1: float = 0.9,
    b2: float = 0.95,
    eps: float = 1e-8,
    weight_decay: float = 0.1,
    mask: Any = None,
) -> Transform:
  """Returns an AdamW Transform with float32 moments and decoupled decay.

  Matches optax.adamw called with the same schedule, hyperparameters and mask.
  Evaluate a callable learning_rate on the pre-increment count, then use
  t = count + 1 for bias correction. mask may be a boolean pytree, a callable
  mask(params), or None (decay every leaf). Keep state count (int32 scalar),
  m and v (float32).
  """
  raise NotImplementedError('adamw')


def chain_transforms(*transforms: Transform) -> Transform:
  """Composes Transforms sequentially, matching optax.chain."""
  raise NotImplementedError('chain_transforms')


def apply_updates(params: Any, updates: Any) -> Any:
  """Returns tree_map(lambda p, u: (p + u).astype(p.dtype), params, updates)."""
  raise NotImplementedError('apply_updates')


def compare_l2_vs_decoupled_decay(
    lr: float = 1e-2, wd: float = 0.5, steps: int = 20
) -> dict[str, jax.Array]:
  """Compares AdamW vs Adam + coupled L2 on an anisotropic 2-parameter problem.

  Start both at [1.0, 1.0] and apply zero-mean oscillating anisotropic
  gradients g_t = (-1)^t * [100.0, 1e-3] for `steps` steps.

  Returns:
    Dict {'adamw': traj_adamw, 'adam_l2': traj_l2}, each of shape (steps+1, 2).
  """
  raise NotImplementedError('compare_l2_vs_decoupled_decay')


# 6.2: Shampoo-lite and SOAP eigenbasis rotation.
def matrix_inv_fourth_root(mat: jax.Array, eps: float = 1e-6) -> jax.Array:
  """Returns (mat + eps * I)^(-1/4) in float32 via jnp.linalg.eigh.

  Symmetrize mat first via 0.5 * (mat + mat.T).
  """
  raise NotImplementedError('matrix_inv_fourth_root')


def shampoo_2d(
    lr: float,
    b1: float = 0.9,
    b2: float = 0.95,
    eps: float = 1e-6,
    update_freq: int = 10,
) -> Transform:
  """Kronecker-factored Shampoo Transform for pytrees of 2D arrays.

  Maintain float32 EMA momentum m, left/right factors L (m, m) and R (n, n),
  and cached inverse fourth roots L_inv4, R_inv4. Each step updates L and R
  first, then refreshes cached roots via jax.lax.cond when
  count % update_freq == 0. Returns -lr * (L_inv4 @ m @ R_inv4).
  """
  raise NotImplementedError('shampoo_2d')


def soap_2d(
    lr: float,
    b1: float = 0.9,
    b2: float = 0.95,
    eps: float = 1e-8,
    update_freq: int = 10,
) -> Transform:
  """Simplified SOAP Transform: bias-corrected Adam in Shampoo's eigenbasis.

  Maintain float32 L, R, cached eigenvector bases Q_L, Q_R (initialized to
  identity and refreshed via eigh when update_freq > 0, count > 0, and
  count % update_freq == 0), and rotated-basis Adam moments m_rot, v_rot.
  Skip the eigenbasis refresh on step 0 (count == 0) so Q_L = I, Q_R = I and
  single-gradient round-off is not amplified. Whenever Q_L, Q_R refresh,
  transport the first moment into the new basis via
  Q_L_new.T @ (Q_L_old @ m_rot @ Q_R_old.T) @ Q_R_new before updating the EMA.
  When update_freq <= 0, skip refreshing so Q_L = I and Q_R = I (reproducing
  Adam with zero weight decay).
  """
  raise NotImplementedError('soap_2d')


def shampoo_state_bytes(m: int, n: int) -> dict[str, int]:
  """Returns float32 Shampoo state bytes for one (m, n) leaf.

  Returns:
    Dict with keys 'factors', 'cached_roots' and 'momentum'.
  """
  raise NotImplementedError('shampoo_state_bytes')


# 6.3: Newton-Schulz orthogonalization and Muon.
def exact_polar_factor(g: jax.Array) -> jax.Array:
  """Returns U @ Vt from the reduced SVD of g in float32."""
  raise NotImplementedError('exact_polar_factor')


def newton_schulz_5(
    g: jax.Array, steps: int = 5, eps: float = 1e-7
) -> jax.Array:
  """Approximates the polar factor of 2D matrix g in bfloat16.

  Use Jordan et al.'s quintic coefficients (3.4445, -4.7750, 2.0315). Transpose
  whenever g.shape[0] > g.shape[1] so the Gram matrix is the smaller side,
  normalize by ||x||_F + eps, run `steps` iterations, and transpose back.
  """
  raise NotImplementedError('newton_schulz_5')


def muon_2d(
    learning_rate: float | Callable[[Any], Any],
    beta: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    weight_decay: float = 0.0,
    scale_by_aspect: bool = True,
) -> Transform:
  """Muon Transform with a single float32 momentum buffer and scalar count.

  Supports 2D (d_in, d_out) leaves and stacked 3D (L, d_in, d_out) leaves
  (orthogonalized independently per layer via jax.vmap over axis 0). When
  scale_by_aspect is True, multiply by sqrt(max(1.0, d_out / d_in)). Apply
  decoupled weight decay afterward.
  """
  raise NotImplementedError('muon_2d')


def cubic_vs_quintic_spectrum(
    g: jax.Array, steps: int = 5
) -> dict[str, jax.Array]:
  """Returns float32 singular values after cubic vs quintic Newton-Schulz.

  Returns:
    Dict {'cubic': sv_cubic, 'quintic': sv_quintic}.
  """
  raise NotImplementedError('cubic_vs_quintic_spectrum')


# 6.4: Hybrid optimizer partitioning and fair benchmark.
def partition_param_labels(params: Any) -> Any:
  """Labels each leaf 'muon' iff its dict key is in MATRIX_KEYS, else 'adamw'.

  Use jax.tree_util.tree_map_with_path; never test leaf.ndim.
  """
  raise NotImplementedError('partition_param_labels')


def wsd_schedule(
    step: jax.typing.ArrayLike,
    peak_lr: float,
    warmup_steps: int,
    stable_steps: int,
    decay_steps: int,
    min_lr: float = 0.0,
) -> jax.Array:
  """Pure, jit-safe Warmup-Stable-Decay schedule (linear warmup and decay)."""
  raise NotImplementedError('wsd_schedule')


def make_hybrid_muon_adamw(
    muon_lr: float | Callable[[Any], Any],
    adamw_lr: float | Callable[[Any], Any],
    weight_decay: float = 0.1,
) -> optax.GradientTransformation:
  """Returns optax.multi_transform routing MATRIX_KEYS to muon_2d, rest to adamw.

  Apply weight_decay to the Muon group and 0.0 weight decay to the AdamW group.
  """
  raise NotImplementedError('make_hybrid_muon_adamw')


def benchmark_optimizers(
    steps: int = 10, seed: int = 0
) -> dict[str, dict[str, Any]]:
  """Benchmarks AdamW, Shampoo-lite and hybrid Muon+AdamW on a tiny problem.

  Returns:
    Dict with keys 'adamw', 'shampoo' and 'hybrid_muon', each mapping to a dict
    containing 'losses' (list[float]), 'times_s' (list[float]) and
    'state_bytes' (int).
  """
  raise NotImplementedError('benchmark_optimizers')
