"""Lecture 6: reference solutions for optimizers from SGD to AdamW and Muon."""

from collections.abc import Callable
import math
import time
from typing import Any, NamedTuple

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


class Transform(NamedTuple):
  """Pure gradient transformation matching Optax's (init, update) protocol."""

  init: Callable[[Any], Any]
  update: Callable[..., tuple[Any, Any]]


class _AdamWState(NamedTuple):
  count: jax.Array
  m: Any
  v: Any


class _ShampooState(NamedTuple):
  count: jax.Array
  m: Any
  l_factor: Any
  r_factor: Any
  l_inv4: Any
  r_inv4: Any


class _SoapState(NamedTuple):
  count: jax.Array
  l_factor: Any
  r_factor: Any
  q_l: Any
  q_r: Any
  m_rot: Any
  v_rot: Any


class _MuonState(NamedTuple):
  count: jax.Array
  m: Any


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

  def init(params: Any) -> Any:
    return jax.tree_util.tree_map(jnp.zeros_like, params)

  def update(
      grads: Any, state: Any, params: Any = None
  ) -> tuple[Any, Any]:
    del params
    new_m = jax.tree_util.tree_map(lambda m, g: beta * m + g, state, grads)
    if nesterov:
      direction = jax.tree_util.tree_map(
          lambda g, m: g + beta * m, grads, new_m
      )
    else:
      direction = new_m
    updates = jax.tree_util.tree_map(lambda d: -lr * d, direction)
    return updates, new_m

  return Transform(init, update)


def adamw(
    learning_rate: float | Callable[[Any], Any],
    b1: float = 0.9,
    b2: float = 0.95,
    eps: float = 1e-8,
    weight_decay: float = 0.1,
    mask: Any = None,
) -> Transform:
  """Returns an AdamW Transform with float32 moments and decoupled decay."""

  def init(params: Any) -> _AdamWState:
    m = jax.tree_util.tree_map(
        lambda p: jnp.zeros(p.shape, dtype=jnp.float32), params
    )
    v = jax.tree_util.tree_map(
        lambda p: jnp.zeros(p.shape, dtype=jnp.float32), params
    )
    return _AdamWState(count=jnp.array(0, dtype=jnp.int32), m=m, v=v)

  def update(
      grads: Any, state: _AdamWState, params: Any = None
  ) -> tuple[Any, _AdamWState]:
    raw_lr = learning_rate(state.count) if callable(learning_rate) else learning_rate
    lr = jnp.asarray(raw_lr, dtype=jnp.float32)
    t = state.count + 1
    bc1 = 1.0 - jnp.asarray(b1, dtype=jnp.float32) ** t
    bc2 = 1.0 - jnp.asarray(b2, dtype=jnp.float32) ** t

    if params is None:
      if weight_decay != 0.0:
        raise ValueError('adamw requires params when weight_decay != 0')
      p_tree = jax.tree_util.tree_map(jnp.zeros_like, grads)
    else:
      p_tree = params

    if mask is None:
      mask_tree = jax.tree_util.tree_map(lambda _: True, grads)
    elif callable(mask):
      mask_tree = mask(p_tree)
    else:
      mask_tree = mask

    new_m = jax.tree_util.tree_map(
        lambda g, m: b1 * m + (1.0 - b1) * jnp.asarray(g, dtype=jnp.float32),
        grads,
        state.m,
    )
    new_v = jax.tree_util.tree_map(
        lambda g, v: b2 * v
        + (1.0 - b2) * jnp.square(jnp.asarray(g, dtype=jnp.float32)),
        grads,
        state.v,
    )

    def leaf_update(
        m_n: jax.Array, v_n: jax.Array, p: jax.Array, decay_on: Any
    ) -> jax.Array:
      m_hat = m_n / bc1
      v_hat = v_n / bc2
      decay = jnp.where(decay_on, weight_decay, 0.0)
      p32 = jnp.asarray(p, dtype=jnp.float32)
      upd = -lr * (m_hat / (jnp.sqrt(v_hat) + eps) + decay * p32)
      return upd.astype(p.dtype)

    updates = jax.tree_util.tree_map(
        leaf_update, new_m, new_v, p_tree, mask_tree
    )
    return updates, _AdamWState(count=t, m=new_m, v=new_v)

  return Transform(init, update)


def chain_transforms(*transforms: Transform) -> Transform:
  """Composes Transforms sequentially, matching optax.chain."""

  def init(params: Any) -> tuple[Any, ...]:
    return tuple(tx.init(params) for tx in transforms)

  def update(
      grads: Any, state: tuple[Any, ...], params: Any = None
  ) -> tuple[Any, tuple[Any, ...]]:
    updates = grads
    new_states = []
    for tx, st in zip(transforms, state, strict=True):
      updates, new_st = tx.update(updates, st, params)
      new_states.append(new_st)
    return updates, tuple(new_states)

  return Transform(init, update)


def apply_updates(params: Any, updates: Any) -> Any:
  """Returns tree_map(lambda p, u: (p + u).astype(p.dtype), params, updates)."""
  return jax.tree_util.tree_map(
      lambda p, u: (p + u).astype(p.dtype), params, updates
  )


def compare_l2_vs_decoupled_decay(
    lr: float = 1e-2, wd: float = 0.5, steps: int = 20
) -> dict[str, jax.Array]:
  """Compares AdamW vs Adam + coupled L2 on an anisotropic 2-parameter problem."""
  w0 = jnp.array([1.0, 1.0], dtype=jnp.float32)
  tx_w = adamw(lr, b1=0.9, b2=0.95, eps=1e-8, weight_decay=wd)
  tx_l2 = adamw(lr, b1=0.9, b2=0.95, eps=1e-8, weight_decay=0.0)
  st_w = tx_w.init(w0)
  st_l2 = tx_l2.init(w0)
  base_g = jnp.array([100.0, 1e-3], dtype=jnp.float32)

  def step(carry, idx):
    w_w, s_w, w_l2, s_l2 = carry
    sign = jnp.where(idx % 2 == 0, 1.0, -1.0)
    g = sign * base_g
    u_w, s_w = tx_w.update(g, s_w, w_w)
    w_w = apply_updates(w_w, u_w)
    u_l2, s_l2 = tx_l2.update(g + wd * w_l2, s_l2, w_l2)
    w_l2 = apply_updates(w_l2, u_l2)
    return (w_w, s_w, w_l2, s_l2), (w_w, w_l2)

  _, (hist_w, hist_l2) = jax.lax.scan(
      step, (w0, st_w, w0, st_l2), jnp.arange(steps, dtype=jnp.int32)
  )
  return {
      'adamw': jnp.concatenate([w0[None, :], hist_w], axis=0),
      'adam_l2': jnp.concatenate([w0[None, :], hist_l2], axis=0),
  }


# 6.2: Shampoo-lite and SOAP eigenbasis rotation.
def matrix_inv_fourth_root(mat: jax.Array, eps: float = 1e-6) -> jax.Array:
  """Returns (mat + eps * I)^(-1/4) in float32 via jnp.linalg.eigh."""
  mat32 = jnp.asarray(mat, dtype=jnp.float32)
  sym = 0.5 * (mat32 + mat32.T)
  eye = jnp.eye(sym.shape[0], dtype=jnp.float32)
  eigvals, eigvecs = jnp.linalg.eigh(sym + eps * eye)
  inv_4 = jnp.power(jnp.maximum(eigvals, eps), -0.25)
  return (eigvecs * inv_4) @ eigvecs.T


def shampoo_2d(
    lr: float,
    b1: float = 0.9,
    b2: float = 0.95,
    eps: float = 1e-6,
    update_freq: int = 10,
) -> Transform:
  """Kronecker-factored Shampoo Transform for pytrees of 2D arrays."""
  if update_freq <= 0:
    raise ValueError(f'update_freq must be positive, got {update_freq}')

  def check_2d(p: jax.Array) -> jax.Array:
    if p.ndim != 2:
      raise ValueError(f'shampoo_2d expects 2D leaves, got shape {p.shape}')
    return p

  def init(params: Any) -> _ShampooState:
    jax.tree_util.tree_map(check_2d, params)
    return _ShampooState(
        count=jnp.array(0, dtype=jnp.int32),
        m=jax.tree_util.tree_map(
            lambda p: jnp.zeros(p.shape, dtype=jnp.float32), params
        ),
        l_factor=jax.tree_util.tree_map(
            lambda p: jnp.zeros((p.shape[0], p.shape[0]), dtype=jnp.float32),
            params,
        ),
        r_factor=jax.tree_util.tree_map(
            lambda p: jnp.zeros((p.shape[1], p.shape[1]), dtype=jnp.float32),
            params,
        ),
        l_inv4=jax.tree_util.tree_map(
            lambda p: jnp.eye(p.shape[0], dtype=jnp.float32), params
        ),
        r_inv4=jax.tree_util.tree_map(
            lambda p: jnp.eye(p.shape[1], dtype=jnp.float32), params
        ),
    )

  def update(
      grads: Any, state: _ShampooState, params: Any = None
  ) -> tuple[Any, _ShampooState]:
    del params
    grads32 = jax.tree_util.tree_map(
        lambda g: jnp.asarray(g, dtype=jnp.float32), grads
    )
    new_m = jax.tree_util.tree_map(
        lambda m, g: b1 * m + (1.0 - b1) * g, state.m, grads32
    )
    new_l = jax.tree_util.tree_map(
        lambda lf, g: b2 * lf + (1.0 - b2) * (g @ g.T), state.l_factor, grads32
    )
    new_r = jax.tree_util.tree_map(
        lambda rf, g: b2 * rf + (1.0 - b2) * (g.T @ g), state.r_factor, grads32
    )
    refresh = (state.count % update_freq) == 0

    def compute_roots(_):
      return (
          jax.tree_util.tree_map(
              lambda lf: matrix_inv_fourth_root(lf, eps=eps), new_l
          ),
          jax.tree_util.tree_map(
              lambda rf: matrix_inv_fourth_root(rf, eps=eps), new_r
          ),
      )

    new_l_inv4, new_r_inv4 = jax.lax.cond(
        refresh, compute_roots, lambda _: (state.l_inv4, state.r_inv4), None
    )
    updates = jax.tree_util.tree_map(
        lambda li, m, ri, g: (-lr * (li @ m @ ri)).astype(g.dtype),
        new_l_inv4,
        new_m,
        new_r_inv4,
        grads,
    )
    return updates, _ShampooState(
        count=state.count + 1,
        m=new_m,
        l_factor=new_l,
        r_factor=new_r,
        l_inv4=new_l_inv4,
        r_inv4=new_r_inv4,
    )

  return Transform(init, update)


def _eigvecs_spd(mat: jax.Array, eps: float) -> jax.Array:
  sym = 0.5 * (mat + mat.T)
  _, vecs = jnp.linalg.eigh(sym + eps * jnp.eye(sym.shape[0], dtype=jnp.float32))
  return vecs


def soap_2d(
    lr: float,
    b1: float = 0.9,
    b2: float = 0.95,
    eps: float = 1e-8,
    update_freq: int = 10,
) -> Transform:
  """Simplified SOAP Transform: bias-corrected Adam in Shampoo's eigenbasis."""

  def check_2d(p: jax.Array) -> jax.Array:
    if p.ndim != 2:
      raise ValueError(f'soap_2d expects 2D leaves, got shape {p.shape}')
    return p

  def init(params: Any) -> _SoapState:
    jax.tree_util.tree_map(check_2d, params)
    return _SoapState(
        count=jnp.array(0, dtype=jnp.int32),
        l_factor=jax.tree_util.tree_map(
            lambda p: jnp.zeros((p.shape[0], p.shape[0]), dtype=jnp.float32),
            params,
        ),
        r_factor=jax.tree_util.tree_map(
            lambda p: jnp.zeros((p.shape[1], p.shape[1]), dtype=jnp.float32),
            params,
        ),
        q_l=jax.tree_util.tree_map(
            lambda p: jnp.eye(p.shape[0], dtype=jnp.float32), params
        ),
        q_r=jax.tree_util.tree_map(
            lambda p: jnp.eye(p.shape[1], dtype=jnp.float32), params
        ),
        m_rot=jax.tree_util.tree_map(
            lambda p: jnp.zeros(p.shape, dtype=jnp.float32), params
        ),
        v_rot=jax.tree_util.tree_map(
            lambda p: jnp.zeros(p.shape, dtype=jnp.float32), params
        ),
    )

  def update(
      grads: Any, state: _SoapState, params: Any = None
  ) -> tuple[Any, _SoapState]:
    del params
    grads32 = jax.tree_util.tree_map(
        lambda g: jnp.asarray(g, dtype=jnp.float32), grads
    )
    new_l = jax.tree_util.tree_map(
        lambda lf, g: b2 * lf + (1.0 - b2) * (g @ g.T), state.l_factor, grads32
    )
    new_r = jax.tree_util.tree_map(
        lambda rf, g: b2 * rf + (1.0 - b2) * (g.T @ g), state.r_factor, grads32
    )
    if update_freq > 0:
      refresh = (state.count > 0) & ((state.count % update_freq) == 0)

      def compute_bases(_):
        ql_n = jax.tree_util.tree_map(lambda lf: _eigvecs_spd(lf, eps), new_l)
        qr_n = jax.tree_util.tree_map(lambda rf: _eigvecs_spd(rf, eps), new_r)
        m_transported = jax.tree_util.tree_map(
            lambda qln, qlo, mo, qro, qrn: qln.T @ (qlo @ mo @ qro.T) @ qrn,
            ql_n,
            state.q_l,
            state.m_rot,
            state.q_r,
            qr_n,
        )
        return ql_n, qr_n, m_transported

      new_ql, new_qr, m_prev = jax.lax.cond(
          refresh,
          compute_bases,
          lambda _: (state.q_l, state.q_r, state.m_rot),
          None,
      )
    else:
      new_ql, new_qr, m_prev = state.q_l, state.q_r, state.m_rot

    t = state.count + 1
    bc1 = 1.0 - jnp.asarray(b1, dtype=jnp.float32) ** t
    bc2 = 1.0 - jnp.asarray(b2, dtype=jnp.float32) ** t

    g_rot = jax.tree_util.tree_map(
        lambda ql, g, qr: ql.T @ g @ qr, new_ql, grads32, new_qr
    )
    new_m = jax.tree_util.tree_map(
        lambda m, gr: b1 * m + (1.0 - b1) * gr, m_prev, g_rot
    )
    new_v = jax.tree_util.tree_map(
        lambda v, gr: b2 * v + (1.0 - b2) * jnp.square(gr), state.v_rot, g_rot
    )
    updates = jax.tree_util.tree_map(
        lambda ql, qr, m, v, g: (
            -lr * (ql @ ((m / bc1) / (jnp.sqrt(v / bc2) + eps)) @ qr.T)
        ).astype(g.dtype),
        new_ql,
        new_qr,
        new_m,
        new_v,
        grads,
    )
    return updates, _SoapState(
        count=t,
        l_factor=new_l,
        r_factor=new_r,
        q_l=new_ql,
        q_r=new_qr,
        m_rot=new_m,
        v_rot=new_v,
    )

  return Transform(init, update)


def shampoo_state_bytes(m: int, n: int) -> dict[str, int]:
  """Returns float32 Shampoo state bytes for one (m, n) leaf."""
  if m <= 0 or n <= 0:
    raise ValueError(f'Dimensions must be positive, got ({m}, {n})')
  factor_bytes = 4 * (m * m + n * n)
  return {
      'factors': factor_bytes,
      'cached_roots': factor_bytes,
      'momentum': 4 * m * n,
  }


# 6.3: Newton-Schulz orthogonalization and Muon.
def exact_polar_factor(g: jax.Array) -> jax.Array:
  """Returns U @ Vt from the reduced SVD of g in float32."""
  u, _, vt = jnp.linalg.svd(
      jnp.asarray(g, dtype=jnp.float32), full_matrices=False
  )
  return u @ vt


def _newton_schulz(
    g: jax.Array, a: float, b: float, c: float, steps: int, eps: float = 1e-7
) -> jax.Array:
  """Odd polynomial Newton-Schulz iteration in bfloat16."""
  x = jnp.asarray(g, dtype=jnp.bfloat16)
  transposed = x.shape[0] > x.shape[1]
  if transposed:
    x = x.T
  norm = (jnp.linalg.norm(x.astype(jnp.float32)) + eps).astype(jnp.bfloat16)
  x = x / norm
  for _ in range(steps):
    a_mat = x @ x.T
    b_mat = b * a_mat + c * (a_mat @ a_mat)
    x = a * x + b_mat @ x
  return x.T if transposed else x


def newton_schulz_5(
    g: jax.Array, steps: int = 5, eps: float = 1e-7
) -> jax.Array:
  """Approximates the polar factor of 2D matrix g in bfloat16."""
  return _newton_schulz(g, 3.4445, -4.7750, 2.0315, steps=steps, eps=eps)


def muon_2d(
    learning_rate: float | Callable[[Any], Any],
    beta: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    weight_decay: float = 0.0,
    scale_by_aspect: bool = True,
) -> Transform:
  """Muon Transform with a single float32 momentum buffer and scalar count."""

  def check_ndim(p: jax.Array) -> jax.Array:
    if p.ndim not in (2, 3):
      raise ValueError(
          f'muon_2d expects 2D or 3D stacked leaves, got shape {p.shape}'
      )
    return p

  def init(params: Any) -> _MuonState:
    jax.tree_util.tree_map(check_ndim, params)
    m = jax.tree_util.tree_map(
        lambda p: jnp.zeros(p.shape, dtype=jnp.float32), params
    )
    return _MuonState(count=jnp.array(0, dtype=jnp.int32), m=m)

  def ortho(b_leaf: jax.Array) -> jax.Array:
    if b_leaf.ndim == 2:
      return newton_schulz_5(b_leaf, steps=ns_steps)
    if b_leaf.ndim == 3:
      return jax.vmap(lambda mat: newton_schulz_5(mat, steps=ns_steps))(b_leaf)
    raise ValueError(
        f'muon_2d expects 2D or 3D stacked leaves, got shape {b_leaf.shape}'
    )

  def update(
      grads: Any, state: _MuonState, params: Any = None
  ) -> tuple[Any, _MuonState]:
    raw_lr = (
        learning_rate(state.count) if callable(learning_rate) else learning_rate
    )
    lr = jnp.asarray(raw_lr, dtype=jnp.float32)
    new_m = jax.tree_util.tree_map(
        lambda m, g: beta * m + jnp.asarray(g, dtype=jnp.float32),
        state.m,
        grads,
    )
    if params is None:
      if weight_decay != 0.0:
        raise ValueError('muon_2d requires params when weight_decay != 0')
      p_tree = jax.tree_util.tree_map(jnp.zeros_like, grads)
    else:
      p_tree = params

    def leaf_update(g: jax.Array, m_n: jax.Array, p: jax.Array) -> jax.Array:
      g32 = jnp.asarray(g, dtype=jnp.float32)
      b_t = g32 + beta * m_n if nesterov else m_n
      orth = ortho(b_t).astype(jnp.float32)
      if scale_by_aspect:
        m_rows, n_cols = b_t.shape[-2], b_t.shape[-1]
        orth = orth * math.sqrt(max(1.0, n_cols / m_rows))
      upd = -lr * (orth + weight_decay * jnp.asarray(p, dtype=jnp.float32))
      return upd.astype(p.dtype)

    updates = jax.tree_util.tree_map(leaf_update, grads, new_m, p_tree)
    return updates, _MuonState(count=state.count + 1, m=new_m)

  return Transform(init, update)


def cubic_vs_quintic_spectrum(
    g: jax.Array, steps: int = 5
) -> dict[str, jax.Array]:
  """Returns float32 singular values after cubic vs quintic Newton-Schulz."""
  cubic = _newton_schulz(g, 1.5, -0.5, 0.0, steps=steps).astype(jnp.float32)
  quintic = newton_schulz_5(g, steps=steps).astype(jnp.float32)
  return {
      'cubic': jnp.linalg.svd(cubic, compute_uv=False),
      'quintic': jnp.linalg.svd(quintic, compute_uv=False),
  }


# 6.4: Hybrid optimizer partitioning and fair benchmark.
def partition_param_labels(params: Any) -> Any:
  """Labels each leaf 'muon' iff its dict key is in MATRIX_KEYS, else 'adamw'."""
  return jax.tree_util.tree_map_with_path(
      lambda path, _: 'muon' if _leaf_key(path) in MATRIX_KEYS else 'adamw',
      params,
  )


def wsd_schedule(
    step: jax.typing.ArrayLike,
    peak_lr: float,
    warmup_steps: int,
    stable_steps: int,
    decay_steps: int,
    min_lr: float = 0.0,
) -> jax.Array:
  """Pure, jit-safe Warmup-Stable-Decay schedule (linear warmup and decay)."""
  s = jnp.asarray(step, dtype=jnp.float32)
  w = jnp.asarray(warmup_steps, dtype=jnp.float32)
  st = jnp.asarray(stable_steps, dtype=jnp.float32)
  d = jnp.asarray(decay_steps, dtype=jnp.float32)
  warmup_val = peak_lr * jnp.clip(s / jnp.maximum(w, 1.0), 0.0, 1.0)
  decay_start = w + st
  decay_progress = jnp.clip((s - decay_start) / jnp.maximum(d, 1.0), 0.0, 1.0)
  decay_val = peak_lr - (peak_lr - min_lr) * decay_progress
  in_warmup = (w > 0.0) & (s < w)
  in_stable = (s >= w) & (s <= decay_start)
  return jnp.where(
      in_warmup, warmup_val, jnp.where(in_stable, peak_lr, decay_val)
  )


def make_hybrid_muon_adamw(
    muon_lr: float | Callable[[Any], Any],
    adamw_lr: float | Callable[[Any], Any],
    weight_decay: float = 0.1,
) -> optax.GradientTransformation:
  """Returns optax.multi_transform routing MATRIX_KEYS to muon_2d, rest to adamw."""
  m_tx = muon_2d(muon_lr, weight_decay=weight_decay)
  a_tx = adamw(adamw_lr, weight_decay=0.0)
  return optax.multi_transform(
      {
          'muon': optax.GradientTransformation(m_tx.init, m_tx.update),
          'adamw': optax.GradientTransformation(a_tx.init, a_tx.update),
      },
      partition_param_labels,
  )


def benchmark_optimizers(
    steps: int = 10, seed: int = 0
) -> dict[str, dict[str, Any]]:
  """Benchmarks AdamW, Shampoo-lite and hybrid Muon+AdamW on a tiny problem."""
  key = jax.random.key(seed)
  k1, k2, k3, kx, ky = jax.random.split(key, 5)
  d = 16
  init_params = {
      'wte': jax.random.normal(k1, (d, d), dtype=jnp.float32) * 0.1,
      'wq': jax.random.normal(k2, (d, d), dtype=jnp.float32) * (d**-0.5),
      'wo': jax.random.normal(k3, (d, d), dtype=jnp.float32) * (d**-0.5),
      'norm_f_g': jnp.ones((d,), dtype=jnp.float32),
  }
  ids = jax.random.randint(kx, (16,), 0, d)
  target = jax.random.normal(ky, (16, d), dtype=jnp.float32)

  def loss_fn(params: dict[str, jax.Array]) -> jax.Array:
    h = params['wte'][ids]
    h = jnp.tanh(h @ params['wq']) @ params['wo'] * params['norm_f_g']
    return jnp.mean(jnp.square(h - target))

  adamw_tx = adamw(1e-2, weight_decay=0.01, mask=decay_mask)
  shamp_core = shampoo_2d(1e-2, update_freq=5)
  adam_nonmat = adamw(1e-2, weight_decay=0.0)
  shampoo_tx = optax.multi_transform(
      {
          'muon': optax.GradientTransformation(
              shamp_core.init, shamp_core.update
          ),
          'adamw': optax.GradientTransformation(
              adam_nonmat.init, adam_nonmat.update
          ),
      },
      partition_param_labels,
  )
  hybrid_tx = make_hybrid_muon_adamw(5e-2, 1e-2, weight_decay=0.01)

  suite = {
      'adamw': optax.GradientTransformation(adamw_tx.init, adamw_tx.update),
      'shampoo': shampoo_tx,
      'hybrid_muon': hybrid_tx,
  }
  report: dict[str, dict[str, Any]] = {}
  for name, tx in suite.items():
    params = init_params
    state = tx.init(params)
    state_bytes = sum(
        int(x.size) * x.dtype.itemsize
        for x in jax.tree_util.tree_leaves(state)
        if isinstance(x, jax.Array)
    )

    def make_step(opt: Any):
      @jax.jit
      def one_step(p, s):
        val, grads = jax.value_and_grad(loss_fn)(p)
        upd, s_new = opt.update(grads, s, p)
        return apply_updates(p, upd), s_new, val

      return one_step

    step_fn = make_step(tx)
    losses: list[float] = []
    times_s: list[float] = []
    start = time.perf_counter()
    for _ in range(steps):
      params, state, val = step_fn(params, state)
      val.block_until_ready()
      losses.append(float(val))
      times_s.append(time.perf_counter() - start)
    report[name] = {
        'losses': losses,
        'times_s': times_s,
        'state_bytes': state_bytes,
    }
  return report
