"""Lecture 1: reference solutions for the JAX research engineering lab."""

import collections
from collections.abc import Callable, Iterable, Sequence
import math
from typing import Literal, NamedTuple, TypeVar

import jax
import jax.numpy as jnp
import numpy as np


# 1.1: Pytree parameter surgery and memory budgeting.
class Budget(NamedTuple):
  """Logical model size, not peak device memory.

  Attributes:
    parameters: Scalar count across all leaf occurrences.
    bf16_bytes: Inference weights only.
    adamw_bytes: Total training state including weights, not additional bytes.
  """

  parameters: int
  bf16_bytes: int
  adamw_bytes: int


_Tree = TypeVar('_Tree')


def count_params(tree: object) -> int:
  """Returns the parameter count without reading array data.

  Use jax.tree_util.tree_leaves. Sum products of dimensions with Python
  integers, not device int32. A scalar counts once; None and empty containers
  contribute zero. Count tied parameters once per occurrence.

  Args:
    tree: A pytree of arrays, jax.ShapeDtypeStruct descriptors or scalars.
  """
  return sum(math.prod(np.shape(x)) for x in jax.tree_util.tree_leaves(tree))


def tree_bytes(tree: object) -> int:
  """Returns array bytes at current dtypes, ignoring sharding and padding.

  Args:
    tree: A mixed pytree. Sum size * dtype.itemsize only for JAX and NumPy
      arrays; skip Python scalars, abstract shape descriptors and metadata.
  """
  return sum(
      int(x.size) * x.dtype.itemsize
      for x in jax.tree_util.tree_leaves(tree)
      if isinstance(x, (jax.Array, np.ndarray))
  )


def cast_floating(tree: _Tree, dtype: jax.typing.DTypeLike) -> _Tree:
  """Returns a new pytree with only floating JAX array leaves cast to dtype.

  Use jax.tree_util.tree_map and jnp.issubdtype. Do not mutate the input.

  Args:
    tree: A mixed pytree. Preserve NumPy arrays, non-array leaves, masks and
      token IDs unchanged.
    dtype: The target floating-point dtype, e.g. jnp.bfloat16.
  """

  def cast(leaf):
    if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating):
      return leaf.astype(dtype)
    return leaf

  return jax.tree_util.tree_map(cast, tree)


def memory_budget(params: object) -> Budget:
  """Returns BF16 inference and AdamW training budgets in bytes.

  Use count_params. Assume BF16 weights + gradients, an FP32 weight copy and
  two FP32 moments. Exclude activations, padding and temporary buffers.

  Args:
    params: A pytree of trainable weights as accepted by count_params.
  """
  count = count_params(params)
  return Budget(count, 2 * count, 16 * count)


# 1.2: Jacobians from first principles.
Weights = tuple[jax.Array, jax.Array]


def mlp(weights: Weights, x: jax.Array) -> jax.Array:
  """Maps [in] to [out] via tanh(x @ up) @ down, with no bias.

  Weights are (up[in, hidden], down[hidden, out]). Use JAX operations so
  gradients can flow through both projections and the elementwise activation.
  """
  up, down = weights
  return jnp.tanh(x @ up) @ down


def jacobian_by_jvp_columns(
    f: Callable[[jax.Array], jax.Array], x: jax.Array
) -> jax.Array:
  """Returns J[m,n] for f: Rⁿ → Rᵐ with n input basis directions.

  Push each row of eye(n) through jax.jvp and stack the results as columns.
  Use jax.vmap to batch the directions; preserve x.dtype.

  Args:
    f: A differentiable vector-to-vector function.
    x: The floating input vector at which to evaluate the Jacobian.
  """
  basis = jnp.eye(x.size, dtype=x.dtype)
  return jax.vmap(lambda v: jax.jvp(f, (x,), (v,))[1])(basis).T


def jacobian_by_vjp_rows(
    f: Callable[[jax.Array], jax.Array], x: jax.Array
) -> jax.Array:
  """Returns J[m,n] for f: Rⁿ → Rᵐ with m output basis directions.

  Linearize once via jax.vjp. Use jax.vmap on the resulting pullback and
  rows of eye(m) at the output dtype. Return the stacked rows, not a tuple.

  Args:
    f: A differentiable vector-to-vector function.
    x: The floating input vector at which to evaluate the Jacobian.
  """
  output, pullback = jax.vjp(f, x)
  basis = jnp.eye(output.size, dtype=output.dtype)
  (rows,) = jax.vmap(pullback)(basis)
  return rows


def jacobian_products(
    weights: Weights, x: jax.Array, tangent: jax.Array, cotangent: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Returns (forward Jacobian, reverse Jacobian, J @ v, u @ J) w.r.t. x.

  Close over weights. jax.jacfwd and jax.jacrev give [out, in]. Compute the
  last two results *without* multiplying by either Jacobian: jvp pushes
  tangent v[in] forward and vjp pulls cotangent u[out] back. Unpack the
  pullback's one-element tuple. Check both identities in the tests.
  """

  def apply(inputs: jax.Array) -> jax.Array:
    return mlp(weights, inputs)

  forward = jax.jacfwd(apply)(x)
  reverse = jax.jacrev(apply)(x)
  _, pushed = jax.jvp(apply, (x,), (tangent,))
  _, pullback = jax.vjp(apply, x)
  (pulled,) = pullback(cotangent)
  return forward, reverse, pushed, pulled


def loss(weights: Weights, x: jax.Array, target: jax.Array) -> jax.Array:
  """Returns mean squared error across output coordinates for one example."""
  return jnp.mean(jnp.square(mlp(weights, x) - target))


def grad_via_vjp(f: Callable[[_Tree], jax.Array], params: _Tree) -> _Tree:
  """Returns a scalar loss gradient using just one output direction.

  Pull back ones_like(f(params)) through jax.vjp. Check against jax.grad
  for a pytree of weights; do not build an identity matrix of parameter size.

  Args:
    f: A differentiable scalar loss, with any batch inputs bound.
    params: The pytree of real-valued parameters to differentiate.
  """
  value, pullback = jax.vjp(f, params)
  (gradient,) = pullback(jnp.ones_like(value))
  return gradient


@jax.jit
def train_step(
    weights: Weights,
    inputs: jax.Array,
    targets: jax.Array,
    learning_rate: float,
) -> tuple[Weights, jax.Array]:
  """Returns (new weights, pre-update mean loss) after one pure SGD step.

  Reject an empty batch with ValueError. Use jax.vmap to vectorize
  jax.value_and_grad(loss) with in_axes=(None, 0, 0) over a nonempty
  batch of [batch, in] inputs and [batch, out] targets. Average each gradient
  leaf over axis 0 before subtracting learning_rate * gradient. Trace the
  result with jax.make_jaxpr(train_step); do not print inside jit.
  """
  if inputs.shape[0] == 0:
    raise ValueError('Expected a nonempty batch')
  per_example = jax.vmap(jax.value_and_grad(loss), in_axes=(None, 0, 0))
  losses, gradients = per_example(weights, inputs, targets)
  updated = jax.tree_util.tree_map(
      lambda w, g: w - learning_rate * jnp.mean(g, axis=0), weights, gradients
  )
  return updated, jnp.mean(losses)


# 1.3: Byte-level BPE. A merge's position determines its new token ID.
Pair = tuple[int, int]
Merges = Sequence[Pair]


def _merge(ids: Sequence[int], pair: Pair, new_id: int) -> list[int]:
  result = []
  index = 0
  while index < len(ids):
    if index + 1 < len(ids) and (ids[index], ids[index + 1]) == pair:
      result.append(new_id)
      index += 2
    else:
      result.append(ids[index])
      index += 1
  return result


def train_bpe(text: str, vocab_size: int) -> Merges:
  """Learns ordered merges on one continuous UTF-8 stream (no pre-split).

  Reserve IDs 0..255 for bytes; reject smaller vocabularies with ValueError.
  Count overlapping adjacent pairs. Choose the most frequent, breaking ties
  by the smallest integer pair. Replace non-overlapping matches left-to-right
  with ID 256 + merge index. Stop at the vocabulary cap or when no pair is
  left. A shared helper for replacement simplifies encode too.
  """
  if vocab_size < 256:
    raise ValueError('vocab_size must be at least 256')
  ids = list(text.encode('utf-8'))
  merges = []
  while len(ids) > 1 and len(merges) < vocab_size - 256:
    counts = collections.Counter(zip(ids, ids[1:]))
    pair = min(counts, key=lambda key: (-counts[key], key))
    ids = _merge(ids, pair, 256 + len(merges))
    merges.append(pair)
  return merges


def encode(text: str, merges: Merges) -> Sequence[int]:
  """Replays learned merges in rank order on the UTF-8 bytes of new text.

  Never recompute frequencies at inference. Without merges, return byte IDs.
  """
  ids = list(text.encode('utf-8'))
  for new_id, pair in enumerate(merges, start=256):
    ids = _merge(ids, pair, new_id)
  return ids


def decode(ids: Iterable[int], merges: Merges) -> str:
  """Expands IDs to bytes and decodes UTF-8 only after concatenation.

  Build a byte vocabulary in merge order. Reject negative and out-of-range
  IDs with ValueError. Invalid UTF-8 must raise UnicodeDecodeError rather than
  silently dropping or replacing bytes.
  """
  vocab = [bytes([byte]) for byte in range(256)]
  for left, right in merges:
    vocab.append(vocab[left] + vocab[right])
  output = bytearray()
  for token in ids:
    if not 0 <= token < len(vocab):
      raise ValueError(f'Unknown token ID: {token}')
    output.extend(vocab[token])
  return output.decode('utf-8')


def compression_ratio(text: str, merges: Merges) -> float:
  """Returns UTF-8 bytes per encoded token, defined as zero for empty text."""
  return len(text.encode('utf-8')) / len(encode(text, merges)) if text else 0.0


# 1.4: LLM FLOPs, arithmetic intensity and the roofline.
class Hardware(NamedTuple):
  """Ideal single-chip limits, in decimal SI units.

  Attributes:
    peak_flops: Dense BF16 FLOPs per second.
    bandwidth: HBM bytes per second.
  """

  peak_flops: float
  bandwidth: float


H100_SXM = Hardware(989e12, 3.35e12)
TPU_V5P = Hardware(459e12, 2.765e12)


def training_flops(
    parameters: int, tokens: int, seq_len: int, layers: int, width: int
) -> int:
  """Estimates training FLOPs for packed sequences, including a short tail.

  Start with 6ND for N dense parameter uses per token and D total tokens.
  Each layer also does QKᵀ and probability-times-V: two forward products
  costing 2 * length² * width each, with two backward products per forward
  product. Count full square matrices, no triangular savings or recompute.
  Reject negative counts and nonpositive seq_len or width with ValueError.
  """
  if min(parameters, tokens, layers) < 0 or min(seq_len, width) <= 0:
    raise ValueError('Invalid count or dimension')
  full, tail = divmod(tokens, seq_len)
  pairs = full * seq_len**2 + tail**2
  return 6 * parameters * tokens + 12 * layers * width * pairs


def gemm_flops(m: int, n: int, k: int) -> int:
  """Counts two FLOPs per multiply-add; reject nonpositive sizes (ValueError)."""
  if min(m, n, k) <= 0:
    raise ValueError('GEMM dimensions must be positive')
  return 2 * m * n * k


def gemm_intensity(m: int, n: int, k: int, bytes_per_element: int = 2) -> float:
  """Returns ideal FLOPs per HBM byte for C[M,N] = A[M,K] @ B[K,N].

  A multiply-add counts as two FLOPs. Read each input once and write C once.
  Reject nonpositive dimensions or bytes per element with ValueError.
  """
  if bytes_per_element <= 0:
    raise ValueError('Bytes per element must be positive')
  return gemm_flops(m, n, k) / ((m * k + k * n + m * n) * bytes_per_element)


def ridge_point(hardware: tuple[float, float]) -> float:
  """Returns peak FLOP/s divided by HBM bytes/s (in that tuple order).

  Args:
    hardware: A pair of finite positive rates; otherwise raise ValueError.
  """
  if not all(map(math.isfinite, hardware)) or min(hardware) <= 0:
    raise ValueError('Expected positive finite hardware rates')
  peak_flops, bandwidth = hardware
  return peak_flops / bandwidth


def attainable_flops(intensity: float, hardware: tuple[float, float]) -> float:
  """Returns ideal FLOP/s: min(peak, intensity * bandwidth).

  Reuse roofline's input validation. This is a bound, not a benchmark.

  Args:
    intensity: Arithmetic intensity in FLOPs per byte.
    hardware: Peak FLOP/s and HBM bytes/s, in that order.
  """
  peak_flops, bandwidth = hardware
  if roofline(intensity, hardware) == 'MEMORY_BOUND':
    return intensity * bandwidth
  return peak_flops


def roofline(
    intensity: float, hardware: tuple[float, float]
) -> Literal['MEMORY_BOUND', 'COMPUTE_BOUND']:
  """Compares intensity with peak FLOP/s divided by bandwidth in bytes/s.

  Pass hardware as (peak_flops, bandwidth), e.g. H100_SXM or TPU_V5P.
  Classify equality at the ridge as compute-bound. Require finite values,
  nonnegative intensity and strictly positive hardware rates (ValueError).
  """
  if not math.isfinite(intensity) or intensity < 0:
    raise ValueError('Expected finite nonnegative intensity')
  if intensity < ridge_point(hardware):
    return 'MEMORY_BOUND'
  return 'COMPUTE_BOUND'
