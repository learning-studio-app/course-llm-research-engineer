"""Contracts for the reference lab or, with LAB_STARTER=1, learner code.

The four core classes (`BudgetTest`, `JacobianTest`, `BpeTest`, `RooflineTest`)
cover the in-class functions. The `*StretchTest` classes cover the after-class
functions, so a core class can pass before the stretch work is done.
"""

import importlib
import os
import unittest

import jax
import jax.numpy as jnp
import numpy as np

# Support both an installed package and a standalone copy of this directory.
_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
lab = importlib.import_module(
    f'{__package__}.{_MODULE}' if __package__ else _MODULE
)


class BudgetTest(unittest.TestCase):

  def test_cast_halves_float_bytes_without_changing_ids(self):
    tree = ([jnp.ones((2, 3), jnp.float32)], jnp.int32(7))
    cast = lab.cast_floating(tree, jnp.bfloat16)
    self.assertEqual(7, lab.count_params(cast))
    self.assertEqual(28, lab.tree_bytes(tree))
    self.assertEqual(16, lab.tree_bytes(cast))
    self.assertEqual(jnp.bfloat16, cast[0][0].dtype)
    self.assertEqual(jnp.int32, cast[1].dtype)
    self.assertEqual(7, int(cast[1]))

  def test_metadata_and_numpy_arrays_are_not_cast(self):
    descriptor = jax.ShapeDtypeStruct((100, 100), jnp.float32)
    tree = (np.ones(3, np.float32), 2.5, descriptor, 'layer')
    result = lab.cast_floating(tree, jnp.bfloat16)
    self.assertEqual(12, lab.tree_bytes(result))
    self.assertEqual(np.float32, result[0].dtype)
    self.assertEqual((2.5, descriptor, 'layer'), result[1:])

  def test_nested_mixed_dtypes_scalars_and_empty_leaves(self):
    tree = {
        'blocks': [(jnp.ones((2, 3)), np.zeros((3,), np.float16))],
        'scale': 1.0,
        'unused': [None, np.empty((0, 8))],
    }
    self.assertEqual((10, 20, 160), lab.memory_budget(tree))

  def test_empty_tree(self):
    self.assertEqual((0, 0, 0), lab.memory_budget({}))

  def test_large_shape_without_allocating_weights(self):
    weights = jax.ShapeDtypeStruct((65536, 65536), jnp.bfloat16)
    self.assertEqual((2**32, 2**33, 2**36), lab.memory_budget(weights))

  def test_tied_weights_count_per_occurrence(self):
    embedding = jnp.ones((3, 2))
    self.assertEqual((12, 24, 192), lab.memory_budget([embedding, embedding]))


class JacobianTest(unittest.TestCase):

  def test_mlp_and_scalar_loss(self):
    weights = (jnp.array([[2.0]]), jnp.array([[3.0, -1.0]]))
    # tanh(log(3) / 2) = 0.5, so the squared errors are 0.25 and 2.25.
    x = jnp.array([np.log(3) / 4])
    predicted = lab.mlp(weights, x)
    value = lab.loss(weights, x, jnp.ones(2))
    np.testing.assert_allclose(predicted, [1.5, -0.5], atol=1e-6)
    self.assertEqual((), value.shape)
    self.assertAlmostEqual(1.25, float(value), places=5)

  def test_scalar_loss_needs_one_cotangent_for_all_parameters(self):
    weights = (jnp.ones((2, 3)), jnp.ones((3, 1)))
    inputs, target = jnp.array([-1.0, 1.5]), jnp.array([2.0])

    def objective(params):
      return lab.loss(params, inputs, target)

    gradient = lab.grad_via_vjp(objective, weights)
    expected = jax.grad(objective)(weights)
    np.testing.assert_allclose(gradient[0], expected[0], atol=1e-6)
    np.testing.assert_allclose(gradient[1], expected[1], atol=1e-6)

  def test_rectangular_jacobian_and_adjoint(self):
    up = jnp.array([[1.0, 2.0], [-1.0, 0.0]])
    down = jnp.array([[2.0, 1.0, 0.0], [1.0, -1.0, 3.0]])
    x = jnp.array([0.0, np.log(3) / 2])
    tangent = jnp.array([1.0, -2.0])
    cotangent = jnp.array([2.0, 0.5, -1.0])

    forward, reverse, pushed, pulled = lab.jacobian_products(
        (up, down), x, tangent, cotangent
    )

    # tanh' at the two preactivations is [3/4, 1].
    expected = jnp.array([[3.5, -1.5], [-1.25, -0.75], [6.0, 0.0]])
    self.assertEqual((3, 2), forward.shape)
    self.assertEqual((3, 2), reverse.shape)
    self.assertTrue(jnp.allclose(forward, expected))
    self.assertTrue(jnp.allclose(reverse, expected))
    self.assertEqual((3,), pushed.shape)
    self.assertEqual((2,), pulled.shape)
    self.assertTrue(jnp.allclose(pushed, forward @ tangent))
    self.assertTrue(jnp.allclose(pulled, cotangent @ reverse))
    self.assertTrue(jnp.allclose(cotangent @ pushed, pulled @ tangent))

  def test_batched_sgd_updates_both_projections(self):
    # For x=1 and -1 the predictions are 1 and -1, targets are 0 and 1.
    # The mean gradients are 4.5 for up and 1.5 for down.
    up = np.log(3) / 2
    weights = (jnp.array([[up]]), jnp.array([[2.0]]))
    inputs = jnp.array([[1.0], [-1.0]])
    targets = jnp.array([[0.0], [1.0]])

    updated, value = lab.train_step(weights, inputs, targets, 0.1)

    self.assertAlmostEqual(2.5, float(value), places=5)
    np.testing.assert_allclose(updated[0], [[up - 0.45]], atol=1e-6)
    np.testing.assert_allclose(updated[1], [[1.85]], atol=1e-6)

  def test_trace_step_with_abstract_inputs(self):
    weights = (jnp.ones((3, 2)), jnp.ones((2, 1)))
    inputs = jax.ShapeDtypeStruct((4, 3), jnp.float32)
    targets = jax.ShapeDtypeStruct((4, 1), jnp.float32)
    trace = jax.make_jaxpr(lab.train_step, return_shape=True)
    _, (updated, value) = trace(weights, inputs, targets, 0.01)
    self.assertEqual((3, 2), updated[0].shape)
    self.assertEqual((2, 1), updated[1].shape)
    self.assertEqual((), value.shape)

  def test_empty_batch_is_rejected(self):
    weights = (jnp.ones((1, 2)), jnp.ones((2, 1)))
    with self.assertRaises(ValueError):
      lab.train_step(weights, jnp.empty((0, 1)), jnp.empty((0, 1)), 0.1)


class JacobianStretchTest(unittest.TestCase):
  """After-class stretch: a full Jacobian from JVP columns and VJP rows."""

  def test_two_columns_versus_three_rows(self):
    # f: R² → R³ needs 2 forward directions or 3 reverse directions.
    matrix = jnp.array([[1.0, 2.0], [3.0, 4.0], [-1.0, 1.0]])
    x = jnp.array([0.1, 0.2])

    def project(vector):
      return jnp.tanh(matrix @ vector)

    columns = lab.jacobian_by_jvp_columns(project, x)
    rows = lab.jacobian_by_vjp_rows(project, x)
    self.assertEqual((3, 2), columns.shape)
    self.assertEqual((3, 2), rows.shape)
    np.testing.assert_allclose(columns, jax.jacfwd(project)(x), atol=1e-6)
    np.testing.assert_allclose(rows, jax.jacrev(project)(x), atol=1e-6)


class BpeTest(unittest.TestCase):

  def test_ties_choose_smallest_integer_pair_not_first_seen(self):
    self.assertEqual([(97, 98)], lab.train_bpe('zab', 257))

  def test_overlaps_count_but_are_not_replaced_twice(self):
    self.assertEqual([(122, 122)], lab.train_bpe('azzz', 257))
    self.assertEqual([256, 122], lab.encode('zzz', [(122, 122)]))

  def test_nested_merges_stop_when_one_token_remains(self):
    merges = lab.train_bpe('abab', 300)
    self.assertEqual([(97, 98), (256, 256)], merges)
    self.assertEqual([257, 97], lab.encode('ababa', merges))
    self.assertEqual('ababa', lab.decode([257, 97], merges))

  def test_rank_takes_priority_over_leftmost_pair(self):
    self.assertEqual([97, 256], lab.encode('abc', [(98, 99), (97, 98)]))

  def test_byte_only_vocabulary_preserves_split_codepoint(self):
    self.assertEqual([], lab.train_bpe('éé', 256))
    self.assertEqual([195, 169], lab.encode('é', []))
    self.assertEqual('é', lab.decode(np.array([195, 169]), []))

  def test_empty_corpus(self):
    self.assertEqual([], lab.train_bpe('', 300))
    self.assertEqual([], lab.encode('', [(97, 98)]))
    self.assertEqual('', lab.decode([], []))

  def test_exact_round_trip_on_unseen_unicode_and_whitespace(self):
    merges = lab.train_bpe('東京 café 📚 東京 café 📚', 270)
    text = '東京\t\x00 café  cafe\u0301\r\n📚🚀'
    self.assertEqual(text, lab.decode(lab.encode(text, merges), merges))

  def test_missing_byte_ids_rejected(self):
    with self.assertRaises(ValueError):
      lab.train_bpe('a', 255)

  def test_negative_id_is_not_a_python_index(self):
    with self.assertRaises(ValueError):
      lab.decode([-1], [(97, 98)])

  def test_unknown_id_rejected(self):
    with self.assertRaises(ValueError):
      lab.decode([256], [])

  def test_truncated_utf8_rejected(self):
    with self.assertRaisesRegex(UnicodeDecodeError, 'utf-8'):
      lab.decode([195], [])


class BpeStretchTest(unittest.TestCase):
  """After-class stretch: `compression_ratio`."""

  def test_compression_counts_utf8_bytes_not_characters(self):
    self.assertEqual(2.0, lab.compression_ratio('éé', [(195, 169)]))
    self.assertEqual(0.0, lab.compression_ratio('', []))


class RooflineTest(unittest.TestCase):

  def test_rectangular_gemm(self):
    # 48 FLOPs; read 8 + 12 elements, write 6.
    self.assertAlmostEqual(48 / 52, lab.gemm_intensity(2, 3, 4))
    self.assertAlmostEqual(48 / 104, lab.gemm_intensity(2, 3, 4, 4))

  def test_zero_byte_width_rejected(self):
    with self.assertRaises(ValueError):
      lab.gemm_intensity(2, 3, 4, 0)

  def test_decode_and_prefill_canonical_points(self):
    decode = lab.gemm_intensity(1, 4096, 4096)
    prefill = lab.gemm_intensity(8192, 4096, 4096)
    self.assertEqual(33554432, lab.gemm_flops(1, 4096, 4096))
    self.assertAlmostEqual(0.999511957, decode)
    self.assertAlmostEqual(1638.4, prefill)
    self.assertEqual('MEMORY_BOUND', lab.roofline(decode, lab.H100_SXM))
    self.assertEqual('MEMORY_BOUND', lab.roofline(decode, lab.TPU_V5P))
    self.assertEqual('COMPUTE_BOUND', lab.roofline(prefill, lab.H100_SXM))
    self.assertEqual('COMPUTE_BOUND', lab.roofline(prefill, lab.TPU_V5P))

  def test_attainable_rate_increases_then_saturates(self):
    self.assertAlmostEqual(295.22, lab.ridge_point(lab.H100_SXM), places=2)
    self.assertAlmostEqual(166.00, lab.ridge_point(lab.TPU_V5P), places=2)
    self.assertEqual(3.35e12, lab.attainable_flops(1, lab.H100_SXM))
    self.assertEqual(989e12, lab.attainable_flops(1600, lab.H100_SXM))

  def test_ridge_is_compute_bound(self):
    hardware = lab.Hardware(1000, 10)
    self.assertEqual('MEMORY_BOUND', lab.roofline(99.99, hardware))
    self.assertEqual('COMPUTE_BOUND', lab.roofline(100, hardware))

  def test_same_gemm_different_chips(self):
    intensity = lab.gemm_intensity(600, 600, 600)
    self.assertEqual('MEMORY_BOUND', lab.roofline(intensity, lab.H100_SXM))
    self.assertEqual('COMPUTE_BOUND', lab.roofline(intensity, lab.TPU_V5P))

  def test_nonfinite_intensity_rejected(self):
    with self.assertRaises(ValueError):
      lab.roofline(float('nan'), lab.H100_SXM)

  def test_zero_bandwidth_rejected(self):
    with self.assertRaises(ValueError):
      lab.roofline(1.0, lab.Hardware(100, 0))


class RooflineStretchTest(unittest.TestCase):
  """After-class stretch: `training_flops`."""

  def test_full_and_partial_sequences(self):
    # 600 parameter FLOPs + 12 * 2 * 3 * (4² + 4² + 2²) attention FLOPs.
    self.assertEqual(3192, lab.training_flops(10, 10, 4, 2, 3))

  def test_no_attention_layers(self):
    self.assertEqual(120, lab.training_flops(5, 4, 4, 0, 2))

  def test_no_training_tokens(self):
    self.assertEqual(0, lab.training_flops(10, 0, 4, 2, 3))

  def test_invalid_sequence_length(self):
    with self.assertRaises(ValueError):
      lab.training_flops(10, 1, 0, 2, 3)

  def test_negative_token_count(self):
    with self.assertRaises(ValueError):
      lab.training_flops(10, -1, 4, 2, 3)


if __name__ == '__main__':
  unittest.main()
