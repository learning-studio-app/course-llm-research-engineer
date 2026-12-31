"""Contracts for Lecture 13 or, with LAB_STARTER=1, learner code.

The four core classes (`MeshPytreeTest`, `CollectiveCostTest`,
`DataParallelTest`, `FsdpTest`) cover the in-class functions. The `*StretchTest`
classes cover the after-class functions.
"""

import importlib
import math
import os
import unittest

# Configure 8 virtual CPU devices before JAX initializes its backend.
os.environ.setdefault('XLA_FLAGS', '--xla_force_host_platform_device_count=8')

import jax  # pylint: disable=g-import-not-at-top
import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
import numpy as np  # pylint: disable=g-import-not-at-top

_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
lab = importlib.import_module(
    f'{__package__}.{_MODULE}' if __package__ else _MODULE
)

P = jax.sharding.PartitionSpec
NamedSharding = jax.sharding.NamedSharding


def _init_mlp_state(key):
  k1, k2 = jax.random.split(key)
  params = {
      'w1': jax.random.normal(k1, (16, 32), dtype=jnp.float32) * 0.2,
      'w2': jax.random.normal(k2, (32, 8), dtype=jnp.float32) * 0.2,
      'b2': jnp.zeros((8,), dtype=jnp.float32),
  }
  opt_state = jax.tree_util.tree_map(jnp.zeros_like, params)
  return params, opt_state


def _mlp_train_step(state, batch):
  params, momentum = state

  def loss_fn(p):
    hidden = jnp.tanh(batch['x'] @ p['w1'])
    preds = hidden @ p['w2'] + p['b2']
    return jnp.mean(jnp.square(preds - batch['y']))

  loss, grads = jax.value_and_grad(loss_fn)(params)
  new_momentum = jax.tree_util.tree_map(
      lambda m, g: 0.9 * m + g, momentum, grads
  )
  new_params = jax.tree_util.tree_map(
      lambda p, m: p - 0.05 * m, params, new_momentum
  )
  return (new_params, new_momentum), {'loss': loss}


def _make_batches(seed, steps, batch_size=16):
  key = jax.random.key(seed)
  batches = []
  for _ in range(steps):
    key, kx, ky = jax.random.split(key, 3)
    batches.append({
        'x': jax.random.normal(kx, (batch_size, 16), dtype=jnp.float32),
        'y': jax.random.normal(ky, (batch_size, 8), dtype=jnp.float32),
    })
  return batches


class MeshPytreeTest(unittest.TestCase):

  def test_eight_virtual_devices_and_mesh_placement(self):
    self.assertEqual(8, jax.device_count())
    mesh = lab.make_device_mesh((4, 2), ('fsdp', 'tp'))
    self.assertEqual({'fsdp': 4, 'tp': 2}, dict(mesh.shape))
    arr = jnp.ones((64, 128), dtype=jnp.bfloat16)
    sharded = lab.shard_tree(
        {'w': arr, 's': jnp.int32(3)}, mesh, {'w': P('fsdp', 'tp'), 's': P()}
    )
    self.assertEqual((64, 128), sharded['w'].shape)
    self.assertEqual((16, 64), sharded['w'].addressable_shards[0].data.shape)
    # 16 * 64 * 2 bytes for w + 4 bytes for int32 scalar.
    self.assertEqual(2052, lab.local_tree_bytes(sharded))
    self.assertEqual(2048, lab.local_tree_bytes(sharded['w']))

  def test_sharded_init_matches_direct_placement(self):
    mesh = lab.make_device_mesh((4, 2), ('fsdp', 'tp'))
    shardings = {'w': NamedSharding(mesh, P('fsdp', 'tp'))}

    def init_fn(k):
      return {'w': jax.random.normal(k, (64, 128), dtype=jnp.float32)}

    direct = lab.shard_tree(
        init_fn(jax.random.key(0)), mesh, {'w': P('fsdp', 'tp')}
    )
    compiled = lab.sharded_init(init_fn, jax.random.key(0), shardings)
    self.assertEqual(shardings['w'], compiled['w'].sharding)
    self.assertEqual((16, 64), compiled['w'].addressable_shards[0].data.shape)
    np.testing.assert_allclose(np.asarray(compiled['w']), np.asarray(direct['w']))

  def test_incompatible_mesh_size_and_duplicate_names_rejected(self):
    with self.assertRaises(ValueError):
      lab.make_device_mesh((2, 2), ('fsdp', 'tp'))
    with self.assertRaises(ValueError):
      lab.make_device_mesh((4, 2), ('x', 'x'))
    with self.assertRaises(ValueError):
      lab.make_device_mesh((4, 2), ('x',))


class CollectiveCostTest(unittest.TestCase):

  def test_canonical_ring_collective_times(self):
    ag = lab.all_gather_time(1.6e9, 8, 400e9)
    rs = lab.reduce_scatter_time(1.6e9, 8, 400e9)
    ar = lab.all_reduce_time(1.6e9, 8, 400e9)
    self.assertAlmostEqual(3.5e-3, ag)
    self.assertAlmostEqual(ag, rs)
    self.assertAlmostEqual(7.0e-3, ar)

  def test_single_device_and_zero_bytes_return_zero(self):
    self.assertEqual(0.0, lab.all_gather_time(1e9, 1, 100e9, latency_s=1e-5))
    self.assertEqual(0.0, lab.all_reduce_time(0.0, 8, 100e9, latency_s=1e-5))
    self.assertEqual(0.0, lab.all_to_all_time(1e9, 1, 100e9, topology='switch'))

  def test_latency_and_all_to_all_topologies(self):
    self.assertAlmostEqual(4e-5, lab.all_gather_time(16, 8, 1e12, latency_s=1e-5))
    self.assertAlmostEqual(
        1e-3, lab.all_to_all_time(1.6e9, 8, 400e9, topology='ring')
    )
    self.assertAlmostEqual(
        (7 / 64) * 1.6e9 / 400e9,
        lab.all_to_all_time(1.6e9, 8, 400e9, topology='switch'),
    )
    with self.assertRaises(ValueError):
      lab.all_to_all_time(1.0, 8, 1.0, topology='mesh')

  def test_critical_link_tokens_nvlink_and_ib(self):
    dp_nv = lab.critical_link_tokens(989e12, 450e9, mode='dp')
    fsdp_nv = lab.critical_link_tokens(989e12, 450e9, mode='fsdp')
    self.assertAlmostEqual(1465.185, dp_nv, places=2)
    self.assertAlmostEqual(2197.778, fsdp_nv, places=2)
    self.assertAlmostEqual(1.5 * dp_nv, fsdp_nv)
    with self.assertRaises(ValueError):
      lab.critical_link_tokens(989e12, 450e9, mode='tp')


class CollectiveCostStretchTest(unittest.TestCase):
  """After-class stretch: `torus_all_reduce_time`."""

  def test_2d_torus_doubles_bandwidth_and_cuts_hops(self):
    line = lab.torus_all_reduce_time(1.6e9, (64,), 100e9)
    grid = lab.torus_all_reduce_time(1.6e9, (8, 8, 1), 100e9)
    self.assertAlmostEqual(line, lab.all_reduce_time(1.6e9, 64, 100e9))
    self.assertAlmostEqual(0.5 * line, grid)
    # Latency-dominated regime: 64 hops vs 8 + 8 = 16 hops (4x lower).
    lat_line = lab.torus_all_reduce_time(8, (64,), 1e15, latency_s=1e-6)
    lat_grid = lab.torus_all_reduce_time(8, (8, 8), 1e15, latency_s=1e-6)
    self.assertAlmostEqual(4.0, lat_line / lat_grid)
    self.assertEqual(0.0, lab.torus_all_reduce_time(1e9, (1, 1), 100e9))


class DataParallelTest(unittest.TestCase):

  def test_dp_matches_single_device_and_emits_all_reduce(self):
    mesh = lab.make_device_mesh((8,), ('data',))
    replicated = NamedSharding(mesh, P())
    batch_sharding = NamedSharding(mesh, P('data', None))
    dp_step = lab.make_dp_step(_mlp_train_step, mesh, axis_name='data')

    ref_state = _init_mlp_state(jax.random.key(42))
    dp_state = jax.tree_util.tree_map(
        lambda a: jax.device_put(a, replicated), ref_state
    )
    batches = _make_batches(7, steps=3, batch_size=16)

    for batch in batches:
      ref_state, ref_metrics = _mlp_train_step(ref_state, batch)
      sharded_batch = jax.tree_util.tree_map(
          lambda a: jax.device_put(a, batch_sharding), batch
      )
      dp_state, dp_metrics = dp_step(dp_state, sharded_batch)
      self.assertAlmostEqual(
          float(ref_metrics['loss']), float(dp_metrics['loss']), places=5
      )
      loss_sharding = dp_metrics['loss'].sharding
      self.assertIsInstance(loss_sharding, NamedSharding)
      self.assertEqual(replicated, loss_sharding)
      self.assertEqual(P(), loss_sharding.spec)

    for ref_leaf, dp_leaf in zip(
        jax.tree_util.tree_leaves(ref_state), jax.tree_util.tree_leaves(dp_state)
    ):
      np.testing.assert_allclose(
          np.asarray(dp_leaf), np.asarray(ref_leaf), atol=1e-5, rtol=1e-5
      )
      sharding = dp_leaf.sharding
      self.assertIsInstance(sharding, NamedSharding)
      self.assertEqual(replicated, sharding)
      self.assertEqual(P(), sharding.spec)

    sample_batch = jax.tree_util.tree_map(
        lambda a: jax.device_put(a, batch_sharding), batches[0]
    )
    self.assertEqual(
        lab.local_tree_bytes(ref_state), lab.local_tree_bytes(dp_state)
    )
    self.assertEqual(
        lab.local_tree_bytes(batches[0]) // 8,
        lab.local_tree_bytes(sample_batch),
    )

    # Uncommitted single-device inputs must still emit mesh-replicated outputs
    # (plain jax.jit(train_step) leaves them on SingleDeviceSharding).
    auto_state, auto_metrics = dp_step(ref_state, batches[0])
    for leaf in jax.tree_util.tree_leaves((auto_state, auto_metrics)):
      sharding = leaf.sharding
      self.assertIsInstance(sharding, NamedSharding)
      self.assertEqual(replicated, sharding)
      self.assertEqual(P(), sharding.spec)

    # Committed replicated batch violates in_shardings=(replicated, P('data',)).
    wrong_batch = jax.tree_util.tree_map(
        lambda a: jax.device_put(a, replicated), batches[0]
    )
    with self.assertRaises(ValueError):
      dp_step(dp_state, wrong_batch)

    counts = lab.count_hlo_collectives(dp_step, dp_state, sample_batch)
    self.assertEqual(
        {'all-reduce', 'all-gather', 'reduce-scatter', 'all-to-all'},
        set(counts),
    )
    self.assertGreaterEqual(counts['all-reduce'], 1)


class FsdpTest(unittest.TestCase):

  def test_zero_memory_bytes_stages(self):
    p = 10_000_000_000
    self.assertEqual(160e9, lab.zero_memory_bytes(p, 8, 0))
    self.assertEqual(55e9, lab.zero_memory_bytes(p, 8, 1))
    self.assertEqual(37.5e9, lab.zero_memory_bytes(p, 8, 2))
    self.assertEqual(20e9, lab.zero_memory_bytes(p, 8, 3))
    with self.assertRaises(ValueError):
      lab.zero_memory_bytes(p, 8, 4)

  def test_build_fsdp_shardings_rules(self):
    mesh = lab.make_device_mesh((8,), ('fsdp',))
    abstract = {
        'wte': jax.ShapeDtypeStruct((10, 8), jnp.float32),
        'blocks': {
            'w': jax.ShapeDtypeStruct((32, 8, 10), jnp.float32),
            'attn_norm': jax.ShapeDtypeStruct((32, 8), jnp.float32),
        },
        'scale': jax.ShapeDtypeStruct((8,), jnp.float32),
        'odd': jax.ShapeDtypeStruct((10, 10), jnp.float32),
    }
    shardings = lab.build_fsdp_shardings(abstract, mesh)
    self.assertEqual(P(None, 'fsdp'), shardings['wte'].spec)
    self.assertEqual(P(None, 'fsdp', None), shardings['blocks']['w'].spec)
    self.assertEqual(P(), shardings['blocks']['attn_norm'].spec)
    self.assertEqual(P(), shardings['scale'].spec)
    self.assertEqual(P(), shardings['odd'].spec)

  def test_fsdp_step_matches_single_device_and_shards_memory(self):
    mesh = lab.make_device_mesh((8,), ('fsdp',))
    abstract = jax.eval_shape(_init_mlp_state, jax.random.key(42))
    state_shardings = lab.build_fsdp_shardings(abstract, mesh)
    fsdp_step = lab.make_fsdp_step(_mlp_train_step, state_shardings, mesh)

    ref_state = _init_mlp_state(jax.random.key(42))
    fsdp_state = lab.sharded_init(
        _init_mlp_state, jax.random.key(42), state_shardings
    )
    # w1 (16, 32) and w2 (32, 8) shard 8-way; b2 (8,) stays replicated.
    expected_local = 0
    for leaf, sharding in zip(
        jax.tree_util.tree_leaves(abstract),
        jax.tree_util.tree_leaves(state_shardings),
    ):
      denom = 8 if any(a is not None for a in sharding.spec) else 1
      expected_local += math.prod(leaf.shape) * leaf.dtype.itemsize // denom
    self.assertEqual(expected_local, lab.local_tree_bytes(fsdp_state))

    batches = _make_batches(7, steps=3, batch_size=16)
    batch_sharding = NamedSharding(mesh, P('fsdp', None))
    replicated = NamedSharding(mesh, P())
    for batch in batches:
      ref_state, ref_metrics = _mlp_train_step(ref_state, batch)
      sharded_batch = jax.tree_util.tree_map(
          lambda a: jax.device_put(a, batch_sharding), batch
      )
      fsdp_state, fsdp_metrics = fsdp_step(fsdp_state, sharded_batch)
      self.assertAlmostEqual(
          float(ref_metrics['loss']), float(fsdp_metrics['loss']), places=5
      )
      loss_sharding = fsdp_metrics['loss'].sharding
      self.assertIsInstance(loss_sharding, NamedSharding)
      self.assertEqual(replicated, loss_sharding)
      self.assertEqual(P(), loss_sharding.spec)

    for ref_leaf, fsdp_leaf, expected_sharding in zip(
        jax.tree_util.tree_leaves(ref_state),
        jax.tree_util.tree_leaves(fsdp_state),
        jax.tree_util.tree_leaves(state_shardings),
    ):
      np.testing.assert_allclose(
          np.asarray(fsdp_leaf), np.asarray(ref_leaf), atol=1e-5, rtol=1e-5
      )
      sharding = fsdp_leaf.sharding
      self.assertIsInstance(sharding, NamedSharding)
      self.assertEqual(expected_sharding, sharding)
      self.assertEqual(expected_sharding.spec, sharding.spec)

    full_bytes = lab.local_tree_bytes(ref_state)
    sharded_bytes = lab.local_tree_bytes(fsdp_state)
    self.assertEqual(expected_local, sharded_bytes)
    self.assertLess(sharded_bytes, full_bytes)

    sample_batch = jax.tree_util.tree_map(
        lambda a: jax.device_put(a, batch_sharding), batches[0]
    )
    counts = lab.count_hlo_collectives(fsdp_step, fsdp_state, sample_batch)
    self.assertGreaterEqual(counts['all-gather'], 1)

    # Committed replicated state violates FSDP in_shardings (plain jax.jit
    # would accept it silently).
    rep_state = jax.tree_util.tree_map(
        lambda a: jax.device_put(a, replicated), ref_state
    )
    with self.assertRaises(ValueError):
      fsdp_step(rep_state, sample_batch)


class FsdpStretchTest(unittest.TestCase):
  """After-class stretch: `build_hsdp_shardings`."""

  def test_hsdp_shards_batch_2d_and_weights_fsdp_only(self):
    mesh = lab.make_device_mesh((2, 4), ('dp', 'fsdp'))
    abstract = {'w': jax.ShapeDtypeStruct((16, 8), jnp.float32)}
    state_shardings, batch_sharding = lab.build_hsdp_shardings(abstract, mesh)
    self.assertEqual(P('fsdp', None), state_shardings['w'].spec)
    self.assertEqual(P(('dp', 'fsdp'), None), batch_sharding.spec)
    placed = jax.device_put(jnp.ones((16, 8), jnp.float32), state_shardings['w'])
    self.assertEqual((4, 8), placed.addressable_shards[0].data.shape)


if __name__ == '__main__':
  unittest.main()
