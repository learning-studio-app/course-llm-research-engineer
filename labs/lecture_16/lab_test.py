"""Contracts for Lecture 16 or, with LAB_STARTER=1, learner code.

The four core classes (`LogicalAxesTest`, `ConfigCompileTest`,
`CheckpointResumeTest`, `ProfileReportTest`) cover the in-class functions. The
`*StretchTest` classes cover the after-class functions.
"""

import importlib
import math
import os
import pathlib
import tempfile
import unittest

# Configure 8 virtual CPU devices before JAX initializes its backend.
os.environ.setdefault('XLA_FLAGS', '--xla_force_host_platform_device_count=8')

import jax  # pylint: disable=g-import-not-at-top
import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
import numpy as np  # pylint: disable=g-import-not-at-top
import orbax.checkpoint as ocp  # pylint: disable=g-import-not-at-top

_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
lab = importlib.import_module(
    f'{__package__}.{_MODULE}' if __package__ else _MODULE
)

P = jax.sharding.PartitionSpec
NamedSharding = jax.sharding.NamedSharding


def _auto_mesh(shape, names):
  return jax.make_mesh(
      shape, names, axis_types=(jax.sharding.AxisType.Auto,) * len(shape)
  )


def _init_toy_state(key):
  k1, k2 = jax.random.split(key)
  params = {
      'w_in': jax.random.normal(k1, (8, 16), dtype=jnp.float32) * 0.2,
      'w_out': jax.random.normal(k2, (16, 8), dtype=jnp.float32) * 0.2,
      'norm': jnp.ones((8,), dtype=jnp.float32),
  }
  opt_state = jax.tree_util.tree_map(jnp.zeros_like, params)
  return params, opt_state


def _toy_step(state, batch):
  params, momentum = state

  def loss_fn(p):
    h = jnp.tanh(batch @ p['w_in'])
    out = (h @ p['w_out']) * p['norm']
    return jnp.mean(jnp.square(out - batch))

  loss, grads = jax.value_and_grad(loss_fn)(params)
  new_m = jax.tree_util.tree_map(lambda m, g: 0.9 * m + g, momentum, grads)
  new_p = jax.tree_util.tree_map(lambda p, m: p - 0.05 * m, params, new_m)
  return (new_p, new_m), {'loss': loss}


_TOY_LOGICAL_PARAMS = {
    'w_in': ('embed', 'mlp'),
    'w_out': ('mlp', 'embed'),
    'norm': ('activation_embed',),
}
_TOY_LOGICAL_STATE = (_TOY_LOGICAL_PARAMS, _TOY_LOGICAL_PARAMS)


class LogicalAxesTest(unittest.TestCase):

  def test_logical_to_partition_spec_rules_and_dedup(self):
    rules = lab.DEFAULT_LOGICAL_AXIS_RULES
    mesh_shape = {'data': 2, 'fsdp': 4, 'tensor': 1}
    self.assertEqual(
        P(('data', 'fsdp'), None),
        lab.logical_to_partition_spec(
            ('activation_batch', 'activation_mlp'), rules, mesh_shape
        ),
    )
    self.assertEqual(
        P('fsdp', None),
        lab.logical_to_partition_spec(('embed', 'embed'), rules, mesh_shape),
    )

  def test_plan_to_hybrid_flags_and_validation(self):
    flags = lab.plan_to_hybrid_flags((2, 8, 4, 2, 1), slice_size=16)
    self.assertEqual(
        {
            'ici_tp': 4,
            'dcn_tp': 1,
            'ici_cp': 1,
            'dcn_cp': 1,
            'ici_fsdp': 4,
            'dcn_fsdp': 2,
            'ici_pp': 1,
            'dcn_pp': 2,
            'ici_dp': 1,
            'dcn_dp': 2,
        },
        flags,
    )
    with self.assertRaises(ValueError):
      lab.plan_to_hybrid_flags((1, 6, 1, 1, 1), slice_size=4)

    lab.validate_axis_mapping(
        (8, 16), P('fsdp', 'tensor'), {'fsdp': 2, 'tensor': 4}
    )
    with self.assertRaises(ValueError):
      lab.validate_axis_mapping((7, 16), P('fsdp', None), {'fsdp': 2})
    with self.assertRaises(ValueError):
      lab.validate_axis_mapping((8, 8), P('fsdp', 'fsdp'), {'fsdp': 2})
    with self.assertRaises(ValueError):
      lab.validate_axis_mapping((8,), P('fsdp', None), {'fsdp': 2})


class ConfigCompileTest(unittest.TestCase):

  def test_derive_compile_audit_and_reject_nondivisible(self):
    rules = lab.DEFAULT_LOGICAL_AXIS_RULES
    key = jax.random.key(0)
    mesh = _auto_mesh((1, 2, 4), ('data', 'fsdp', 'tensor'))
    state_shardings = lab.derive_param_shardings(
        _init_toy_state, _TOY_LOGICAL_STATE, rules, mesh, key
    )
    self.assertEqual(P('fsdp', 'tensor'), state_shardings[0]['w_in'].spec)
    self.assertEqual(P('tensor', 'fsdp'), state_shardings[0]['w_out'].spec)
    self.assertTrue(all(x is None for x in state_shardings[0]['norm'].spec))

    batch_sharding = NamedSharding(mesh, P('fsdp', None))
    step = lab.make_configured_step(
        _toy_step, state_shardings, batch_sharding, mesh
    )
    abstract_state = jax.tree_util.tree_map(
        lambda a, s: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=s),
        jax.eval_shape(_init_toy_state, key),
        state_shardings,
    )
    abstract_batch = jax.ShapeDtypeStruct(
        (8, 8), jnp.float32, sharding=batch_sharding
    )
    audit = lab.audit_compiled_step(step, abstract_state, abstract_batch)
    self.assertEqual(
        {'all-reduce', 'all-gather', 'reduce-scatter', 'all-to-all'},
        set(audit['collectives']),
    )
    out_sharding = audit['output_shardings'][0][0]['w_in']
    self.assertTrue(
        out_sharding.is_equivalent_to(state_shardings[0]['w_in'], ndim=2)
    )

    def bad_init(k):
      return {'w': jax.random.normal(k, (5, 16), dtype=jnp.float32)}

    with self.assertRaises(ValueError):
      lab.derive_param_shardings(
          bad_init, {'w': ('embed', 'mlp')}, rules, mesh, key
      )


class ConfigCompileStretchTest(unittest.TestCase):
  """After-class stretch: `verify_equiv_to_nanolm`."""

  def test_matches_across_fsdp_hsdp_and_fsdp_tp(self):
    key = jax.random.key(3)
    k1, k2 = jax.random.split(jax.random.key(9))
    batches = [
        jax.random.normal(k1, (8, 8), dtype=jnp.float32),
        jax.random.normal(k2, (8, 8), dtype=jnp.float32),
    ]
    shapes = ((1, 8, 1), (2, 4, 1), (1, 2, 4))
    errors = lab.verify_equiv_to_nanolm(
        _init_toy_state,
        _toy_step,
        _TOY_LOGICAL_STATE,
        lab.DEFAULT_LOGICAL_AXIS_RULES,
        ('activation_batch', 'activation_embed'),
        shapes,
        batches,
        key,
    )
    self.assertEqual(set(shapes), set(errors))
    for err in errors.values():
      self.assertLess(err, 1e-5)


class CheckpointResumeTest(unittest.TestCase):

  def test_cursor_determinism_and_atomic_tmp_ignored(self):
    dataset = np.arange(20 * 4, dtype=np.int32).reshape(20, 4)
    c1 = lab.DeterministicDataCursor(dataset, batch_size=4, seed=13)
    _ = c1.next_batch()
    _ = c1.next_batch()
    saved = c1.get_state()
    expected_b3 = np.asarray(c1.next_batch())
    c2 = lab.DeterministicDataCursor(dataset, batch_size=4, seed=13)
    c2.set_state(saved)
    np.testing.assert_array_equal(expected_b3, np.asarray(c2.next_batch()))

    mesh_a = _auto_mesh((8,), ('fsdp',))
    mesh_b = _auto_mesh((2, 4), ('fsdp', 'tp'))
    state = {
        'w': jax.device_put(
            jnp.arange(32, dtype=jnp.bfloat16).reshape(4, 8),
            NamedSharding(mesh_a, P(None, 'fsdp')),
        )
    }
    target = {'w': NamedSharding(mesh_b, P('fsdp', 'tp'))}
    with tempfile.TemporaryDirectory() as tmp:
      lab.atomic_save_checkpoint(tmp, 2, state, saved)
      with self.assertRaises(RuntimeError):
        lab.atomic_save_checkpoint(
            tmp, 4, state, saved, simulate_failure=True
        )
      self.assertFalse((pathlib.Path(tmp) / 'step_4').exists())
      self.assertTrue((pathlib.Path(tmp) / 'step_4.tmp').is_dir())
      step, restored, restored_cursor = lab.restore_and_reshard(tmp, target)
      self.assertEqual(2, step)
      self.assertEqual(saved, restored_cursor)
      self.assertEqual(target['w'], restored['w'].sharding)
      self.assertEqual((2, 2), restored['w'].addressable_shards[0].data.shape)
      np.testing.assert_array_equal(
          np.asarray(state['w']), np.asarray(restored['w'])
      )

  def test_simulated_crash_matches_uninterrupted_run(self):
    dataset = np.asarray(
        jax.random.normal(jax.random.key(21), (32, 8), dtype=jnp.float32) * 0.25
    )
    jit_step = jax.jit(_toy_step)

    ref_cursor = lab.DeterministicDataCursor(dataset, batch_size=4, seed=5)
    ref_state = _init_toy_state(jax.random.key(1))
    ref_losses = []
    for _ in range(6):
      ref_state, metrics = jit_step(ref_state, ref_cursor.next_batch())
      ref_losses.append(float(metrics['loss']))

    mesh_before = _auto_mesh((8,), ('fsdp',))
    init_state = _init_toy_state(jax.random.key(1))
    init_shardings = jax.tree_util.tree_map(
        lambda a: NamedSharding(mesh_before, P('fsdp'))
        if a.shape[0] % 8 == 0
        else NamedSharding(mesh_before, P()),
        init_state,
    )
    init_sharded = jax.tree_util.tree_map(
        jax.device_put, init_state, init_shardings
    )
    cursor = lab.DeterministicDataCursor(dataset, batch_size=4, seed=5)

    with tempfile.TemporaryDirectory() as tmp:
      final_state, losses = lab.run_with_simulated_crash(
          jit_step, init_sharded, cursor, tmp, total_steps=6, crash_at=4
      )
    self.assertEqual(ref_cursor.get_state(), cursor.get_state())
    np.testing.assert_allclose(losses, ref_losses, atol=1e-6)
    self.assertEqual((2, 4), final_state[0]['w_in'].sharding.mesh.devices.shape)
    for rl, fl in zip(
        jax.tree_util.tree_leaves(ref_state),
        jax.tree_util.tree_leaves(final_state),
    ):
      np.testing.assert_allclose(np.asarray(fl), np.asarray(rl), atol=1e-5)


class CheckpointResumeStretchTest(unittest.TestCase):
  """After-class stretch: `orbax_async_save_restore`."""

  def test_orbax_async_save_restore_and_cross_mesh_reshard(self):
    mesh_1d = _auto_mesh((8,), ('fsdp',))
    mesh_2d = _auto_mesh((2, 4), ('fsdp', 'tp'))
    state = {
        'params': jax.device_put(
            jnp.arange(32, dtype=jnp.float32).reshape(4, 8),
            NamedSharding(mesh_1d, P(None, 'fsdp')),
        ),
        'opt_state': jax.device_put(
            jnp.zeros((4, 8), dtype=jnp.float32),
            NamedSharding(mesh_1d, P(None, 'fsdp')),
        ),
        'step': jax.device_put(jnp.int32(2), NamedSharding(mesh_1d, P())),
    }
    cursor = {'epoch': 0, 'offset': 16, 'seed': 7}

    with tempfile.TemporaryDirectory() as tmp:
      same_dir = os.path.join(tmp, 'same')
      restored_same, cur_same = lab.orbax_async_save_restore(
          same_dir, 2, state, cursor
      )
      self.assertEqual(cursor, cur_same)
      for key in state:
        np.testing.assert_array_equal(
            np.asarray(state[key]), np.asarray(restored_same[key])
        )

      reshard_dir = os.path.join(tmp, 'reshard')
      target = {
          'params': jax.ShapeDtypeStruct(
              (4, 8), jnp.float32, sharding=NamedSharding(mesh_2d, P('fsdp', 'tp'))
          ),
          'opt_state': jax.ShapeDtypeStruct(
              (4, 8), jnp.float32, sharding=NamedSharding(mesh_2d, P('fsdp', 'tp'))
          ),
          'step': jax.ShapeDtypeStruct(
              (), jnp.int32, sharding=NamedSharding(mesh_2d, P())
          ),
      }
      restored_2d, cur_2d = lab.orbax_async_save_restore(
          reshard_dir, 2, state, cursor, abstract_target=target
      )
      self.assertEqual(cursor, cur_2d)
      self.assertTrue(
          restored_2d['params'].sharding.is_equivalent_to(
              target['params'].sharding, ndim=2
          )
      )
      self.assertEqual(
          (2, 2), restored_2d['params'].addressable_shards[0].data.shape
      )
      self.assertEqual(
          ocp.utils.to_shape_dtype_struct(state['step']).shape,
          restored_2d['step'].shape,
      )
      for key in state:
        np.testing.assert_array_equal(
            np.asarray(state[key]), np.asarray(restored_2d[key])
        )


class ProfileReportTest(unittest.TestCase):

  def test_peak_memory_mfu_hfu_and_goodput(self):
    self.assertEqual((25, True), lab.peak_memory_bytes(20, 20, 20, 4, 1))
    self.assertEqual((45, False), lab.peak_memory_bytes(20, 20, 0, 4, 1))
    self.assertEqual((5, False), lab.peak_memory_bytes(0, 0, 0, 5, 0))

    mfu, hfu = lab.compute_mfu_hfu(70e9, 4_194_304, 15.0, 512, 459e12, 1.0)
    self.assertAlmostEqual(0.50, mfu, places=2)
    self.assertAlmostEqual(mfu, hfu)
    mfu_r, hfu_r = lab.compute_mfu_hfu(70e9, 4_194_304, 15.0, 512, 459e12, 2.0)
    self.assertAlmostEqual(mfu, mfu_r)
    self.assertAlmostEqual(0.67, hfu_r, places=2)

    gp_async = lab.effective_goodput(1.0, 21600, 1800, 0.5, 600)
    gp_sync = lab.effective_goodput(1.0, 21600, 1800, 120.0, 600)
    self.assertGreater(gp_async, gp_sync)
    self.assertAlmostEqual(1.0 - 1500 / 21600 - 0.5 / 1800, gp_async)

  def test_diagnose_step_breakdown_labels(self):
    self.assertEqual(
        'INPUT_BOUND', lab.diagnose_step_breakdown(1, 0.2, 3, 0.1, 0.3, 0.3)[0]
    )
    self.assertEqual(
        'COMM_BOUND', lab.diagnose_step_breakdown(1, 4, 0.2, 0.1, 0.3, 0.3)[0]
    )
    self.assertEqual(
        'MEMORY_BOUND', lab.diagnose_step_breakdown(1, 0.2, 0.1, 5, 0.3, 0.3)[0]
    )
    self.assertEqual(
        'REMAT_OVERHEAD',
        lab.diagnose_step_breakdown(5, 0.2, 0.1, 0.1, 0.45, 0.60)[0],
    )
    self.assertEqual(
        'COMPUTE_BOUND',
        lab.diagnose_step_breakdown(5, 0.2, 0.1, 0.1, 0.55, 0.55)[0],
    )


class ProfileReportStretchTest(unittest.TestCase):
  """After-class stretch: `young_daly_checkpoint_interval_s`."""

  def test_young_daly_scales_with_sqrt_stall(self):
    sync = lab.young_daly_checkpoint_interval_s(20_000, 180)
    async_ = lab.young_daly_checkpoint_interval_s(20_000, 2)
    self.assertAlmostEqual(math.sqrt(90), sync / async_)
    self.assertAlmostEqual(math.sqrt(80_000), async_)
    with self.assertRaises(ValueError):
      lab.young_daly_checkpoint_interval_s(0, 2)


if __name__ == '__main__':
  unittest.main()
