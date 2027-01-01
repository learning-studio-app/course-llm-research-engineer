"""Contracts for the reference or, with LAB_STARTER=1, learner code."""

import os

# Eight virtual CPU devices. This must happen before jax is imported.
if 'device_count' not in os.environ.get('XLA_FLAGS', ''):
  os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '')
                             + ' --xla_force_host_platform_device_count=8')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')  # Quiet XLA warnings.

# pylint: disable=wrong-import-position
from dataclasses import replace
import importlib
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

_MODULE = 'exercises' if os.environ.get('LAB_STARTER') == '1' else 'solutions'
llm = importlib.import_module(_MODULE)

P = jax.sharding.PartitionSpec


def _story():
  """Short, regular English: whole words matter, so a bigram is not enough."""
  rng = np.random.default_rng(0)
  who = ['the old sailor', 'a young clerk', 'the quiet baker', 'my tall uncle']
  did = ['mended', 'painted', 'carried', 'counted']
  what = ['the blue boat', 'a brass clock', 'nine loaves', 'the iron key']
  pick = lambda words: words[rng.integers(len(words))]
  return '\n\n'.join(
      ' '.join(f'{pick(who)} {pick(did)} {pick(what)}.' for _ in range(6))
      for _ in range(40))


STORY = _story()
CFG = llm.project_config(280, d_model=32, max_seq_len=16, d_ff=48)
RUN = llm.RunConfig(steps=20, batch_size=8, seq_len=16, learning_rate=3e-3,
                    warmup_steps=5, eval_every=10)
MESHES = {'dp': ((8,), ('data',)), 'fsdp': ((8,), ('data',)),
          'tp': ((4,), ('model',)), 'fsdp_tp': ((4, 2), ('data', 'model'))}
_CACHE = {}


def _mesh(strategy):
  return llm.make_mesh(*MESHES[strategy])


def _corpus():
  if 'corpus' not in _CACHE:
    _CACHE['corpus'] = llm.prepare_corpus(STORY, 280)
  return _CACHE['corpus']


def _single():
  """The one-device run every strategy must reproduce."""
  if 'single' not in _CACHE:
    _CACHE['single'] = llm.fit(_corpus(), CFG, RUN)
  return _CACHE['single']


def _state():
  """The step-0 state, built once. jit is much faster than op by op."""
  if 'state' not in _CACHE:
    _CACHE['state'] = jax.jit(llm.init_state, static_argnums=(0, 1))(CFG, RUN)
  return _CACHE['state']


def _abstract_state(cfg):
  return jax.eval_shape(lambda: llm.init_state(cfg, RUN))


def _assert_close(test, got, want, rtol=1e-5):
  """Every weight matrix agrees to rtol, relative to its own size."""
  got = jax.tree_util.tree_leaves_with_path(got)
  want = jax.tree_util.tree_leaves(want)
  test.assertEqual(len(want), len(got))
  for (path, a), b in zip(got, want):
    a, b = np.asarray(a), np.asarray(b)
    error = np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12)
    test.assertLess(error, rtol, jax.tree_util.keystr(path))


class MeshRulesTest(unittest.TestCase):

  def test_make_mesh(self):
    mesh = llm.make_mesh((4, 2), ('data', 'model'))
    self.assertEqual({'data': 4, 'model': 2}, dict(mesh.shape))
    self.assertEqual(4, llm.make_mesh((4,), ('model',)).devices.size)
    for bad in (((16,), ('data',)), ((2, 2), ('data',)), ((2, 2), ('a', 'a'))):
      with self.assertRaises(ValueError):
        llm.make_mesh(*bad)

  def test_partition_rules(self):
    rules = {'embed': 'data', 'mlp': 'model', 'heads': 'data'}
    shape = {'data': 4, 'model': 1}
    # A mesh axis of size 1 splits nothing, and no axis is used twice.
    self.assertEqual(
        P(None, 'data', None, None),
        llm.logical_to_partition_spec(
            ('layers', 'embed', 'mlp', 'heads'), rules, shape))

  def test_specs_of_the_matrices(self):
    abstract = _abstract_state(CFG).params
    want = {
        'dp': {'wq': P(None, None, None), 'wte': P(None, None)},
        'fsdp': {'wq': P(None, 'data', None), 'wo': P(None, None, 'data'),
                 'wte': P(None, 'data')},
        'tp': {'wq': P(None, None, 'model'), 'wo': P(None, 'model', None),
               'w_up': P(None, None, 'model'), 'wte': P(None, None)},
        'fsdp_tp': {'w_gate': P(None, 'data', 'model'),
                    'w_down': P(None, 'model', 'data')},
    }
    for strategy, expected in want.items():
      with self.subTest(strategy):
        specs = llm.param_specs(
            abstract, strategy, dict(_mesh(strategy).shape))
        flat = {**specs['blocks'], 'wte': specs['wte']}
        for name, spec in expected.items():
          self.assertEqual(spec, flat[name], name)

  def test_every_leaf_divides(self):
    old = llm.ModelConfig(vocab_size=283, d_model=32, n_heads=8, d_ff=48)
    for cfg in (CFG, old):
      abstract = _abstract_state(cfg).params
      for strategy in llm.STRATEGIES:
        shape = dict(_mesh(strategy).shape)
        specs = llm.param_specs(abstract, strategy, shape)
        leaves = jax.tree_util.tree_leaves(abstract)
        flat = jax.tree_util.tree_leaves(
            specs, is_leaf=lambda x: isinstance(x, P))
        self.assertEqual(len(leaves), len(flat))
        for leaf, spec in zip(leaves, flat):
          self.assertEqual(leaf.ndim, len(spec))
          for size, axis in zip(leaf.shape, spec):
            self.assertEqual(0, size % shape.get(axis, 1))

  def test_bad_layouts_are_refused(self):
    with self.assertRaises(ValueError):
      llm.logical_axes('w_new')
    with self.assertRaises(ValueError):
      llm.axis_rules('pipeline')
    with self.assertRaises(ValueError):  # 44 columns over 8 devices.
      llm.param_specs({'w_up': jax.ShapeDtypeStruct((2, 32, 44), jnp.float32)},
                      'tp', {'model': 8})
    with self.assertRaises(ValueError):  # Four KV heads over 8 devices.
      llm.state_shardings(CFG, RUN, 'tp', llm.make_mesh((8,), ('model',)))
    with self.assertRaises(ValueError):  # The mesh has no 'model' axis.
      llm.state_shardings(CFG, RUN, 'fsdp_tp', _mesh('dp'))

  def test_bytes_per_device_match_the_formula(self):
    state = _state()
    for strategy in llm.STRATEGIES:
      with self.subTest(strategy):
        mesh = _mesh(strategy)
        placed = jax.device_put(
            state, llm.state_shardings(CFG, RUN, strategy, mesh))
        self.assertEqual(
            llm.local_bytes((placed.params, placed.opt_state)),
            llm.state_bytes_per_device(CFG, strategy, dict(mesh.shape)))

  def test_formula_by_hand(self):
    cfg = llm.ModelConfig(vocab_size=10, max_seq_len=3, n_layers=1, d_model=4,
                          n_heads=2, d_ff=8)
    # V = 3 gain and bias pairs of 8 = 24, E = 13 * 4 = 52,
    # A = 4 * 16 + 2 * 32 = 128.
    for strategy, entries in (('dp', 204), ('fsdp', 24 + 90), ('tp', 140),
                              ('fsdp_tp', 24 + 26 + 32)):
      self.assertEqual(
          12 * entries,
          llm.state_bytes_per_device(cfg, strategy, {'data': 2, 'model': 2}))


class ShardedFitTest(unittest.TestCase):

  def _check(self, strategy):
    want, want_history = _single()
    got, history = llm.sharded_fit(
        _corpus(), CFG, RUN, strategy, _mesh(strategy))
    self.assertEqual([10, 20], [row['step'] for row in history])
    for a, b in zip(history, want_history):
      for key in ('train_nats', 'val_bpb'):
        self.assertAlmostEqual(b[key], a[key], delta=1e-5 * b[key])
    _assert_close(self, got.params, want.params)
    # The run really was spread out, as the strategy says.
    axes = got.params['blocks']['w_up'].sharding.spec
    wanted = llm.param_specs(
        got.params, strategy, dict(_mesh(strategy).shape))['blocks']['w_up']
    self.assertEqual(
        llm.local_bytes(got.params['blocks']['w_up']),
        got.params['blocks']['w_up'].nbytes // {
            'dp': 1, 'fsdp': 8, 'tp': 4, 'fsdp_tp': 8}[strategy],
        f'{axes} should be {wanted}')
    self.assertEqual(20, int(got.step))

  def test_dp(self):
    self._check('dp')

  def test_fsdp(self):
    self._check('fsdp')

  def test_tp(self):
    self._check('tp')

  def test_fsdp_tp(self):
    self._check('fsdp_tp')

  def test_batch_must_divide(self):
    with self.assertRaises(ValueError):
      llm.make_sharded_step(CFG, replace(RUN, batch_size=6), 'dp', _mesh('dp'))


class CollectivesTest(unittest.TestCase):

  def _mlp_inputs(self):
    k1, k2, k3, k4 = jax.random.split(jax.random.key(0), 4)
    return (jax.random.normal(k1, (2, 5, 8)), jax.random.normal(k2, (8, 12)),
            jax.random.normal(k3, (8, 12)), jax.random.normal(k4, (12, 8)))

  def test_shard_map_swiglu_has_one_psum(self):
    args = self._mlp_inputs()
    fn = llm.make_shard_map_swiglu(_mesh('tp'))
    np.testing.assert_allclose(fn(*args), llm.swiglu(*args), rtol=1e-5,
                               atol=1e-4)
    counts = llm.count_collectives(fn, *args)
    self.assertEqual({'all-reduce': 1, 'all-gather': 0, 'reduce-scatter': 0,
                      'all-to-all': 0}, counts)

  def test_shard_map_swiglu_gradient(self):
    args = self._mlp_inputs()
    fn = llm.make_shard_map_swiglu(_mesh('tp'))
    loss = lambda f: lambda *a: jnp.sum(f(*a) ** 2)
    got = jax.jit(jax.grad(loss(fn), (0, 1, 2, 3)))
    want = jax.grad(loss(llm.swiglu), (0, 1, 2, 3))(*args)
    _assert_close(self, got(*args), want)
    # Megatron's pair: one psum forward, one for the input's gradient.
    self.assertEqual(2, llm.count_collectives(got, *args)['all-reduce'])

  def test_dp_gradients_are_the_full_batch_gradients(self):
    params = _state().params
    ids = jax.random.randint(jax.random.key(1), (16, 13), 0, CFG.vocab_size)
    x, y = ids[:, :-1], ids[:, 1:]
    fn = llm.make_shard_map_dp_grads(CFG, _mesh('dp'))
    loss, grads = fn(params, x, y)
    want_loss, want = jax.jit(jax.value_and_grad(
        lambda p: jnp.mean(llm.token_losses(p, x, y, CFG))))(params)
    self.assertAlmostEqual(float(want_loss), float(loss), places=5)
    _assert_close(self, grads, want)
    self.assertEqual({'all-reduce': 1, 'all-gather': 0, 'reduce-scatter': 0,
                      'all-to-all': 0}, llm.count_collectives(fn, params, x, y))

  def test_the_compilers_programs(self):
    chunk = np.zeros((RUN.batch_size, RUN.seq_len + 1), np.int32)
    counts = {}
    for strategy in llm.STRATEGIES:
      mesh = _mesh(strategy)
      state = jax.device_put(
          _state(), llm.state_shardings(CFG, RUN, strategy, mesh))
      step = llm.make_sharded_step(CFG, RUN, strategy, mesh)
      counts[strategy] = llm.count_collectives(step, state, chunk)
    # Replicated or column-and-row split weights need only sums.
    for strategy in ('dp', 'tp'):
      self.assertGreater(counts[strategy]['all-reduce'], 0, strategy)
      self.assertEqual(0, counts[strategy]['all-gather'], strategy)
      self.assertEqual(0, counts[strategy]['all-to-all'], strategy)
    # Split weights have to be fetched.
    for strategy in ('fsdp', 'fsdp_tp'):
      self.assertGreater(counts[strategy]['all-gather'], 0, strategy)


class CheckpointTest(unittest.TestCase):

  def test_save_on_fsdp_restore_on_tp(self):
    corpus = _corpus()
    state, _ = llm.sharded_fit(corpus, CFG, RUN, 'fsdp', _mesh('fsdp'),
                               until=10)
    with tempfile.TemporaryDirectory() as tmp:
      llm.save_checkpoint(tmp, state)
      got = llm.restore_checkpoint(tmp, CFG, RUN, 'tp', _mesh('tp'))
    self.assertEqual(10, int(got.step))
    self.assertEqual(P(None, None, 'model'),
                     got.params['blocks']['w_up'].sharding.spec)
    for a, b in zip(jax.tree_util.tree_leaves((state.params, state.opt_state)),
                    jax.tree_util.tree_leaves((got.params, got.opt_state))):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    np.testing.assert_array_equal(jax.random.key_data(state.key),
                                  jax.random.key_data(got.key))
    # Continue on the new mesh: the same end as one uninterrupted device.
    end, _ = llm.sharded_fit(corpus, CFG, RUN, 'tp', _mesh('tp'), state=got)
    _assert_close(self, end.params, _single()[0].params)

  def test_crash_and_resume(self):
    corpus = _corpus()
    with tempfile.TemporaryDirectory() as tmp:
      args = (corpus, CFG, RUN)
      with self.assertRaises(llm.SimulatedCrash):
        llm.train_with_checkpoints(
            *args, 'fsdp', _mesh('fsdp'), tmp, save_every=5, crash_at=13)
      # Steps 11 to 13 are lost; step 10 is the latest that was saved.
      saved = llm.restore_checkpoint(tmp, CFG, RUN, 'fsdp', _mesh('fsdp'))
      self.assertEqual(10, int(saved.step))
      end, history = llm.train_with_checkpoints(
          *args, 'tp', _mesh('tp'), tmp, save_every=5)
    self.assertEqual(20, int(end.step))
    self.assertEqual([15, 20], [row['step'] for row in history])
    _assert_close(self, end.params, _single()[0].params)

  def test_no_checkpoint(self):
    with tempfile.TemporaryDirectory() as tmp:
      with self.assertRaises(FileNotFoundError):
        llm.restore_checkpoint(tmp, CFG, RUN, 'dp', _mesh('dp'))


class CostTest(unittest.TestCase):

  def test_communication_by_hand(self):
    cfg = llm.ModelConfig(vocab_size=10, max_seq_len=3, n_layers=1, d_model=4,
                          n_heads=2, d_ff=8)
    run = llm.RunConfig(batch_size=4, seq_len=3)
    shape = {'data': 2, 'model': 2}
    # V = 24, E = 52, A = 128; half of every payload is sent per ring step.
    got = llm.predicted_comm_bytes(cfg, run, 'dp', shape)
    self.assertEqual(4 * 204, got['total'])
    got = llm.predicted_comm_bytes(cfg, run, 'fsdp', shape)
    self.assertEqual(
        {'all-reduce': 96, 'all-gather': 720, 'reduce-scatter': 360,
         'total': 1176}, got)
    # 4 tensors of 4 * 3 * 4 = 48 entries, in one layer.
    got = llm.predicted_comm_bytes(cfg, run, 'tp', shape)
    self.assertEqual(4 * 4 * 48, got['total'])
    got = llm.predicted_comm_bytes(cfg, run, 'fsdp_tp', shape)
    self.assertEqual(2 * (52 + 64) * 2, got['all-gather'])
    self.assertEqual(4 * 4 * 24 + 96, got['all-reduce'])

  def test_one_device_sends_nothing(self):
    for strategy in llm.STRATEGIES:
      got = llm.predicted_comm_bytes(CFG, RUN, strategy,
                                     {'data': 1, 'model': 1})
      self.assertEqual(0, got['total'], strategy)

  def test_mfu_and_goodput(self):
    flops = llm.predict_cost(CFG, RUN)['step_flops']
    got = llm.mfu_report(CFG, RUN, n_devices=8, peak_flops=flops,
                         step_time_s=0.5, useful_steps=20, wall_s=40.0)
    self.assertEqual(flops, got['step_flops'])
    self.assertAlmostEqual(0.25, got['mfu'])
    self.assertAlmostEqual(0.25, got['goodput'])
    self.assertAlmostEqual(0.0625, got['effective_mfu'])
    with self.assertRaises(ValueError):
      llm.mfu_report(CFG, RUN, 8, 0.0, 0.5, 20, 40.0)


if __name__ == '__main__':
  unittest.main()
