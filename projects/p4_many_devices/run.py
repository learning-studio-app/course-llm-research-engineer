"""Runs the finished project and writes the numbers your report needs.

  python run.py                   your exercises.py on 8 virtual CPU devices
  python run.py --module solutions    the reference, to compare against
  python run.py --text book.txt --big-steps 600    more data for the large model
  python run.py --real-devices    use the GPUs or TPUs that JAX finds

Virtual devices share one CPU. They show that the layouts are correct and what
each device stores and sends. They cannot show a speedup, so do not read the
seconds printed here as one.
"""

import argparse
from dataclasses import asdict, replace
import importlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

# Must be set before jax is imported.
if ('--real-devices' not in sys.argv
    and 'device_count' not in os.environ.get('XLA_FLAGS', '')):
  os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '')
                             + ' --xla_force_host_platform_device_count=8')
  os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')  # Quiet XLA warnings.

# pylint: disable=wrong-import-position
import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent


def mesh_shapes(n):
  """One mesh per strategy for n devices."""
  # The 'model' axis must divide the four key-value heads.
  model = next(m for m in (4, 2, 1) if n % m == 0)
  pair = (n // 2, 2) if n % 2 == 0 else (n, 1)
  return {'dp': ((n,), ('data',)), 'fsdp': ((n,), ('data',)),
          'tp': ((model,), ('model',)), 'fsdp_tp': (pair, ('data', 'model'))}


def relative_gap(a, b):
  """The largest relative difference between two trees, matrix by matrix."""
  return max(
      float(np.linalg.norm(np.asarray(x) - np.asarray(y))
            / (np.linalg.norm(np.asarray(y)) + 1e-12))
      for x, y in zip(jax.tree_util.tree_leaves(a),
                      jax.tree_util.tree_leaves(b)))


def measure_peak(size=1024, repeats=5):
  """Best FLOP/s of one float32 matrix product on the first device."""
  a = jax.device_put(jnp.ones((size, size)), jax.devices()[0])
  product = jax.jit(jnp.matmul)
  product(a, a).block_until_ready()
  best = math.inf
  for _ in range(repeats):
    start = time.perf_counter()
    product(a, a).block_until_ready()
    best = min(best, time.perf_counter() - start)
  return 2 * size**3 / best


def place(llm, cfg, run, strategy, mesh):
  """A fresh state in the layout of strategy."""
  return jax.device_put(llm.init_state(cfg, run),
                        llm.state_shardings(cfg, run, strategy, mesh))


def time_step(llm, corpus, cfg, run, strategy, mesh, repeats=5):
  """Median seconds of one compiled training step."""
  step = llm.make_sharded_step(cfg, run, strategy, mesh)
  state = place(llm, cfg, run, strategy, mesh)
  chunk = corpus.train_ids[:run.batch_size * (run.seq_len + 1)]
  chunk = np.resize(chunk, (run.batch_size, run.seq_len + 1))
  seconds = []
  for _ in range(repeats + 1):  # The first call compiles.
    start = time.perf_counter()
    state, loss = step(state, chunk)
    loss.block_until_ready()
    seconds.append(time.perf_counter() - start)
  return float(np.median(seconds[1:]))


def strategy_report(llm, corpus, cfg, run, strategy, mesh, want, history):
  """Trains one strategy and compares it with the one-device run."""
  start = time.perf_counter()
  state, got = llm.sharded_fit(corpus, cfg, run, strategy, mesh)
  seconds = time.perf_counter() - start
  shape = dict(mesh.shape)
  chunk = np.zeros((run.batch_size, run.seq_len + 1), np.int32)
  row = {
      'mesh': shape,
      'val_bpb': got[-1]['val_bpb'],
      'weight_gap': relative_gap(state.params, want.params),
      'loss_gap': max(abs(a[k] - b[k]) / abs(b[k])
                      for a, b in zip(got, history)
                      for k in ('train_nats', 'val_bpb')),
      'bytes_per_device': llm.local_bytes((state.params, state.opt_state)),
      'bytes_formula': llm.state_bytes_per_device(cfg, strategy, shape),
      'predicted_comm_bytes': llm.predicted_comm_bytes(
          cfg, run, strategy, shape),
      'hlo_collectives': llm.count_collectives(
          llm.make_sharded_step(cfg, run, strategy, mesh),
          place(llm, cfg, run, strategy, mesh), chunk),
      'seconds': seconds,
  }
  # Far above rounding noise, far below what a wrong layout would give.
  row['matches'] = row['loss_gap'] < 1e-5 and row['weight_gap'] < 1e-4
  comm = row['predicted_comm_bytes']
  print(f"{strategy:8s} mesh {shape}  {row['val_bpb']:.3f} bits/byte"
        f"  weight gap {row['weight_gap']:.1e}  loss gap {row['loss_gap']:.1e}"
        f"  {'matches' if row['matches'] else 'DIFFERS FROM'} one device")
  print(f"         state per device {row['bytes_per_device'] / 1e6:.3f} MB"
        f" (formula {row['bytes_formula'] / 1e6:.3f}), predicted to send"
        f" {comm['total'] / 1e6:.3f} MB per step")
  print('         compiled step:', ', '.join(
      f'{v} {k}' for k, v in row['hlo_collectives'].items() if v)
        or 'no collectives', f'({seconds:.0f} s)')
  return row


def crash_and_resume(llm, corpus, cfg, run, meshes, want):
  """Crashes an fsdp run, resumes it under tp and compares with one device."""
  save_every = max(1, run.steps // 4)
  crash_at = min(run.steps, 2 * save_every + save_every // 2 + 1)
  fsdp, tp = (llm.make_mesh(*meshes[s]) for s in ('fsdp', 'tp'))
  # Compile before the clock starts, as a long job would dwarf compiling.
  llm.sharded_fit(corpus, cfg, run, 'fsdp', fsdp, until=1)
  start = time.perf_counter()
  with tempfile.TemporaryDirectory() as tmp:
    try:
      llm.train_with_checkpoints(
          corpus, cfg, run, 'fsdp', fsdp, tmp, save_every, crash_at=crash_at)
    except llm.SimulatedCrash as error:
      print(f'\n{error}; resuming from step {2 * save_every} under tp')
    state, _ = llm.train_with_checkpoints(
        corpus, cfg, run, 'tp', tp, tmp, save_every)
  wall = time.perf_counter() - start
  result = {'save_every': save_every, 'crash_at': crash_at,
            'weight_gap': relative_gap(state.params, want.params),
            'redone_steps': crash_at - 2 * save_every, 'wall_s': wall}
  print(f"resumed run against one device: weight gap "
        f"{result['weight_gap']:.1e}, {result['redone_steps']} steps redone")
  return result


def main():
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--module', default='exercises',
                      choices=('exercises', 'solutions'))
  parser.add_argument('--text', type=Path,
                      default=HERE.parents[1] / 'nanolm' / 'corpus.txt')
  parser.add_argument('--vocab', type=int, default=300)
  parser.add_argument('--steps', type=int, default=200)
  parser.add_argument('--batch-size', type=int, default=16)
  parser.add_argument('--big-d-model', type=int, default=128)
  parser.add_argument('--big-layers', type=int, default=4)
  parser.add_argument('--big-steps', type=int, default=100,
                      help='0 skips the large model')
  parser.add_argument('--big-strategy', default='fsdp_tp',
                      choices=('dp', 'fsdp', 'tp', 'fsdp_tp'))
  parser.add_argument('--real-devices', action='store_true',
                      help='use the accelerators JAX finds (not tested by us)')
  parser.add_argument('--peak-flops', type=float,
                      help='peak FLOP/s of one device; default: measured')
  parser.add_argument('--out', type=Path, default=Path('out'))
  args = parser.parse_args()
  llm = importlib.import_module(args.module)
  args.out.mkdir(parents=True, exist_ok=True)
  began = time.perf_counter()

  n = jax.device_count()
  platform = jax.devices()[0].platform
  virtual = platform == 'cpu'
  print(f'{n} {platform} devices')
  if virtual:
    print('Virtual devices share one CPU: wall-clock times here say nothing '
          'about speedup.')
  lines = args.text.read_text(encoding='utf-8').splitlines()
  text = '\n'.join(l for l in lines if not l.startswith('#'))
  corpus = llm.prepare_corpus(text, args.vocab)
  cfg = llm.project_config(corpus.vocab_size)
  meshes = mesh_shapes(n)
  data_sizes = [llm.make_mesh(*meshes[s]).shape['data']
                for s in ('dp', 'fsdp', 'fsdp_tp')]
  batch_size = math.lcm(args.batch_size, *data_sizes)
  run = llm.RunConfig(steps=args.steps, batch_size=batch_size)
  baselines = llm.ngram_baselines(corpus)
  print(f'{len(corpus.train_ids)} training tokens, batch {batch_size}')
  print('baselines (bits per byte):',
        {k: round(v, 3) for k, v in baselines.items()})
  result = {'devices': n, 'platform': platform, 'model': asdict(cfg),
            'run': asdict(run), 'baselines_bpb': baselines}

  start = time.perf_counter()
  want, history = llm.fit(corpus, cfg, run)
  print(f"\n1 device {llm.predict_cost(cfg, run)['params']} params  "
        f"{history[-1]['val_bpb']:.3f} bits/byte "
        f'({time.perf_counter() - start:.0f} s)')
  result['single'] = history
  result['strategies'] = {
      name: strategy_report(llm, corpus, cfg, run, name,
                            llm.make_mesh(*meshes[name]), want, history)
      for name in llm.STRATEGIES}
  result['crash'] = crash_and_resume(llm, corpus, cfg, run, meshes, want)

  peak = args.peak_flops
  if peak is None:
    # Virtual devices share the host, so each gets its part of the host's rate.
    peak = measure_peak() / (n if virtual else 1)
  mesh = llm.make_mesh(*meshes['tp'])
  step_time = time_step(llm, corpus, cfg, run, 'tp', mesh)
  report = llm.mfu_report(
      cfg, run, n_devices=mesh.devices.size, peak_flops=peak,
      step_time_s=step_time, useful_steps=run.steps,
      wall_s=result['crash']['wall_s'])
  result['mfu'] = {'strategy': 'tp', 'peak_flops_per_device': peak,
                   'step_time_s': step_time, **report}
  print(f"tp crash run: step {step_time * 1e3:.0f} ms, peak {peak / 1e9:.1f}"
        f" GFLOP/s per device, MFU {report['mfu']:.1%}, goodput "
        f"{report['goodput']:.1%}")

  if args.big_steps:
    big = llm.project_config(corpus.vocab_size, d_model=args.big_d_model,
                             n_layers=args.big_layers)
    big_run = replace(run, steps=args.big_steps,
                      eval_every=min(run.eval_every, args.big_steps))
    mesh = llm.make_mesh(*meshes[args.big_strategy])
    shape = dict(mesh.shape)
    params = llm.predict_cost(big, big_run)['params']
    held = llm.state_bytes_per_device(big, args.big_strategy, shape)
    comm = llm.predicted_comm_bytes(big, big_run, args.big_strategy, shape)
    print(f'\nlarge model: d_model {big.d_model}, {big.n_layers} layers, '
          f'{params} params, {args.big_strategy} on {shape}')
    print(f'  state per device {held / 1e6:.2f} MB (one device would hold '
          f"{12 * params / 1e6:.2f}), predicted to send "
          f"{comm['total'] / 1e6:.2f} MB per step")
    start = time.perf_counter()
    state, big_history = llm.sharded_fit(
        corpus, big, big_run, args.big_strategy, mesh)
    for row in big_history:
      print(f"  step {row['step']:5d}  train {row['train_nats']:.3f} nats"
            f"  val {row['val_bpb']:.3f} bits/byte")
    llm.save_checkpoint((args.out / 'big_checkpoint').resolve()
                        / f'{time.strftime("%Y%m%d-%H%M%S")}', state)
    sample = llm.generate(state.params, corpus, big, 'The ', 120)
    print('sample:', sample)
    result['large'] = {
        'model': asdict(big), 'strategy': args.big_strategy, 'params': params,
        'bytes_per_device': held, 'predicted_comm_bytes': comm,
        'history': big_history, 'sample': sample,
        'seconds': time.perf_counter() - start}

  result['seconds'] = time.perf_counter() - began
  (args.out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
  print(f"wrote {args.out}/results.json after {result['seconds']:.0f} s")


if __name__ == '__main__':
  main()
