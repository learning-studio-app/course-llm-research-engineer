"""Runs the finished project and writes the numbers your report needs.

  python run.py                  four layer layouts on three seeds, and costs
  python run.py --long           a context of 256 tokens, and a copy task
  python run.py --device gpu     a larger model on a GPU (not tested by us)
  python run.py --text book.txt --steps 2000
  python run.py --module solutions    the reference, to compare against
"""

import argparse
from dataclasses import asdict, replace
import importlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
LONG_CONTEXT = 32768  # For the KV-cache figures.


def verdict(diffs):
  """'better' or 'worse' only if every seed agrees. Lower loss is better."""
  if all(d < 0 for d in diffs):
    return 'better'
  if all(d > 0 for d in diffs):
    return 'worse'
  return 'unclear'


def step_ms(llm, cfg, run, repeats=5):
  """Fastest of a few compiled loss-and-gradient steps, compile excluded."""
  params = llm.init_params(jax.random.key(0), cfg)
  ids = jax.random.randint(jax.random.key(1), (run.batch_size, run.seq_len + 1),
                           0, cfg.vocab_size)
  step = jax.jit(
      lambda p: llm.loss_and_grad(p, ids[:, :-1], ids[:, 1:], cfg, run))
  jax.block_until_ready(step(params))
  times = []
  for _ in range(repeats):
    start = time.perf_counter()
    jax.block_until_ready(step(params))
    times.append(time.perf_counter() - start)
  return 1000 * min(times)


def equal_size(llm, base, variants):
  """Sets d_ff so that every variant has about the baseline's parameters."""
  target = llm.predict_cost(base, llm.RunConfig())['params']
  out = {'baseline': base}
  for name, overrides in variants.items():
    cfg = replace(base, **overrides)
    out[name] = replace(cfg, d_ff=llm.match_d_ff(cfg, target))
  return out


def layouts(llm, corpus, models, run, position_buckets=()):
  """Trains every model on the same seeds and prints one line for each."""
  rows = {}
  for name, cfg in models.items():
    histories, states = [], []
    for seed in SEEDS:
      state, history = llm.fit(corpus, cfg, replace(run, seed=seed))
      histories.append(history)
      states.append(state)
    cost = llm.predict_cost(cfg, run, context=LONG_CONTEXT)
    row = {
        'model': asdict(cfg),
        'params': cost['params'],
        'final_bpb': [h[-1]['val_bpb'] for h in histories],
        'lowest_bpb': [min(r['val_bpb'] for r in h) for h in histories],
        'kv_cache_bytes': cost['kv_cache_bytes'],
        'step_ms': step_ms(llm, cfg, run),
    }
    if position_buckets:
      row['nats_by_position'] = by_position(
          llm, corpus, states, cfg, run.seq_len, position_buckets)
    rows[name] = row
    base = rows['baseline']
    print(f"{name:11s} {row['params']:7d} params  "
          f"final {np.mean(row['final_bpb']):.3f}  "
          f"lowest {np.mean(row['lowest_bpb']):.3f}  "
          f"{row['step_ms']:6.1f} ms/step  "
          f"cache {row['kv_cache_bytes'] / 2**20:7.2f} MiB", flush=True)
    if name != 'baseline':
      for key in ('final_bpb', 'lowest_bpb'):
        diffs = [a - b for a, b in zip(row[key], base[key])]
        row[f'{key}_verdict'] = verdict(diffs)
        print(f'{"":11s} {key} minus baseline, by seed: '
              f'{[round(d, 3) for d in diffs]} {verdict(diffs)}')
    if position_buckets:
      print(f'{"":11s} nats by position: ' + '  '.join(
          f'{k}: {v:.3f}' for k, v in row['nats_by_position'].items()))
  return rows


def by_position(llm, corpus, states, cfg, seq_len, buckets):
  """Mean validation loss by where the token stands in its window."""
  n = (len(corpus.val_ids) - 1) // seq_len
  x = corpus.val_ids[:n * seq_len].reshape(n, seq_len)
  y = corpus.val_ids[1:n * seq_len + 1].reshape(n, seq_len)
  losses = jax.jit(lambda p: llm.token_losses(p, x, y, cfg))
  mean = np.mean([np.asarray(losses(s.params)).mean(0) for s in states], 0)
  return {f'{lo}-{hi - 1}': float(mean[lo:hi].mean()) for lo, hi in buckets}


def costs(llm, cfg, run):
  """Time and temporary memory of the scale switches, on one larger config."""
  print(f'\nsame maths, other costs: {cfg.n_layers} layers, d_model '
        f'{cfg.d_model}, batch {run.batch_size} x {run.seq_len} tokens')
  rows = {}
  for name, model_kw, run_kw in (
      ('dense', {}, {}),
      ('tiled', {'attention': 'tiled'}, {}),
      ('tiled_vjp', {'attention': 'tiled_vjp'}, {}),
      ('remat full', {}, {'remat': 'full'}),
      ('remat dots', {}, {'remat': 'dots'}),
      ('bfloat16', {}, {'compute_dtype': 'bfloat16'}),
  ):
    model, train = replace(cfg, **model_kw), replace(run, **run_kw)
    temp = llm.grad_temp_bytes(model, train)
    rows[name] = {'temp_bytes': temp, 'step_ms': step_ms(llm, model, train)}
    shown = 'n/a' if temp is None else f'{temp / 2**20:7.1f} MiB'
    print(f"{name:11s} temp {shown}  {rows[name]['step_ms']:7.1f} ms/step",
          flush=True)
  return rows


def copy_task(llm, models, run, block=48, vocab=16):
  """Blocks of random tokens, each written twice, to copy from `block` back."""
  def stream(n, seed):
    rng = np.random.default_rng(seed)
    half = rng.integers(vocab, size=(n, block))
    return np.concatenate([half, half], 1).reshape(-1).astype(np.int32)

  corpus = llm.Corpus([], vocab, stream(600, 0), stream(40, 1), 1)
  val = corpus.val_ids[:20 * run.seq_len].reshape(20, run.seq_len)
  # Score the second copies whose first copy is in the same sequence.
  place = np.arange(1, 20 * run.seq_len) % (2 * block)
  place = np.append(place, 0).reshape(20, run.seq_len)
  inside = np.arange(run.seq_len)[None] >= block
  scored = ((place >= block) & inside)[:, :-1]

  print(f'\ncopy task: repeat a block of {block} tokens, {run.steps} steps, '
        f'chance {1 / vocab:.3f}')
  rows = {}
  for name, cfg in models.items():
    cfg = replace(cfg, vocab_size=vocab)
    predict = jax.jit(
        lambda p, x, c=cfg: jnp.argmax(llm.forward(p, x, c), -1))
    accuracy = []
    for seed in SEEDS:
      # val_bpb of this corpus means nothing, so only the end is evaluated.
      state, _ = llm.fit(corpus, cfg, replace(run, seed=seed))
      guess = np.asarray(predict(state.params, val[:, :-1]))
      accuracy.append(float((guess == val[:, 1:])[scored].mean()))
    rows[name] = {'copy_accuracy': accuracy}
    print(f'{name:11s} accuracy by seed {[round(a, 3) for a in accuracy]}',
          flush=True)
  return rows


def main():
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--module', default='exercises',
                      choices=('exercises', 'solutions'))
  parser.add_argument('--text', type=Path,
                      default=HERE.parents[1] / 'nanolm' / 'corpus.txt')
  parser.add_argument('--vocab', type=int, default=300)
  parser.add_argument('--steps', type=int)
  parser.add_argument('--d-model', type=int)
  parser.add_argument('--layers', type=int, default=4)
  parser.add_argument('--context', type=int, help='training context in tokens')
  parser.add_argument('--window', type=int)
  parser.add_argument('--long', action='store_true')
  parser.add_argument('--device', default='cpu', choices=('cpu', 'gpu'))
  parser.add_argument('--out', type=Path, default=Path('out'))
  args = parser.parse_args()
  llm = importlib.import_module(args.module)
  args.out.mkdir(parents=True, exist_ok=True)
  gpu = args.device == 'gpu'
  try:
    jax.config.update('jax_default_device', jax.devices(args.device)[0])
  except RuntimeError as error:
    parser.error(f'no {args.device} device: {error}')

  d_model = args.d_model or (256 if gpu else 64)
  context = args.context or (1024 if gpu else 256 if args.long else 64)
  window = args.window or (128 if gpu else 32 if args.long else 8)
  steps = args.steps or (3000 if gpu else 300)
  # Long context on CPU: fewer rows, so a step reads as many tokens as before.
  batch = 16 if gpu or not args.long else 4

  start = time.perf_counter()
  lines = args.text.read_text(encoding='utf-8').splitlines()
  text = '\n'.join(l for l in lines if not l.startswith('#'))
  corpus = llm.prepare_corpus(text, args.vocab)
  base = llm.modern_config(
      corpus.vocab_size, d_model=d_model, n_heads=max(4, d_model // 32),
      n_layers=args.layers, d_ff=round(8 * d_model / 3), max_seq_len=context,
      window=window)
  run = llm.RunConfig(steps=steps, seq_len=context, batch_size=batch)
  baselines = llm.ngram_baselines(corpus)
  print(f'{len(corpus.train_ids)} training tokens, context {context}, '
        f'window {window}, {steps} steps, device {args.device}')
  print('baselines (bits per byte):',
        {k: round(v, 3) for k, v in baselines.items()})
  print(f'KV-cache bytes are for {LONG_CONTEXT} tokens\n', flush=True)
  result = {'run': asdict(run), 'baselines_bpb': baselines,
            'device': str(jax.devices(args.device)[0])}

  mix = {'layer_pattern': ('local', 'local', 'local', 'global')}
  if not args.long:
    models = equal_size(llm, base, {
        'window mix': mix,
        'gated': {'gated': True},
        'hybrid': {'layer_pattern': ('linear', 'linear', 'linear', 'global')},
    })
    result['layouts'] = layouts(llm, corpus, models, run)
    result['costs'] = costs(
        llm, replace(base, d_model=128, n_heads=4, d_ff=341, max_seq_len=256,
                     n_layers=4),
        llm.RunConfig(batch_size=4, seq_len=256))
  else:
    models = equal_size(llm, base, {
        'window mix': mix,
        'local only': {'layer_pattern': ('local',)},
        'hybrid': {'layer_pattern': ('linear', 'linear', 'linear', 'global')},
    })
    buckets = [(0, window), (window, context // 2), (context // 2, context)]
    result['layouts'] = layouts(llm, corpus, models, run, buckets)
    short = replace(base, max_seq_len=128, window=8)
    task = equal_size(llm, short, {
        'window mix': mix,
        'local only': {'layer_pattern': ('local',)},
        'hybrid': {'layer_pattern': ('linear', 'linear', 'linear', 'global')},
    })
    result['copy_task'] = copy_task(
        llm, task, llm.RunConfig(steps=600, seq_len=128, batch_size=8,
                                 learning_rate=3e-3, eval_every=600))

  result['seconds'] = time.perf_counter() - start
  name = 'results_long.json' if args.long else 'results.json'
  (args.out / name).write_text(json.dumps(result, indent=2) + '\n')
  print(f"\nwrote {args.out / name} after {result['seconds']:.0f} s")


if __name__ == '__main__':
  main()
