"""Compares fixed residuals, AttnRes and Block AttnRes, and writes the numbers.

  python run.py                  three models, 8 sublayers, 300 steps, 3 seeds
  python run.py --full           12 sublayers, 5 seeds (about 5 times slower)
  python run.py --full --first-seed 5    a replication on seeds not seen before
  python run.py --text book.txt --steps 2000
  python run.py --module solutions    the reference, to compare against

Every difference is variant minus 'add' on the same seed and the same batches.
Negative means the variant has the lower loss.
"""

import argparse
from dataclasses import asdict, replace
import importlib
import json
from pathlib import Path
import time

import jax
import numpy as np

HERE = Path(__file__).resolve().parent
VARIANTS = ('add', 'attnres', 'block_attnres')


def configs(llm, vocab_size, layers, d_model, blocks):
  """The modern block three times, with d_ff chosen for equal parameters."""
  base = llm.modern_config(
      vocab_size, n_layers=layers, d_model=d_model,
      d_ff=round(8 * d_model / 3))
  target = llm.predict_cost(base, llm.RunConfig())['params']
  out = {'add': base}
  for name in VARIANTS[1:]:
    cfg = replace(base, residual=name, attnres_blocks=blocks)
    out[name] = replace(cfg, d_ff=llm.match_d_ff(cfg, target))
  return out


def train(llm, corpus, cfgs, run, seeds):
  """Trains every variant on every seed and keeps what the report needs."""
  probe = corpus.val_ids[:8 * run.seq_len].reshape(-1, run.seq_len)
  rows = {}
  for name, cfg in cfgs.items():
    row = rows[name] = {
        'model': asdict(cfg),
        'params': llm.predict_cost(cfg, run)['params'],
        'final_bpb': [], 'lowest_bpb': [], 'windows': [],
        'state_rms': [], 'output_rms': []}
    for seed in seeds:
      start = time.perf_counter()
      state, history = llm.fit(corpus, cfg, replace(run, seed=seed))
      row['final_bpb'].append(history[-1]['val_bpb'])
      row['lowest_bpb'].append(min(h['val_bpb'] for h in history))
      row['windows'].append(llm.window_losses(
          state.params, corpus, cfg, run.seq_len).tolist())
      rms = llm.layer_output_rms(state.params, probe, cfg)
      row['state_rms'].append(rms['states'].tolist())
      row['output_rms'].append(rms['outputs'].tolist())
      print(f"{name:13s} seed {seed}  final {history[-1]['val_bpb']:.3f}"
            f"  lowest {row['lowest_bpb'][-1]:.3f} bits/byte"
            f"  ({time.perf_counter() - start:.0f} s)")
  return rows


def analyse(llm, rows):
  """Paired differences, bootstrap intervals, verdicts and depth profiles."""
  out = {}
  base = rows['add']
  for name in VARIANTS[1:]:
    row = rows[name]
    entry = out[name] = {}
    # Two units to resample. Seeds: does another initialization and batch
    # order give the same sign? Windows: does another piece of validation text,
    # with the seeds averaged and held fixed?
    for unit, a, b in (
        ('seeds', base['final_bpb'], row['final_bpb']),
        ('windows', np.mean(base['windows'], 0), np.mean(row['windows'], 0)),
    ):
      mean, low, high = llm.paired_bootstrap_ci(a, b, jax.random.key(0))
      entry[unit] = {'n': len(a), 'diff': mean, 'ci': [low, high],
                     'verdict': llm.claim_verdict(low, high)}
    entry['seed_diffs'] = [
        b - a for a, b in zip(base['final_bpb'], row['final_bpb'])]
    entry['lowest_diffs'] = [
        b - a for a, b in zip(base['lowest_bpb'], row['lowest_bpb'])]
    # The rule of the README: both intervals must agree.
    verdicts = {entry['seeds']['verdict'], entry['windows']['verdict']}
    entry['verdict'] = verdicts.pop() if len(verdicts) == 1 else 'inconclusive'
  return out


def spread(state_rms):
  """Largest over smallest RMS after the embedding, one value per seed."""
  return [float(max(s[1:]) / min(s[1:])) for s in state_rms]


def main():
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--module', default='exercises',
                      choices=('exercises', 'solutions'))
  parser.add_argument('--text', type=Path,
                      default=HERE.parents[1] / 'nanolm' / 'corpus.txt')
  parser.add_argument('--vocab', type=int, default=300)
  parser.add_argument('--steps', type=int)
  parser.add_argument('--layers', type=int)
  parser.add_argument('--blocks', type=int)
  parser.add_argument('--seeds', type=int)
  parser.add_argument('--d-model', type=int, default=64)
  parser.add_argument('--full', action='store_true',
                      help='6 layers, 3 blocks, 300 steps, 5 seeds')
  parser.add_argument('--first-seed', type=int, default=0)
  parser.add_argument('--out', type=Path, default=Path('out'))
  args = parser.parse_args()
  defaults = (6, 3, 300, 5) if args.full else (4, 2, 300, 3)
  layers, blocks, steps, n_seeds = (
      value if value is not None else default for value, default in zip(
          (args.layers, args.blocks, args.steps, args.seeds), defaults))
  if n_seeds < 3:
    parser.error('use at least 3 seeds')
  llm = importlib.import_module(args.module)
  args.out.mkdir(parents=True, exist_ok=True)

  start = time.perf_counter()
  lines = args.text.read_text(encoding='utf-8').splitlines()
  text = '\n'.join(l for l in lines if not l.startswith('#'))
  corpus = llm.prepare_corpus(text, args.vocab)
  run = llm.RunConfig(steps=steps)
  cfgs = configs(llm, corpus.vocab_size, layers, args.d_model, blocks)
  baselines = llm.ngram_baselines(corpus)
  print(f'{len(corpus.train_ids)} training tokens, {2 * layers} sublayers, '
        f'{steps} steps, {n_seeds} seeds')
  print('baselines (bits per byte):',
        {k: round(v, 3) for k, v in baselines.items()})
  for name, cfg in cfgs.items():
    print(f"{name:13s} {llm.predict_cost(cfg, run)['params']} parameters, "
          f'd_ff {cfg.d_ff}')

  seeds = range(args.first_seed, args.first_seed + n_seeds)
  rows = train(llm, corpus, cfgs, run, seeds)
  comparison = analyse(llm, rows)
  print('\nvariant minus add, bits per byte (95% paired bootstrap CI)')
  for name, entry in comparison.items():
    print(f"{name}: seed by seed {[round(d, 3) for d in entry['seed_diffs']]}")
    for unit in ('seeds', 'windows'):
      e = entry[unit]
      print(f"  over {e['n']:3d} {unit:7s} {e['diff']:+.3f}  "
            f"[{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}]  {e['verdict']}")
    print(f"  claim: {entry['verdict']}")

  print('\nRMS of what each depth reads, mean over seeds (embedding first)')
  magnitude = {}
  for name, row in rows.items():
    magnitude[name] = {
        'state_rms': np.mean(row['state_rms'], 0).tolist(),
        'output_rms': np.mean(row['output_rms'], 0).tolist(),
        'spread': spread(row['state_rms'])}
    print(f"{name:13s} {[round(x, 2) for x in magnitude[name]['state_rms']]}")
  print('RMS of each sublayer output, mean over seeds')
  for name, m in magnitude.items():
    print(f"{name:13s} {[round(x, 2) for x in m['output_rms']]}")
  print('max / min of the states after the embedding, one value per seed')
  for name, m in magnitude.items():
    print(f"{name:13s} {[round(x, 2) for x in m['spread']]}")
  uniform = all(
      b < a for a, b in zip(magnitude['add']['spread'],
                            magnitude['block_attnres']['spread']))
  print('Block AttnRes more uniform than add on every seed:', uniform)

  result = {
      'run': asdict(run), 'seeds': list(seeds), 'baselines_bpb': baselines,
      'variants': rows, 'comparison': comparison, 'magnitude': magnitude,
      'block_attnres_more_uniform': uniform,
      'seconds': time.perf_counter() - start}
  (args.out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
  print(f"wrote {args.out}/results.json after {result['seconds']:.0f} s")


if __name__ == '__main__':
  main()
