"""Runs the finished project and writes the numbers your report needs.

  python run.py                  Project 1 model and modern model, one seed
  python run.py --compare        the ablation ladder and AdamW against Muon
  python run.py --scaling        a scaling law, and one size it must predict
  python run.py --text book.txt --steps 2000 --compare
  python run.py --p1-run ../p1_simple_llm/out/run.npz
  python run.py --module solutions    the reference, to compare against
"""

import argparse
from dataclasses import asdict, replace
import importlib
import json
from pathlib import Path
import time

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)


def verdict(diffs):
  """'better' or 'worse' only if every seed agrees. Lower loss is better."""
  if all(d < 0 for d in diffs):
    return 'better'
  if all(d > 0 for d in diffs):
    return 'worse'
  return 'unclear'


def print_history(name, history):
  print(f'{name}:')
  for row in history:
    print(f"  step {row['step']:5d}  train {row['train_nats']:.3f} nats"
          f"  val {row['val_bpb']:.3f} bits/byte")


def compare(llm, corpus, base, run):
  """The ablation ladder at equal size, then the two optimizers."""
  rungs = llm.ablation_ladder(base)
  rows = llm.compare_variants(corpus, base, run, rungs, seeds=SEEDS)
  print('\nablation, final bits per byte on seeds', SEEDS)
  previous = rows['baseline']['val_bpb']
  for name, row in rows.items():
    cfg = replace(base, **rungs.get(name, {}))
    row['params'] = llm.predict_cost(cfg, run)['params']
    row['step_vs_previous'] = [a - b for a, b in zip(row['val_bpb'], previous)]
    previous = row['val_bpb']
    print(f"{name:9s} {row['params']:7d} params  mean {row['mean']:.3f}"
          f"  vs baseline {[round(d, 3) for d in row['diffs']]}"
          f" {row['verdict']}", end='')
    if name != 'baseline':
      print(f"  | vs rung above: {verdict(row['step_vs_previous'])}", end='')
    print()

  modern = replace(base, **rungs['qk_norm'])
  optimizers = {}
  print('\noptimizers on the modern model, bits per byte on seeds', SEEDS)
  for name, overrides in {
      'adamw 1e-3': {'optimizer': 'adamw', 'learning_rate': 1e-3},
      'adamw 3e-3': {'optimizer': 'adamw', 'learning_rate': 3e-3},
      'muon 1e-3': {'optimizer': 'muon', 'muon_lr': 1e-3},
      'muon 1e-2': {'optimizer': 'muon', 'muon_lr': 1e-2},
  }.items():
    histories = [llm.fit(corpus, modern, replace(run, seed=s, **overrides))[1]
                 for s in SEEDS]
    final = [h[-1]['val_bpb'] for h in histories]
    lowest = [min(r['val_bpb'] for r in h) for h in histories]
    optimizers[name] = {'final_bpb': final, 'lowest_bpb': lowest}
    print(f'{name:11s} final {np.mean(final):.3f}  '
          f'lowest on the way {np.mean(lowest):.3f}')
  return {'ablation': rows, 'optimizers': optimizers}


def scaling(llm, corpus, run, widths=(32, 48, 64), next_width=96):
  """Fits a power law to three sizes and then tests it on a fourth."""
  def measure(d_model):
    cfg = llm.modern_config(
        corpus.vocab_size, d_model=d_model, d_ff=round(8 * d_model / 3))
    # The lowest loss of each run: a small text is overfitted long before the
    # last step, and that would hide what the larger model can do.
    lowest = [
        min(r['val_bpb']
            for r in llm.fit(corpus, cfg, replace(run, seed=s))[1])
        for s in SEEDS]
    size = llm.predict_cost(cfg, run)['params']
    mean = float(np.mean(lowest))
    print(f'd_model {d_model:4d}  {size:7d} params  '
          f'lowest bits/byte {[round(x, 3) for x in lowest]}  mean {mean:.3f}')
    return {'d_model': d_model, 'params': size, 'bpb': lowest, 'mean': mean}

  print('\nscaling law')
  points = [measure(d) for d in widths]
  result = {'points': points}
  next_cfg = llm.modern_config(
      corpus.vocab_size, d_model=next_width, d_ff=round(8 * next_width / 3))
  next_size = llm.predict_cost(next_cfg, run)['params']
  try:
    floor, a, alpha = llm.fit_power_law(
        [p['params'] for p in points], [p['mean'] for p in points])
  except ValueError as error:
    print(f'no fit: {error}. The result is unclear; use a larger text.')
  else:
    predicted = floor + a * next_size ** -alpha
    result.update(E=floor, A=a, alpha=alpha, predicted=predicted)
    print(f'fit: L(N) = {floor:.3f} + {a:.4g} * N^(-{alpha:.3f})')
    if alpha < 0.011 or alpha > 2.99:
      print('alpha is at the edge of the search: do not trust this fit')
    print(f'prediction for {next_size} params: {predicted:.3f}')
  result['next'] = measure(next_width)
  if 'predicted' in result:
    result['error'] = result['next']['mean'] - result['predicted']
    print(f"measured minus predicted: {result['error']:+.3f}")
  return result


def main():
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--module', default='exercises',
                      choices=('exercises', 'solutions'))
  parser.add_argument('--text', type=Path,
                      default=HERE.parents[1] / 'nanolm' / 'corpus.txt')
  parser.add_argument('--vocab', type=int, default=300)
  parser.add_argument('--steps', type=int, default=600)
  parser.add_argument('--d-model', type=int, default=64)
  parser.add_argument('--layers', type=int, default=2)
  parser.add_argument('--optimizer', default='adamw', choices=('adamw', 'muon'))
  parser.add_argument('--compare', action='store_true')
  parser.add_argument('--scaling', action='store_true')
  parser.add_argument('--p1-run', type=Path,
                      help='run.npz of Project 1, trained on the same text')
  parser.add_argument('--out', type=Path, default=Path('out'))
  args = parser.parse_args()
  llm = importlib.import_module(args.module)
  args.out.mkdir(parents=True, exist_ok=True)

  start = time.perf_counter()
  lines = args.text.read_text(encoding='utf-8').splitlines()
  text = '\n'.join(l for l in lines if not l.startswith('#'))
  corpus = llm.prepare_corpus(text, args.vocab)
  base = llm.ModelConfig(
      vocab_size=corpus.vocab_size, d_model=args.d_model,
      n_layers=args.layers, d_ff=4 * args.d_model)
  run = llm.RunConfig(steps=args.steps, optimizer=args.optimizer)
  modern = replace(base, **llm.ablation_ladder(base)['qk_norm'])
  baselines = llm.ngram_baselines(corpus)
  print(f'{len(corpus.train_ids)} training tokens')
  print('baselines (bits per byte):',
        {k: round(v, 3) for k, v in baselines.items()})
  result = {'run': asdict(run), 'baselines_bpb': baselines, 'models': {}}

  if args.p1_run:
    state, cfg, _ = llm.load_run(args.p1_run)
    if cfg.vocab_size != corpus.vocab_size:
      parser.error('--p1-run was trained with another vocabulary')
    result['p1_run_bpb'] = llm.evaluate(state.params, corpus, cfg, run.seq_len)
    print(f"your Project 1 model: {result['p1_run_bpb']:.3f} bits/byte")

  for name, cfg in (('project1', base), ('modern', modern)):
    cost = llm.predict_cost(cfg, run)
    state, history = llm.fit(corpus, cfg, run)
    print(f'\npredicted cost {cost}')
    print_history(name, history)
    result['models'][name] = {
        'model': asdict(cfg), 'predicted': cost, 'history': history}
  llm.save_run(args.out / 'run.npz', state, modern, run)
  result['sample'] = llm.generate(state.params, corpus, modern, 'The ', 120)
  print('sample:', result['sample'])

  if args.compare:
    result['comparison'] = compare(llm, corpus, base, run)
  if args.scaling:
    result['scaling'] = scaling(llm, corpus, run)
  result['seconds'] = time.perf_counter() - start
  (args.out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
  print(f"wrote {args.out}/results.json and run.npz after "
        f"{result['seconds']:.0f} s")


if __name__ == '__main__':
  main()
