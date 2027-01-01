"""Runs the finished project and writes the numbers your report needs.

  python run.py                          your exercises.py, about 2 minutes
  python run.py --compare                also the three-seed comparison
  python run.py --text book.txt --steps 3000 --d-model 128 --layers 4
  python run.py --module solutions       the reference, to compare against
"""

import argparse
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent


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
  parser.add_argument('--compare', action='store_true')
  parser.add_argument('--out', type=Path, default=Path('out'))
  args = parser.parse_args()
  llm = importlib.import_module(args.module)
  args.out.mkdir(parents=True, exist_ok=True)

  lines = args.text.read_text(encoding='utf-8').splitlines()
  text = '\n'.join(l for l in lines if not l.startswith('#'))
  corpus = llm.prepare_corpus(text, args.vocab)
  cfg = llm.ModelConfig(
      vocab_size=corpus.vocab_size, d_model=args.d_model,
      n_layers=args.layers, d_ff=4 * args.d_model)
  run = llm.RunConfig(steps=args.steps)
  cost = llm.predict_cost(cfg, run)
  baselines = llm.ngram_baselines(corpus)
  print(f'{len(corpus.train_ids)} training tokens, predicted cost {cost}')
  print('baselines (bits per byte):',
        {k: round(v, 3) for k, v in baselines.items()})

  # The first chunk compiles, so time the rest.
  state, history = llm.fit(corpus, cfg, run, until=min(run.eval_every, run.steps))
  first = int(state.step)
  start = time.perf_counter()
  state, rest = llm.fit(corpus, cfg, run, state=state)
  seconds = time.perf_counter() - start
  history += rest
  for row in history:
    print(f"step {row['step']:5d}  train {row['train_nats']:.3f} nats"
          f"  val {row['val_bpb']:.3f} bits/byte")
  rate = (run.steps - first) * cost['step_flops'] / seconds
  print(f'about {rate / 1e9:.1f} GFLOP/s including evaluation')
  llm.save_run(args.out / 'run.npz', state, cfg, run)
  sample = llm.generate(state.params, corpus, cfg, 'The ', 120)
  print('sample:', sample)

  result = {
      'model': asdict(cfg), 'run': asdict(run), 'predicted': cost,
      'flops_per_second': rate, 'baselines_bpb': baselines,
      'history': history, 'sample': sample,
  }
  if args.compare:
    result['comparison'] = llm.compare_variants(
        corpus, cfg, run,
        {'no_positions': {'use_positions': False}, 'one_layer': {'n_layers': 1}})
    for name, row in result['comparison'].items():
      print(f"{name:14s} mean {row['mean']:.3f}  "
            f"diffs {[round(d, 3) for d in row['diffs']]}  {row['verdict']}")
  (args.out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
  print(f'wrote {args.out}/results.json and run.npz')


if __name__ == '__main__':
  main()
