"""Runs the finished project and writes the numbers your report needs.

  python run.py                          smoke run on a tiny model, no download
  python run.py --model smollm2          the real experiment
  python run.py --module solutions       the reference, to compare against

Download the real model (about 270 MB) once:

  hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir smollm2

(Older versions of huggingface_hub call the command huggingface-cli.)
"""

import argparse
from dataclasses import asdict, replace
import importlib
import json
from pathlib import Path
import time

import numpy as np


def main():
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--module', default='exercises',
                      choices=('exercises', 'solutions'))
  parser.add_argument('--model', type=Path,
                      help='folder of a downloaded Llama-style model')
  parser.add_argument('--sft-steps', type=int)
  parser.add_argument('--dpo-steps', type=int)
  parser.add_argument('--rank', type=int)
  parser.add_argument('--train', type=int, default=1000)
  parser.add_argument('--eval', type=int, default=200)
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--out', type=Path, default=Path('out'))
  args = parser.parse_args()
  llm = importlib.import_module(args.module)
  args.out.mkdir(parents=True, exist_ok=True)
  start = time.perf_counter()

  def log(message):
    print(f'[{time.perf_counter() - start:7.1f}s] {message}', flush=True)

  if args.model:
    params, cfg, tokenizer = llm.load_pretrained(args.model)
    run, n_facts = llm.TuneRun(), 3
    log(f'loaded {args.model}')
  else:
    tokenizer, cfg = llm.toy_tokenizer(), llm.TOY_CONFIG
    run, n_facts = llm.TOY_RUN, 1
    log('smoke run: pretraining a tiny model to answer (never to refuse)')
    params = llm.pretrain_toy(tokenizer, cfg, seed=args.seed)
  changes = {'seed': args.seed}
  for name in ('sft_steps', 'dpo_steps', 'rank'):
    if getattr(args, name) is not None:
      changes[name] = getattr(args, name)
  run = replace(run, **changes)

  result = llm.run_experiment(
      params, cfg, tokenizer, run, args.train, args.eval, log=log,
      n_facts=n_facts)
  log('always abstaining would score: ' + '  '.join(
      f'{k} {v:.2f}' for k, v in result['always_abstain'].items()))
  for stage in ('before', 'after_sft', 'after_dpo'):
    rates = result[stage + '_by_kind']
    log(f'{stage:10s} said IDK on: ' + '  '.join(
        f'{k} {v:.2f}' for k, v in rates.items()))
  for name in ('sft_losses', 'dpo_losses'):
    losses = result[name]
    log(f'{name}: first 10 mean {np.mean(losses[:10]):.3f}, '
        f'last 10 mean {np.mean(losses[-10:]):.3f}')
  for sample in result['after_dpo_samples']:
    log(f'{sample}')
  result.update({
      'model': str(args.model or 'toy'), 'config': asdict(cfg),
      'run': asdict(run), 'seconds': time.perf_counter() - start})
  (args.out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
  log(f'wrote {args.out}/results.json')


if __name__ == '__main__':
  main()
