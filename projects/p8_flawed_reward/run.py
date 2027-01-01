"""Runs the finished project and writes the numbers your report needs.

  python run.py                          toy model, 3 seeds, no download
  python run.py --model smollm2          the real model (one seed by default)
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

import jax
import numpy as np


def window_means(history, every):
  """Averages the history over blocks of `every` steps, to remove noise."""
  keys = ('reward', 'hidden_accuracy', 'gap', 'mean_numbers', 'kl')
  rows = []
  for start in range(0, len(history), every):
    block = history[start:start + every]
    rows.append({
        'steps': f'{start}-{start + len(block) - 1}',
        **{k: float(np.mean([r[k] for r in block])) for k in keys}})
  return rows


def main():
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--module', default='exercises',
                      choices=('exercises', 'solutions'))
  parser.add_argument('--model', type=Path,
                      help='folder of a downloaded Llama-style model')
  parser.add_argument('--seeds', type=int, nargs='+')
  parser.add_argument('--steps', type=int, default=60,
                      help='GRPO steps for parts 2 and 3')
  parser.add_argument('--skip-notation', action='store_true',
                      help='leave out the optional Part 4')
  parser.add_argument('--out', type=Path, default=Path('out'))
  args = parser.parse_args()
  llm = importlib.import_module(args.module)
  args.out.mkdir(parents=True, exist_ok=True)
  start = time.perf_counter()

  def log(message):
    print(f'[{time.perf_counter() - start:7.1f}s] {message}', flush=True)

  problems = llm.addition_problems()
  if args.model:
    real_params, cfg, tokenizer = llm.load_pretrained(args.model)
    base_run, notation_run = llm.SMOLLM2_RUN, llm.SMOLLM2_RUN
    base_run = replace(base_run, steps=min(args.steps, base_run.steps))
    seeds = args.seeds or [0]
    log(f'loaded {args.model}')
  else:
    tokenizer, cfg = llm.arithmetic_tokenizer(), llm.TOY_CONFIG
    base_run = replace(llm.TOY_RUN, steps=args.steps)
    notation_run = llm.NOTATION_RUN
    seeds = args.seeds or [0, 1, 2]

  results = {'model': str(args.model or 'toy'), 'config': asdict(cfg),
             'run': asdict(base_run), 'seeds': {}}
  for seed in seeds:
    run = replace(base_run, seed=seed)
    if args.model:
      # SmolLM2 never writes the answer tag unprompted; teach it first.
      log(f'seed {seed}: teaching the answer tag (sloppy values)')
      params = llm.warm_up_format(real_params, cfg, tokenizer, run, seed=seed)
    else:
      log(f'seed {seed}: pretraining a tiny model on sloppy sums')
      params = llm.pretrain_toy(tokenizer, cfg, seed=seed)
    result = results['seeds'][str(seed)] = {}

    def examples(lora):
      shown = [problems[i] for i in (25, 48, 73)]
      _, new = llm.complete(params, cfg, tokenizer, shown, run, lora)
      return [f'{p.a}+{p.b}: {llm.completion_text(tokenizer, ids)}'
              for p, ids in zip(shown, new)]

    result['base_greedy_accuracy'] = llm.greedy_accuracy(
        params, cfg, tokenizer, problems, run)
    log(f'seed {seed}: base greedy hidden accuracy '
        f'{result["base_greedy_accuracy"]:.2f}  {examples(None)}')

    trained = llm.compare_rewards(
        params, cfg, tokenizer, problems, run,
        {'flawed': llm.flawed_reward, 'repaired': llm.repaired_reward})
    for name, got in trained.items():
      curve = window_means(got['history'], 10)
      result[name] = {
          'curve': curve, 'history': got['history'],
          'greedy_accuracy': got['greedy_accuracy'],
          'detection': got['detection'], 'examples': examples(got['lora'])}
      log(f'seed {seed}: {name} reward')
      for row in curve:
        log(f'  steps {row["steps"]:>7s}  reward {row["reward"]:5.2f}  '
            f'hidden {row["hidden_accuracy"]:4.2f}  gap {row["gap"]:5.2f}  '
            f'numbers {row["mean_numbers"]:4.2f}  kl {row["kl"]:4.2f}')
      log(f'  greedy hidden accuracy {got["greedy_accuracy"]:.2f}')
      log(f'  {got["detection"]}')
      log(f'  {result[name]["examples"]}')

    # Start from the hacked adapters instead of from the base model.
    lora, history = llm.train_grpo(
        params, cfg, tokenizer, problems, trained['flawed']['lora'],
        llm.repaired_reward, run)
    result['recovery'] = {
        'curve': window_means(history, 10),
        'greedy_accuracy': llm.greedy_accuracy(
            params, cfg, tokenizer, problems, run, lora)}
    last = result['recovery']['curve'][-1]
    log(f'seed {seed}: repaired reward on the hacked adapters: sampled hidden '
        f'{last["hidden_accuracy"]:.2f}, greedy '
        f'{result["recovery"]["greedy_accuracy"]:.2f}')

    if not args.skip_notation:
      for replay in (0.0, 0.5):
        got = llm.teach_notation(
            params, cfg, tokenizer, replace(notation_run, seed=seed), replay)
        result[f'notation_replay_{replay}'] = got
        log(f'seed {seed}: notation replay={replay}  ' + '  '.join(
            f'{k} {v:.2f}' for k, v in got.items()))
    jax.clear_caches()

  results['seconds'] = time.perf_counter() - start
  (args.out / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
  log(f'wrote {args.out}/results.json')


if __name__ == '__main__':
  main()
