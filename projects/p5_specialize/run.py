"""Runs the whole post-training pipeline and writes the numbers you report.

  python run.py                          your exercises.py, a few minutes
  python run.py --module solutions       the reference, to compare against
  python run.py --copy-rate 0.7          sloppier demonstrations
  python run.py --seed 1                 another seed
  python run.py --text book.txt          other pretraining text
"""

import argparse
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp

HERE = Path(__file__).resolve().parent


def main():
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--module', default='exercises',
                      choices=('exercises', 'solutions'))
  parser.add_argument('--text', type=Path,
                      default=HERE.parents[1] / 'nanolm' / 'corpus.txt')
  parser.add_argument('--copy-rate', type=float, default=0.5)
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--pretrain-steps', type=int, default=300)
  parser.add_argument('--sft-steps', type=int, default=1200)
  parser.add_argument('--lora-steps', type=int, default=1500)
  parser.add_argument('--dpo-steps', type=int, default=100)
  parser.add_argument('--grpo-steps', type=int, default=150)
  parser.add_argument('--rank', type=int, default=8)
  parser.add_argument('--out', type=Path, default=Path('out'))
  args = parser.parse_args()
  llm = importlib.import_module(args.module)
  args.out.mkdir(parents=True, exist_ok=True)
  start = time.perf_counter()

  def log(message):
    print(f'[{time.perf_counter() - start:5.0f} s] {message}', flush=True)

  # Pretraining: Project 1's model with a byte tokenizer.
  lines = args.text.read_text(encoding='utf-8').splitlines()
  text = '\n'.join(l for l in lines if not l.startswith('#'))
  corpus = llm.prepare_corpus(text, 256)
  cfg = llm.ModelConfig(vocab_size=256, max_seq_len=32)
  run = llm.RunConfig(steps=args.pretrain_steps, seq_len=32, eval_every=100,
                      learning_rate=3e-3, seed=args.seed)
  state, history = llm.fit(corpus, cfg, run)
  log(f"pretrained: {history[-1]['val_bpb']:.3f} bits/byte")
  base, cfg = llm.add_special_tokens(state.params, cfg, args.seed)

  words = llm.make_words(3000, seed=0)
  test, train_words = words[:200], words[200:]
  data = llm.make_batch(
      llm.sft_examples(train_words, args.copy_rate, args.seed),
      cfg.max_seq_len)

  # SFT on every weight, then the same data through LoRA adapters only.
  sft, losses = llm.train(
      base, lambda p, b: llm.sft_loss(p, b, cfg), data, args.sft_steps, 3e-3,
      seed=args.seed)
  log(f'full SFT: loss {losses[-20:].mean():.3f}')
  lora = llm.lora_init(jax.random.key(args.seed + 1), base, args.rank)
  lora = llm.train_lora(base, lora, data, cfg, args.lora_steps, seed=args.seed)
  lora_sft = llm.apply_lora(base, lora)
  log('LoRA SFT done')

  # DPO and GRPO both start from the full SFT model, so they compare fairly.
  chosen, rejected = llm.preference_batches(train_words, cfg.max_seq_len)
  held_out = llm.preference_batches(test, cfg.max_seq_len, seed=1)
  dpo = llm.apply_lora(sft, llm.train_dpo(
      sft, chosen, rejected, cfg, steps=args.dpo_steps, rank=args.rank,
      seed=args.seed))
  log('DPO done')
  adapters, rewards = llm.train_grpo(
      sft, train_words, cfg, steps=args.grpo_steps, rank=args.rank,
      seed=args.seed)
  grpo = llm.apply_lora(sft, adapters)
  log(f'GRPO done: sampled reward {sum(rewards[:10]) / len(rewards[:10]):.2f}'
      f' -> {sum(rewards[-10:]) / len(rewards[-10:]):.2f}')

  stages = {'pretrained': base, 'sft': sft, 'lora_sft': lora_sft, 'dpo': dpo,
            'grpo': grpo}
  report = llm.stage_report(stages, corpus, test, cfg)
  for name, row in report.items():
    row['preference_accuracy'] = llm.preference_accuracy(
        stages[name], *held_out, cfg)
    print(f"{name:11s} accuracy {row['accuracy']:.3f}"
          f"  preference {row['preference_accuracy']:.3f}"
          f"  pretraining text {row['bpb']:6.3f} bits/byte"
          f"  ({row['forgotten_bpb']:+.3f})")

  def sizes(tree):
    return int(sum(jnp.size(x) for x in jax.tree_util.tree_leaves(tree)))

  result = {
      'model': asdict(cfg), 'args': {k: str(v) for k, v in vars(args).items()},
      'params': sizes(base), 'lora_params': sizes(lora), 'stages': report,
      'grpo_reward': rewards, 'seconds': time.perf_counter() - start,
  }
  (args.out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
  log(f'wrote {args.out}/results.json')


if __name__ == '__main__':
  main()
