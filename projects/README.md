# Projects: one LLM, from simple to specialized

The labs teach one idea at a time. The projects put the ideas into **one model
that you keep improving**. You write it simply in Project 1. After that you
change its architecture, scale its training and specialize it, always behind the
same functions and always measured against your previous version.

Two tracks run side by side in the first four projects:

- **Architecture:** what the model is.
- **Scale:** how much data, how large a model and how many devices.

## The series

Every project has a reference solution, a starter, tests that the course CI runs, and real numbers from the reference in its README.

- **Project 1 · [The simple LLM](p1_simple_llm/README.md)** (after Lecture 4,
  6 hours). Architecture: GPT-2 style, with learned positions, LayerNorm, GELU
  and full attention. Scale: a small text on a CPU, with exact resuming.
- **Project 2 · [The modern block](p2_modern_block/README.md)** (after Lecture 8, 6 hours). Architecture:
  RMSNorm, RoPE, SwiGLU, grouped-query attention and QK-Norm, added one at a
  time at equal parameter count. Scale: AdamW against Muon, then more data and
  three model sizes to fit your own small scaling law.
- **Project 3 · [Attention variations on one GPU](p3_attention_variants/README.md)** (after Lecture 12, 7 hours).
  Architecture: FlashAttention-style tiled attention, which must give the same
  result as Project 2; sliding-window layers mixed with global layers; gated
  attention; and one recurrent hybrid. Scale: a larger model and a longer
  context on one GPU, with rematerialization and bf16.
- **Project 4 · [Many devices](p4_many_devices/README.md)** (after Lecture 16, 7 hours). Architecture:
  unchanged, on purpose. Scale: data parallelism, FSDP and tensor parallelism,
  first on 8 virtual CPU devices and then on real GPUs if you have them. Each
  must match the one-device loss. Then train the largest version on the most
  data.
- **Project 5 · [Specialize it](p5_specialize/README.md)** (after Lecture 20,
  6 hours). Post-train your own model: supervised fine-tuning and LoRA, then
  DPO and GRPO (with a reward you can check) side by side from the same
  starting point. Measure what each stage forgets.
- **Project 6 · [Implement a recent paper](p6_recent_paper/README.md)** (after Lecture 24, 5 hours). Add
  [Attention Residuals](https://arxiv.org/abs/2603.15031) (Kimi Team, March
  2026) to your model from the paper alone. It replaces the fixed residual sum
  with learned attention over earlier layers. State the claim you test, and the
  result that would prove it wrong, before you run.
- **Project 7 · [Teach an existing LLM to say "I don't know"](p7_existing_llm_abstain/README.md)** (after Project 5,
  4 hours). Load the open weights of SmolLM2-135M-Instruct into your own model
  code, and train it with LoRA and DPO to decline only when the answer is not
  in the text. The trap: a model that always declines looks safe.
- **Project 8 · [Train an existing LLM against a flawed reward](p8_flawed_reward/README.md)** (after
  Project 7, 4 hours). Use GRPO with a checker that has a loophole. Watch the
  model find it, prove it with a hidden test, and repair the reward. An optional
  third case adds a new notation the model has never seen and measures how much
  it forgets.

That is about 45 hours on top of the lab homework.

Projects 7 and 8 run on a tiny stand-in model by default, and their tests use it.
The real SmolLM2 run (`run.py --model …`) has not been run by the course authors
yet, because the build machine could not download the weights.

## Why these variations

They follow Sebastian Raschka's
[Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
and his 2026 updates:

- Grouped-query attention is in 65.5% of the 110 open-weight models he counted
  for 2026, multi-head latent attention in 30.9% and recurrent hybrids in 30.9%
  ([December 2026](https://sebastianraschka.com/blog/2026/attention-in-open-weight-llms.html)).
  That is why Project 2 uses the first, and Project 3 adds a hybrid. Latent
  attention is taught in Lecture 23 and its lab.
- New models mix full attention with cheaper layers, or drop full attention
  completely
  ([November 2026](https://sebastianraschka.com/blog/2026/full-to-hybrid-attention.html)).
  That is why Project 3 compares mixes of layers, not only single layers.
- Sliding-window and gated attention are described in his
  [guide to attention variants](https://magazine.sebastianraschka.com/p/visual-attention-variants).

## Rules for every project

1. Predict first, then run.
2. Change one thing at a time, on at least three seeds.
3. Keep the old version as the baseline, and keep its tests passing.
4. Every project has a laptop-size version that its tests check. GPU runs are
   extra.
5. Each folder has the same five files as a lab, plus `run.py` for the full
   experiment.
