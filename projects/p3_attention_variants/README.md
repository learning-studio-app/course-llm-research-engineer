# Project 3 · Attention variations on one GPU

**When:** after Lecture 12. **Time:** about 6½ hours, plus 1 hour for the
stretch part. **Needs:** a laptop CPU, your Project 2 code and Labs 10 and 12.
A GPU is optional.

You keep the model from Project 2 and change how its layers look at the past.
You compute attention in tiles, give some layers a sliding window, add a gate,
and replace some layers by a recurrence with a fixed-size memory. Then you make
a larger model fit: rematerialization and bfloat16.

Project 2's functions keep their names. With the default fields you get
Project 2 bit for bit, so your old configurations and saved runs still work.

## Before you start

Copy this folder into your own workspace, then from your copy:

```shell
python -m pip install -r requirements.txt
LAB_STARTER=1 python -m pytest lab_test.py::TiledTest
```

Work in [exercises.py](exercises.py). The [tests](lab_test.py) check the
[reference](solutions.py) unless `LAB_STARTER=1` is set. Try each part before
you open the reference. Do the parts in order.

Project 2 is all in the starter and works. `init_params`, `forward` and
`predict_cost` are already extended. They call your functions only when a new
switch is on.

New fields, all provided:

- `ModelConfig.layer_pattern`: the kinds of layer, repeated up the stack.
  `'global'` is full attention, `'local'` is a sliding window and `'linear'` is
  the recurrence. `('local', 'local', 'local', 'global')` with 8 layers gives
  two such groups. Check `layer_kinds(cfg)`: with 2 layers you would get no
  global layer.
- `ModelConfig.window`, `gated`, `attention` (`'dense'`, `'tiled'` or
  `'tiled_vjp'`) and `block_size`.
- `RunConfig.remat` (`'none'`, `'full'` or `'dots'`) and `compute_dtype`.

New parameter names: `params['ag']` holds `w_ag` and `b_ag` of the gates.
`params['gdn']` holds `w_alpha`, `b_alpha`, `w_beta`, `b_beta` and `o_g` of the
linear layers. Their first axis counts only the layers that use them.

## Part 1 · Tiled attention (1 hour 30 minutes, `TiledTest`)

Write `online_softmax_update` and `tiled_attention`. This is Lab 10 with three
changes:

- Any length. T need not be a multiple of the block size.
- A whole batch at once, with grouped queries. Do not copy the keys. Fold the
  query heads of one group into the query axis.
- Skip key blocks that lie wholly in the future. A Python loop over query
  blocks, with `lax.scan` over the key blocks of each, does this with static
  shapes.

Give `tiled_attention` its `window` argument now: a mask on positions, and no
blocks before the window.

The result must equal `grouped_attention` to about 1e-5, gradients included.

## Part 2 · Sliding windows (1 hour, `WindowTest`)

Write `window_mask` and `kv_cache_bytes`. A window of w means a token sees w
tokens, itself included.

A local layer keeps at most w keys and values per key-value head, however long
the text is. Gemma 3 uses five local layers (window 1024) for each global one
([report](https://arxiv.org/abs/2503.19786)). gpt-oss alternates dense and
window layers, with a window of 128
([model card](https://arxiv.org/abs/2508.10925)).

**Write down before the tests:** two local layers with window 5. A token
changes at position 4. What is the first position whose logits cannot change?

## Part 3 · Gated attention (45 minutes, `GatedTest`)

Write `init_gate` and `gated_output`. Each number of the attention output is
multiplied by a sigmoid computed from the block's normalized input, before
`wo`. With the heads concatenated, one matrix gives every head its own gates.

This is the output gate of [Gated Attention](https://arxiv.org/abs/2505.06708)
(Qiu and others, 2025). Qwen3-Next uses it in its full-attention layers; see
section 6 of
[Raschka's guide](https://magazine.sebastianraschka.com/p/visual-attention-variants).

Start the gates almost open: every bias is `GATE_BIAS` = 4. That start is our
choice for a safe comparison. The paper's formula does not require it.

## Part 4 · A recurrent layer (1 hour 30 minutes, `LinearTest`)

Write `delta_rule_attention`, `delta_rule_parallel` and
`linear_attention_layer`. The layer is a small form of
[Gated DeltaNet](https://arxiv.org/abs/2412.06464). Its memory is one
head_dim × head_dim matrix S per key-value head. For each token:

- forget: S = alpha × S;
- correct: S = S + beta × (v − S k) kᵀ, with k of length 1;
- read: out = S q.

For the parallel form, write the state as a sum of writes, S_t = Σ_i G[t, i]
u_i k_iᵀ, where G[t, i] = alpha_(i+1) × … × alpha_t. Put this into the update
and you get a triangular system for the writes u. `jax.scipy.linalg` solves it.
The two forms must agree.

We leave out things the paper's model has, such as the short convolution on q, k
and v. Qwen3-Next mixes three such layers with one gated attention layer.
`LinearTest` also trains a model with all three layer kinds.

## Part 5 · Scale on one device (1 hour, `ScaleTest`)

Write `remat_layer`, `cast_floating`, `loss_and_grad` and `grad_temp_bytes`
(Lab 12).

- `remat_layer` wraps one layer. `forward` already calls it.
- In `loss_and_grad` the master weights stay float32. Cast a copy to
  `compute_dtype` inside the loss, so that the gradients come back in float32.
- `grad_temp_bytes` compiles the step on shapes only and reads
  `memory_analysis()`.

**Write down before you run:** by what factor will full rematerialization cut
the temporary memory? Will it be slower?

## Stretch · Your own backward pass (1 hour, `RecomputeTest`)

Write `recompute_attention` with `jax.custom_vjp`. Decorate it with
`functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4))` and register the
two passes with `defvjp`. The forward pass saves q, k, v, the output and one
log-sum-exp per query. The backward pass computes each tile of probabilities P
again. With output gradient dO and scores S = QKᵀ / √d:

- dS = P × (dO Vᵀ − the row sum of dO × O);
- dQ = dS K / √d, dK = dSᵀ Q / √d, dV = Pᵀ dO.

## Part 6 · Run and report (45 minutes)

```shell
python run.py
python run.py --long
```

Inside the course folder the default text is the bundled `nanolm/corpus.txt`.
Elsewhere, add `--text`. `run.py` writes `out/results.json` (or
`out/results_long.json`). Add `--module solutions` to run the reference.

**Write down before you run:** at equal size, which of window mix, gates and
hybrid beats the baseline? In the copy task, a block of 48 tokens is repeated
and the window is 8. Which of the four models can copy it?

### What the reference measured

Bundled text (5406 training tokens), 4 layers, d_model 64, 300 steps, three
seeds, about 200,000 parameters each. The baseline is Project 2's modern model.
The machine was a shared 4-core CPU. Without flags the run took 6 minutes (14
on a busy machine), and `--long` took 19 minutes.

Bits per byte, lower is better. Baselines: uniform 5.61, unigram 4.05, bigram
3.25. No model here beats the bigram at this size, length and step count. So
read the results as comparisons on a tiny text, not as good language models.

**Context 64, window 8.** Mean of the last step. "Worse" means all three seeds
agree. KV-cache bytes are for 32,768 tokens.

- baseline: 3.330. Cache 32.0 MiB.
- window mix (3 local, 1 global): 3.453, worse. Cache 8.0 MiB.
- gated: 3.314, unclear (seeds +0.005, −0.012, −0.043). Cache 32.0 MiB.
- hybrid (3 linear, 1 global): 3.650, worse. Cache 8.0 MiB.

Time for one step was 60 to 63 ms for the attention models and 77 ms for the
hybrid. Timings on this machine moved by 25% or more between repeats, so do not
rank close ones.

**Context 256, window 32** (`--long`):

- baseline: 3.405.
- window mix: 3.627, worse. Cache 8.0 MiB.
- local only: 3.613, worse. Cache 0.03 MiB.
- hybrid: 3.864, worse. Cache 8.0 MiB.

The loss by position does not show what you might expect. The local models are
worse already for the first 32 tokens (3.58 to 3.60 against 3.43), where a
window of 32 hides nothing. So the gap is not only missing far context: the
weights that training found are worse. This text cannot tell you where far
context matters.

**The copy task can.** Accuracy on the repeated tokens, three seeds, chance
0.062, window 8, 600 steps:

- baseline: 0.993, 0.995, 0.993.
- window mix: 0.802, 0.388, 0.887.
- local only: 0.074, 0.058, 0.047.
- hybrid: 0.323, 0.169, 0.380.

Four local layers with window 8 reach at most 28 tokens back, so they cannot
copy from 48. One global layer is enough to do it, but not reliably in 600
steps. The hybrid has to hold 48 random tokens in a small matrix, and did so
only in part. We did not run longer, so we do not know where it ends.

**One larger model, same maths** (4 layers, d_model 128, batch 4 × 256).
Temporary memory of one gradient step, from `memory_analysis()` on CPU:

- dense: 97 MiB.
- tiled: 146 MiB. Autodiff keeps every tile, and more besides.
- tiled with your backward pass: 82 MiB.
- remat full: 25 MiB. Remat dots: 35 MiB.
- bfloat16: 78 MiB.

Tiled attention was about twice as slow as dense here. FlashAttention wins on a
GPU because tiles fit in fast on-chip memory and the kernel is hand-written. XLA
on a CPU gives you neither. Remat was not measurably slower or faster than no
remat: the timings were within the noise.

### With a GPU

```shell
python run.py --device gpu --text book.txt
```

This trains 4 layers of d_model 256 on a context of 1024 tokens with a window of
128, for 3000 steps. Use a text of at least a few hundred kilobytes, and change
`--layers`, `--d-model` or `--context` to taste. **We have not run this path.**
We had only a CPU. The CPU tokenizer is also slow on large texts.

## Your report

One page, `report.md`:

1. Your predictions, and what happened.
2. The four layouts with parameter counts and seed-by-seed verdicts.
3. The KV-cache bytes of each layout at 32,768 tokens, worked out by hand for
   one of them.
4. The copy task. Explain the local-only result from the window and the number
   of layers.
5. Memory and time of tiled, remat and bfloat16.
6. One sentence on what these runs do not show.

## Done when

- `LAB_STARTER=1 python -m pytest lab_test.py` passes (`RecomputeTest` only if
  you did the stretch).
- `report.md` has all six items, and every number comes from a run you made.

**Going further:** run the copy task for 2000 steps. Or try the pattern
`('local', 'global')` and compare it with three to one.
