# Project 6 · Implement a recent paper

**When:** after Lecture 24. **Time:** about 5 hours. **Needs:** a laptop CPU and
your Project 2 code.

You add **Attention Residuals** (Kimi Team,
[arXiv 2603.15031](https://arxiv.org/abs/2603.15031), March 2026) to your own
model, working from the paper. Then you test one of its claims the way Lecture
24 teaches: say what would prove it wrong, run, and report what happened.

The idea in one paragraph. A transformer adds every sublayer's output to one
running sum, each with weight 1. AttnRes replaces the sum. Each sublayer reads a
weighted mix of the token embedding and all earlier sublayer outputs. The
weights come from a softmax over depth, computed for every token. **Block
AttnRes** keeps the plain sum inside a block and mixes only one sum per finished
block.

A **sublayer** is one attention or one MLP. A model with 4 blocks has 8
sublayers. The paper calls each of them a layer.

## Before you start

Copy this folder into your own workspace, then from your copy:

```shell
python -m pip install -r requirements.txt
LAB_STARTER=1 python -m pytest lab_test.py::ClaimTest
```

Work in [exercises.py](exercises.py). The [tests](lab_test.py) check the
[reference](solutions.py) unless `LAB_STARTER=1` is set. The starter holds all
of Project 2 as finished code. Your new functions are empty. Try each part
before you open the reference.

New in `ModelConfig`: `residual` ('add', 'attnres' or 'block_attnres') and
`attnres_blocks` (N, the number of blocks). The default 'add' gives Project 2
bit for bit. We checked parameters, logits and short training runs against
Project 2's file.

Provided for you: `sublayer(params, h, cfg, index)` computes one attention or
MLP with its PreNorm and no residual. `window_losses` splits the validation loss
into one score per window.

## Part 1 · Read, and write the claim down (45 minutes, `ClaimTest`)

Read Sections 3 and 5 of the paper. Then write the first part of `report.md`
**before you write any model code**:

- The claim, as one sentence that can be false.
- The metric, the seeds, the number of steps and the model size.
- The result that would prove the claim wrong.
- Your prediction, with a number.

The reference used this. You may copy it or make yours stricter.

- **Claim 1:** at equal parameter count, AttnRes, and also Block AttnRes, has a
  lower validation loss (bits per byte at the last step) than fixed residuals.
- **Proven wrong if** the 95% paired bootstrap interval of (variant − add) lies
  entirely above zero. An interval that contains zero supports neither side.
- **Confirmed only if** the interval lies below zero both over seeds and over
  validation windows.
- **Claim 2:** activation sizes are more even across depth with Block AttnRes.
- **Proven wrong if** the largest RMS divided by the smallest, over what the
  sublayers after the first and the final norm read, is not smaller than for
  'add' on every seed.

Then write `claim_verdict`, the decision rule for one interval.

## Part 2 · Attention over depth (30 minutes, `DepthAttentionTest`)

Write `depth_attention`. For each token it does this:

- Keys: RMSNorm of each source.
- Score: one learned **pseudo-query** dotted with each key. The query is a
  parameter of the destination, the same for every token.
- Weights: softmax over the sources.
- Output: the weighted sum of the **raw** sources, not of the keys.

The test works two sources out by hand. Do the same on paper first.

## Part 3 · Full AttnRes (1.5 hours, `AttnResTest`)

Write `init_residual_params`, `residual_overhead` and `forward_trace`.
`init_params`, `forward` and `predict_cost` already call them.

- There are L + 1 destinations: the L sublayers and the output head.
- Pseudo-queries start at zero. Every weight is then 1/M for M sources, so the
  model starts as a plain average.
- Source 0 is the embedding.
- `forward_trace` must also work with 'add', where it must equal `forward`.
- Use a Python loop over the sublayers. `jax.jit` unrolls it.

**Write down before you run the tests:** how many parameters does AttnRes add
for d_model = 16 and 4 blocks?

## Part 4 · Block AttnRes (1 hour, `BlockAttnResTest`)

Write `block_sizes` and extend `forward_trace`.

- Inside a block the outputs are summed, as usual.
- The sources of a sublayer are the embedding, the sum of every finished block,
  and, from the block's second sublayer on, the partial sum of its own block.
- The output head reads the embedding and all N block sums.

One sublayer per block must give exactly full AttnRes. Check also what you
store: N + 1 tensors per token instead of L + 1. That is O(N·d), not O(L·d).

## Part 5 · The measurement (45 minutes, `MeasurementTest`)

Write `paired_bootstrap_ci` (as in Lab 24) and `layer_output_rms`.

Pair the scores. Both models see the same seed, the same batches and the same
validation text, so subtract first and resample the differences.

There are two things you can resample, and they answer different questions:

- **Seeds:** would another initialization and batch order give this sign?
- **Validation windows:** would another piece of text give this sign? The seeds
  are averaged first and stay fixed.

Neither covers the other. Neither covers another data set or another size.

## Part 6 · Run and report (45 minutes)

```shell
python run.py
python run.py --full
python run.py --full --first-seed 5
```

Inside the course folder the default text is the bundled `nanolm/corpus.txt`.
Elsewhere, add `--text`. Add `--module solutions` to run the reference. The run
writes `out/results.json`.

**Write down before you run:** will each claim hold? By how much?

### What the reference measured

Bundled text (5406 training tokens), Project 2's modern block with all its
switches, d_model 64, 300 steps, on a shared and busy 4-core CPU. The variants
have equal size: the MLP is one unit narrower to pay for the new vectors.
Differences are variant − add, in bits per byte. Negative is better.

`python run.py`: 8 sublayers, 2 AttnRes blocks, seeds 0 to 2, about 200,000
parameters. 9 minutes under load; expect less on an idle machine.

- Mean loss: add 3.330, AttnRes 3.343, Block AttnRes 3.304.
- AttnRes: +0.014. Over seeds [−0.014, +0.035], over windows
  [−0.008, +0.035]. **Inconclusive.**
- Block AttnRes: −0.025. Over seeds [−0.034, −0.008], over windows
  [−0.043, −0.008]. **Confirmed** by the rule.

`python run.py --full`: 12 sublayers, 3 blocks, seeds 0 to 4, about 291,000
parameters. 22 minutes under load.

- Mean loss: add 3.349, AttnRes 3.351, Block AttnRes 3.331.
- AttnRes: +0.002. Over seeds [−0.010, +0.014], over windows
  [−0.029, +0.031]. **Inconclusive.**
- Block AttnRes: −0.018. Over seeds [−0.044, −0.001], over windows
  [−0.032, −0.004]. **Confirmed** by the rule, but barely. Seed by seed:
  +0.005, −0.014, −0.006, −0.067, −0.009. One seed carries much of the mean.

**The replication.** `python run.py --full --first-seed 5`: the same
12-sublayer models on five seeds we had not used. 19 minutes under load.

- Mean loss: add 3.361, AttnRes 3.346, Block AttnRes 3.355.
- AttnRes: −0.015. Over seeds [−0.030, +0.002], over windows
  [−0.045, +0.014]. Inconclusive.
- Block AttnRes: −0.006. Over seeds [−0.026, +0.015], over windows
  [−0.024, +0.013]. **Inconclusive.** Seed by seed: +0.006, +0.017, −0.038,
  −0.031, +0.017.

**Our verdict on claim 1: inconclusive.** The two 'confirmed' results for Block
AttnRes did not survive new seeds. Its mean stayed negative in all three runs
(−0.025, −0.018, −0.006), so a small gain is possible. These runs cannot show
it. Full AttnRes gave +0.014, +0.002 and −0.015. Report this, not the best run.

**Magnitudes: the claim did not show up.** Largest RMS over smallest, per seed,
on the 12-sublayer runs (first run, then replication):

- add: 1.75 to 1.93, then 1.69 to 1.99.
- AttnRes: 2.30 to 3.16, then 1.96 to 3.21.
- Block AttnRes: 1.89 to 2.86, then 2.08 to 2.52.

On average fixed residuals were the most even in all three runs, so
**claim 2 did not replicate**. With 'add' the state stayed near 0.06 at every
depth and rose to 0.10 only before the final norm. There was little growth to
cure. With AttnRes the states fall to about 0.02, because they are averages.

### How to read this

- All three models are **worse than the bigram baseline** (3.25). The text is
  tiny and they overfit. These runs compare three ways of overfitting it.
- The effect, about 0.02 bits per byte or 0.6%, is the size of what moves when
  you change the seed.
- The paper reports, for its 436M-parameter model (16 layers, 87.9B tokens),
  validation losses of 1.766 for the baseline, 1.737 for full AttnRes and 1.746
  for Block AttnRes (its Table 2, in nats; not comparable with ours). There full AttnRes beats Block AttnRes. Here it was the
  other way round, and full AttnRes did not help at all. We do not know why.
- We made two comparisons and two intervals for each, without correcting for
  it. Five seeds are very few for a percentile bootstrap. It tends to be too
  narrow.

## What the paper does not say, and what we chose

Check these against the paper. If you choose differently, write it down.

- The paper gives each destination "one RMSNorm and one pseudo-query". We gave
  the RMSNorm a learned gain, starting at 1. So the overhead is 2·d·(L + 1).
- No division by √d in the score. The paper's formula has none.
- The output head has its own pseudo-query in both variants, and the embedding
  is among its sources. The paper only says that the output layer aggregates all
  block representations.
- The final norm stays after that aggregation, and each sublayer keeps its
  PreNorm, as in the paper's pseudocode.
- If L is not divisible by N, the last block takes the extra sublayers.
- AdamW weight decay also applies to the new vectors.
- The paper plots "output magnitude" without a formula. We use RMS, and the
  max/min ratio is our own summary.
- The first sublayer has only one source. Its query and gain never learn. We
  kept them so that every destination looks the same.

Also not tested here: the paper's faster Block AttnRes for training across
devices and for decoding, and everything it shows at large scale.

## Your report

One page, `report.md`:

1. The claim, the metric and what would prove it wrong, written before the runs.
2. Your prediction and why.
3. The differences with both intervals, seed by seed.
4. For each claim: confirmed, did not replicate, or inconclusive.
5. The depth profile, and what it says about the magnitude claim.
6. What would change at scale: depth, data, what you would run next, and what
   it would cost (use `predict_cost`).
7. Which of the choices above could change your result.

A null result is a full result. Do not change the rule after you saw numbers.
If you try something new afterwards, call it exploratory.

## Done when

- `LAB_STARTER=1 python -m pytest lab_test.py` passes.
- `report.md` has all seven items, its first item was written first, and every
  number comes from a run you made.

**Going further:** give the query a dependence on the token (the paper's
input-dependent variant) and test whether it helps. Or remove the RMSNorm on
the keys. Or try 1, 2, 3 and 6 blocks on the 12-sublayer model. Use new seeds
for anything you picked after looking.
