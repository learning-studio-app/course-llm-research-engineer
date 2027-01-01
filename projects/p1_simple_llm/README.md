# Project 1 · The simple LLM

**When:** after Lecture 4. **Time:** about 6 hours. **Needs:** a laptop CPU.

Build the first version of the one model you will keep for the rest of the
course. It is a small GPT-2-style Transformer, trained from raw text. You
already wrote most of the parts in Labs 1 to 3. The new work is what turns
parts into an experiment you can trust: a split without leakage, baselines,
exact resuming, a cost prediction and a comparison over several seeds.

Keep the function names and signatures. Project 2 starts from this file, and
every later project runs against the same interface.

## Before you start

Copy this folder into your own workspace, then from your copy:

```shell
python -m pip install -r requirements.txt
LAB_STARTER=1 python -m pytest lab_test.py::ModelTest
```

Work in [exercises.py](exercises.py). The [tests](lab_test.py) check the
[reference](solutions.py) unless `LAB_STARTER=1` is set. Try each part before
you open the reference.

## Part 1 · Assemble the model (1 hour, `ModelTest`)

Fill in `train_bpe`, `encode`, `decode`, `init_params`, `forward` and
`token_losses` from your labs. Three things differ from the labs:

- `decode` replaces invalid UTF-8 instead of raising, because a sampled
  sequence can stop in the middle of a character.
- `token_losses` returns one loss per token. The caller decides how to average.
- `cfg.use_positions` switches the position embeddings off without changing the
  parameters. You need that switch in Part 5.

Name the parameters as you like, but stack the blocks for `lax.scan`, tie the
output weights to the token embedding, and use no bias in the linear layers.

## Part 2 · Data and baselines (1 hour, `DataTest`)

`prepare_corpus` drops repeated paragraphs, splits by paragraph and only then
trains the tokenizer, on the training part alone. The last
`round(n × val_fraction)` paragraphs are for validation, with at least one
paragraph on each side. Raise `ValueError` for bad input.

`ngram_baselines` scores three simple predictors on `val_ids[1:]`:

- **uniform:** every token is equally likely.
- **unigram:** training counts plus one, divided by their sum.
- **bigram:** (count(prev, next) + alpha·V·unigram(next)) ÷
  (count(prev, ·) + alpha·V).

Report bits per byte, not nats per token. A tokenizer with longer tokens has a
higher loss per token even when its model is better, so only the per-byte
number lets you compare vocabularies.

**Write down before Part 3:** by how much do you expect to beat the bigram?

## Part 3 · Train, stop and resume (1 hour 30 minutes, `TrainTest`)

- `evaluate` covers every target in `val_ids[1:]` exactly once, including the
  short last window. It must not depend on the batch size.
- `fit` trains up to step `until`. It adds a history row with `step`,
  `train_nats` (the mean since the last row) and `val_bpb` at each multiple of
  `eval_every`, and at the end. Raise `FloatingPointError` if a loss is not
  finite.
- `save_run` and `load_run` store everything needed to continue.

The test trains 20 steps in one go, then 10 steps, a save, a load and 10 more.
The weights must be identical, bit for bit. If they are not, look for state
that lives outside `TrainState`. The usual cause is a data loader with its own
random generator. Derive each batch from `fold_in(state.key, state.step)`.

## Part 4 · Predict the cost (30 minutes, `CostTest`)

`predict_cost` returns three integers from formulas alone: the parameters, the
bytes of weights plus two Adam moments in fp32, and the FLOPs of one training
step. Count the matrix products, including the output layer, and take the
backward pass as twice the forward pass.

## Part 5 · Experiment (1 hour, `ExperimentTest`)

`compare_variants` trains the baseline and each variant on the same seeds and
compares them seed by seed. It only says `better` or `worse` when all seeds
agree. `generate` continues a prompt and keeps going after the context is full.

Now run the whole project:

```shell
python run.py --text path/to/corpus.txt --compare
```

Inside the course folder you can leave out `--text`; it uses the bundled
`nanolm/corpus.txt`. The run takes a few minutes and writes `out/results.json`
and `out/run.npz`. Keep the second file, because Project 2 compares against it.

With the reference, the bundled text gave these numbers on a 4-core CPU. Yours
will differ a little:

- Baselines: uniform 5.61, unigram 4.05 and bigram 3.25 bits per byte.
- The model: 3.24 on average over three seeds. That is barely better than the
  bigram. Eight kilobytes of training text is very little, so the limit here is
  the data and not the model.
- Without position embeddings: worse on all three seeds, by 0.02 to 0.05.
- With one layer instead of two: unclear. One seed says worse, and the other
  two say there is no difference.

## Part 6 · Report (1 hour)

Write one page, `report.md`, that someone could check:

1. Your prediction from Part 2, the result, and why they differ.
2. Baselines and the model in one table, in bits per byte.
3. Predicted FLOPs per step and the FLOP/s you measured.
4. One comparison of your own. Change one thing, use three seeds, and say what
   the result does not show.
5. A sample of the text, and one thing the model clearly has not learned.

Then give it more data. Use a public-domain book of your choice with
`--text book.txt --steps 3000 --d-model 128 --layers 4`. Start the run before
you write the report. Does the gap to the bigram grow?

## Done when

- `LAB_STARTER=1 python -m pytest lab_test.py` passes.
- `report.md` has all five items, and every number comes from `results.json`.

**Going further:** train 50 steps with your hand-written gradients from Lab 4.
The loss curve should lie on top of the automatic one.
