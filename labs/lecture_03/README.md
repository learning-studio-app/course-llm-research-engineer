# Lecture 3 · The language-modeling objective and a jitted training loop

Turn the Lecture 2 Transformer forward pass into a working learner: stable
next-token cross-entropy, deterministic off-by-one batching, an explicit
`TrainState` pytree updated with Optax and `jax.lax.scan`, evaluation
perplexity, and static-shape autoregressive sampling. The Lecture 2 model
helpers (`TransformerConfig`, `init_params`, `forward_single`, `forward`) are
included so this directory runs standalone on a CPU.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed. The [tests](lab_test.py) default to [the reference](solutions.py).
**Set `LAB_STARTER=1` to check your own code**; unfinished exercises raise
`NotImplementedError`. Start with `LossTest`, then try `DataPipelineTest`,
`TrainLoopTest` and `EvalAndSampleTest`. Those four core classes cover the
in-class functions only. The after-class functions have their own classes
(`LossStretchTest`, `DataPipelineStretchTest`, `TrainLoopStretchTest` and
`EvalAndSampleStretchTest`), so a core class can pass before you start the
stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::LossTest
LAB_STARTER=1 python -m pytest lab_test.py::DataPipelineTest
LAB_STARTER=1 python -m pytest lab_test.py::TrainLoopTest
LAB_STARTER=1 python -m pytest lab_test.py::EvalAndSampleTest
LAB_STARTER=1 python -m pytest lab_test.py::LossStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::DataPipelineStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::TrainLoopStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::EvalAndSampleStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 3.1 · Stable cross-entropy loss, masking and perplexity

Core (`LossTest`): implement `cross_entropy_loss`, `perplexity` and
`bits_per_byte`. Compute `lse(z) - z_y` in `float32` using the max-shifted
log-sum-exp trick and `jnp.take_along_axis` so you never materialize a
`(B, T, V)` one-hot matrix. Confirm that an all-zero mask returns `0.0` (not
`NaN`), shifting logits by `+1e5` keeps the loss unchanged and finite, uniform
logits give `ln(V)`, and `bits_per_byte(3 * ln(2), 1, 4) == 0.75`.

After class (`LossStretchTest`): implement `label_smoothed_cross_entropy`,
which mixes the one-hot target with a uniform distribution over the vocabulary
and matches `cross_entropy_loss` at `smoothing=0.0`.

## 3.2 · Deterministic batching and splits

Core (`DataPipelineTest`): implement `split_corpus`, `sample_batch` and
`iter_eval_batches` over a flat 1D `int32` token array. Slice contiguous windows
of length `seq_len + 1` so targets are shifted by one (`x[:, 1:] == y[:, :-1]`),
keep train and validation slices disjoint, and verify `sample_batch` runs
identically inside `jax.jit(sample_batch, static_argnums=(2, 3))`.

After class (`DataPipelineStretchTest`): implement `pack_documents` to join
encoded documents into a flat `int32` array separated (and terminated) by
`eod_id`.

## 3.3 · Jitted `train_step` and scanned multi-step loop

Core (`TrainLoopTest`): implement `init_train_state`, `make_train_step` and
`make_train_n_steps` around the `TrainState(NamedTuple)` pytree. Keep
`make_train_step` un-jitted so the same step function can be jitted with
`donate_argnums=(0,)` directly or passed into `make_train_n_steps` (which wraps
`jax.lax.scan` in the outer donated `jit`). Keep `state.key` constant and derive
each step's batch key with `jax.random.fold_in(state.key, state.step)`.

After class (`TrainLoopStretchTest`): implement `make_accum_train_step` to scan
over `n_micro` micro-batches, average their gradients, and apply one Optax
update.

## 3.4 · Evaluation, overfit-one-batch and top-k sampling

Core (`EvalAndSampleTest`): implement `evaluate`, `sample_next_token` and
`generate`. Check that initial loss sits near `ln(V)`, `generate` runs inside a
fixed-size buffer via `jax.lax.scan` (no per-token recompilation), `top_k=1`
matches greedy `temperature=0.0`, and lower temperature lowers empirical output
entropy.

After class (`EvalAndSampleStretchTest`): implement `overfit_single_batch_check`
to verify a tiny model can memorize one fixed batch from `~ln(V)` down to below
`0.1`.
