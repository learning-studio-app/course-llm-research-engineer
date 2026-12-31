# Lecture 5 · Training stability: diagnostics, init, clipping and warmup

Instrument activations, gradients and updates in pure JAX, verify fan-in and
residual scaling across depth, eliminate silent numeric bugs, and rescue a
diverging run with global-norm clipping and learning-rate warmup. A CPU is
enough; every test runs on small synthetic tensors.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py). **Set `LAB_STARTER=1` to check your own code**;
unfinished exercises raise `NotImplementedError`. Start with `DiagnosticsTest`,
then try `SignalPropTest`, `ForensicsTest` and `StabilizeTest`. Those four core
classes cover the main functions only. The after-class stretch functions have
their own classes — `DiagnosticsStretchTest`, `SignalPropStretchTest`,
`ForensicsStretchTest` and `StabilizeStretchTest` — so a core class can pass
before you start the stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::DiagnosticsTest
LAB_STARTER=1 python -m pytest lab_test.py::SignalPropTest
LAB_STARTER=1 python -m pytest lab_test.py::ForensicsTest
LAB_STARTER=1 python -m pytest lab_test.py::StabilizeTest
LAB_STARTER=1 python -m pytest lab_test.py
```

Stretch classes run the same way:

```shell
LAB_STARTER=1 python -m pytest lab_test.py::DiagnosticsStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::SignalPropStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::ForensicsStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::StabilizeStretchTest
```

## 5.1 · Pure-JAX stability telemetry

Core (`DiagnosticsTest`): implement `tensor_rms`, `global_l2_norm`,
`update_weight_ratios` and `tree_has_nonfinite`. Always upcast to `float32`
before reductions so `bfloat16` sums of squares never overflow or silently
swamp, and keep `tree_has_nonfinite` free of Python `bool()` so it runs cleanly
under `jax.jit`.

After class (`DiagnosticsStretchTest`): implement `summarize_layer_scan` to
return `min_act_rms`, `mean_act_rms` and `max_act_rms` across scanned layers.

## 5.2 · Variance-preserving init and residual scaling probe

Core (`SignalPropTest`): implement `init_linear` (`'lecun'`, `'xavier'`,
`'kaiming'`, `'fixed'`), `residual_scale` (`1 / sqrt(sublayers_per_block *
n_layers)`), `spectral_norm_power_iter` and `probe_residual_rms`. Over a
32-layer Pre-LN stack with two sublayers per block, unscaled activations climb
to `RMS ≈ sqrt(65) ≈ 8.06`, while `1 / sqrt(2 * L) = 0.125` scaling pins them
near `RMS ≈ sqrt(2) ≈ 1.41`.

After class (`SignalPropStretchTest`): implement `compare_pre_vs_post_ln_grads`
to return the layer-0 gradient norms of a Pre-LN stack and a Post-LN stack.

## 5.3 · Reproduce and diagnose a diverging run

Core (`ForensicsTest`): implement `safe_masked_softmax` (all zeros *and* finite
gradients on fully masked slices), `cross_entropy_with_z_loss`, `softcap_logits`
and `diagnose_run_trace` (checking `'step0_overflow'`, `'lr_too_high'`,
`'bf16_swamping'`, `'logit_drift'` and `'grad_spike'` in order, else
`(-1, 'healthy')`).

After class (`ForensicsStretchTest`): implement `bf16_swamping_demo` to show
how small gradient updates vanish on a `bfloat16` weight while advancing a
`float32` weight on `(w - 2)^2`.

## 5.4 · Global-norm clipping, warmup and the minimal fix

Core (`StabilizeTest`): implement `clip_by_global_norm` (preserving leaf dtypes
and gradient direction), `warmup_cosine_lr` (pure and `jit`-safe, including when
`warmup_steps == 0`) and `stabilized_train_step` (returning `(new_state,
metrics)` with `loss`, `pre_clip_norm`, `was_clipped` and
`median_update_ratio`).

After class (`StabilizeStretchTest`): implement `ablate_minimal_fix` to switch
off each stabilizer in turn and report `diagnose_run_trace` for each variant.
