# Lecture 12 · Activation checkpointing, mixed precision and FP8 lab

Trade compute for memory with `jax.checkpoint` inside `jax.lax.scan`, accumulate
microbatch gradients in `float32`, run `bfloat16` compute over `float32` master
weights and Optax optimizer state, and compare per-tensor against block-wise
`float8_e4m3fn` scaling. A CPU is enough.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. The
[tests](lab_test.py) default to [the reference](solutions.py). **Set
`LAB_STARTER=1` to check your own code**; unfinished exercises raise
`NotImplementedError`. Start with `RematPolicyTest`, then `GradAccumTest`,
`MixedPrecisionTest` and `Fp8BlockScaleTest`. After-class functions live in
`RematPolicyStretchTest` and `Fp8BlockScaleStretchTest`.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::RematPolicyTest
LAB_STARTER=1 python -m pytest lab_test.py::RematPolicyStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 12.1 · Remat policies inside `lax.scan`

Core (`RematPolicyTest`): implement `get_remat_policy`, `run_scanned_stack`
(wrapping `layer_fn` **inside** `jax.lax.scan`, never outside) and
`measure_grad_temp_bytes`.

After class (`RematPolicyStretchTest`): implement `nested_sqrt_scan` for a
two-level checkpointed scan over `sqrt(L)` layer blocks.

## 12.2 · Microbatch gradient accumulation and memory planner

Core (`GradAccumTest`): implement `accumulate_grads` (accumulating in `float32`
inside `jax.lax.scan`), `estimate_activation_bytes` and
`plan_microbatch_config`. Check that a 7B model returns `None` on an 80 GB
budget because its `16 * N = 112 GB` static state exceeds one chip.

## 12.3 · Mixed-precision `train_step`, `bf16` swamping and `fp32` guards

Core (`MixedPrecisionTest`): implement `bf16_min_nonzero_step`,
`safe_rmsnorm_f32`, `safe_cross_entropy_f32`, `make_mixed_precision_step`
(closing over `forward_fn`, `optimizer` and `cfg` so only array pytrees cross
the `jax.jit` boundary) and `stochastic_round_bf16`.

## 12.4 · Block-wise FP8 scaling and Pareto audit

Core (`Fp8BlockScaleTest`): implement `quantize_fp8_e4m3_blocks`,
`dequantize_fp8_e4m3_blocks` and `compare_fp8_scaling_error` using
`jnp.float8_e4m3fn` (max finite 448). Test with `x[0, 0] = 1e6` vs `100.0` and
`exclude_block=(0, 0)` on a `1024 × 1024` matrix.

After class (`Fp8BlockScaleStretchTest`): implement `memory_time_pareto_report`
to render a Markdown table flagging Pareto-optimal configurations.
