# Lecture 22 · High-throughput inference II lab

When decode is memory-bandwidth-bound below `B_crit`, two orthogonal levers cut
per-token latency: **speculative decoding** emits more tokens per target weight
read without altering the output distribution, and **quantization** shrinks the
bytes moved per weight (and optionally KV entry). In this lab you implement
modified rejection sampling, a static-shape JAX speculative loop with
conditional draft catch-up (`lax.cond`) and a pooled χ² parity test, group-wise
INT8/INT4 symmetric quantization over `[in_dim, out_dim]` matrices with STE, and
a joint quality–latency–memory recommender.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py). **Set `LAB_STARTER=1` to check your own code**;
unfinished exercises raise `NotImplementedError`. Start with
`SpeculativeMathTest`, then try `SpeculativeLoopTest`, `QuantizationTest` and
`ServingParetoTest`. The after-class functions live in
`SpeculativeMathStretchTest`, `SpeculativeLoopStretchTest`,
`QuantizationStretchTest` and `ServingParetoStretchTest`.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::SpeculativeMathTest
LAB_STARTER=1 python -m pytest lab_test.py::SpeculativeMathStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 22.1 · Accept/resample rule and speedup analytics

Core (`SpeculativeMathTest`): implement `residual_distribution`,
`verify_draft_tokens`, `expected_tokens_per_step`, `speculative_speedup` and
`optimal_gamma`. Use strict `<` on uniform draws in `[0, 1)` and reject
impossible proposals with `q == 0` so zero-target tokens are never accepted,
even when `u == 0`. Handle `p == q` safely with no NaNs.

After class (`SpeculativeMathStretchTest`): implement
`verify_marginal_exactness` to verify `min(p, q) + (1 - α) * p' == p` directly.

## 22.2 · Speculative decoding loop with KV rollback and parity test

Core (`SpeculativeLoopTest`): implement `speculative_round`,
`speculative_generate` and `chi_squared_parity_test`. Inside
`speculative_round`, draft `gamma` tokens with `jax.lax.scan`, verify
`[last_tok, *drafts]` in one target call, and use `jax.lax.cond` to run one
extra draft step **only** when `n_accepted == gamma` so the final accepted
draft enters the draft KV cache. Rewind both cursors to `pos + 1 + n_accepted`
and leave the correction or bonus token unconsumed.

In `chi_squared_parity_test`, reject any observation in a zero-probability bin
with `ValueError`, omit remaining zero-probability bins, pool positive bins with
`E_i < 5` before inspecting counts (merging into the largest remaining bin,
lowest index on ties, if the pooled expectation stays below 5), and raise
`ValueError` if fewer than two usable pooled bins remain.

After class (`SpeculativeLoopStretchTest`): implement
`ngram_prompt_lookup_drafter` for draft-model-free span lookup.

## 22.3 · Symmetric and group-wise INT8/INT4 quantization and STE

Core (`QuantizationTest`): implement `quantize_symmetric`,
`dequantize_symmetric`, `fake_quant_ste`, `quantize_linear_pytree` and
`effective_bits_per_weight`. Group rows of `[in_dim, out_dim]` along axis 0 so
scales have shape `[in_dim // g, out_dim]` in float32 and `q` is stored unpacked
in `jnp.int8` within `[-q_max, q_max]`. Clamp scales to `>= 1e-8` so all-zero
groups stay finite. In `quantize_linear_pytree`, match projection matrices by
key path (`PROJECTION_KEYS`), leaving embeddings, output head, biases and norm
gains untouched.

After class (`QuantizationStretchTest`): implement `smoothquant_scale` to
migrate activation scale into weights without changing `X @ W`.

## 22.4 · Quality–latency–memory Pareto table and recommender

Core (`ServingParetoTest`): implement `quantized_decode_step`,
`joint_spec_quant_metrics` and `recommend_config`. Account for expected draft
catch-up cost `(gamma + alpha**gamma) * draft_itl_s` when `gamma > 0`, and check
that W4A16 lowers `B_crit` by ~4× (~74 on H100 ignoring metadata) while FP8 keeps
`B_crit` near ~295 at 2× peak FLOP/s.

After class (`ServingParetoStretchTest`): implement
`sensitivity_per_layer_table` to rank layers by relative output Frobenius error.
