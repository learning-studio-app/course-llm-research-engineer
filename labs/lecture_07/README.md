# Lecture 7 · The modern block: RMSNorm, RoPE, SwiGLU and GQA

Upgrade the vanilla decoder block to the modern frontier open-weight design:
`float32`-safe pre-norm RMSNorm and QK-Norm, rotary position embeddings (both
half-split and interleaved), SwiGLU with parameter-parity `(8/3) * d_model`
sizing and fused-GEMM form, and zero-copy grouped-query attention wired into
the frozen `ModelConfig` v2 block. A CPU is enough.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py). **Set `LAB_STARTER=1` to check your own code**;
unfinished exercises raise `NotImplementedError`. Start with `RmsNormTest`, then
try `RopeTest`, `SwiGluTest` and `GqaBlockTest`. Those four core classes cover
the main functions only. The after-class stretch functions have their own
classes — `RmsNormStretchTest`, `RopeStretchTest`, `SwiGluStretchTest` and
`GqaBlockStretchTest` — so a core class can pass before you start the stretch
work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::RmsNormTest
LAB_STARTER=1 python -m pytest lab_test.py::RopeTest
LAB_STARTER=1 python -m pytest lab_test.py::SwiGluTest
LAB_STARTER=1 python -m pytest lab_test.py::GqaBlockTest
LAB_STARTER=1 python -m pytest lab_test.py
```

Stretch classes run the same way:

```shell
LAB_STARTER=1 python -m pytest lab_test.py::RmsNormStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::RopeStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::SwiGluStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::GqaBlockStretchTest
```

## 7.1 · `float32`-safe RMSNorm and QK-Norm

Core (`RmsNormTest`): implement `rms_norm`, `apply_qk_norm` and
`pre_norm_residual`. Square and average in `float32` using `jax.lax.rsqrt`,
cast the normalized activation back to `x.dtype`, then multiply by `gamma`.
Verify positive-scaling invariance, finite gradient at zero (`1 / sqrt(eps)`),
and `bfloat16` dtype preservation.

After class (`RmsNormStretchTest`): implement `sandwich_norm_residual` adding a
post-sublayer RMSNorm inside the residual branch (not on the skip path).

## 7.2 · RoPE frequencies, rotation and relative-offset invariance

Core (`RopeTest`): implement `rope_cos_sin`, `apply_rope_half_split` and
`apply_rope_interleaved`. Compute angles in `float32`, support both `(L,)` and
`(B, L)` position tensors, reject odd `head_dim` with `ValueError`, and verify
norm preservation, relative-offset invariance, and permutation equivalence
between the two pairing conventions.

After class (`RopeStretchTest`): implement `rope_long_range_decay_probe` to
compare `dot(R_m q, R_n k)` across offsets for `base = 10_000` vs `500_000`.

## 7.3 · SwiGLU MLP and parameter-parity sizing

Core (`SwiGluTest`): implement `swiglu_hidden_dim` (exact integer arithmetic:
`768 -> 2048`, `4096 -> 11008`, `384` with `multiple_of=128 -> 1024`),
`swiglu_mlp` and `swiglu_mlp_fused` (single concatenated `W_gate_up` matmul,
matching `swiglu_mlp` in both output and gradient).

After class (`SwiGluStretchTest`): implement `mlp_param_and_flop_report`.

## 7.4 · Grouped-query attention and the v2 block

Core (`GqaBlockTest`): implement `gqa_attention` (reshaping `Q` to
`(B, n_kv, g, L, d_h)` and broadcasting `K, V` with `einsum`, no `jnp.repeat`),
`kv_cache_bytes` (exact Python `int`), `modern_block_params` and
`modern_block_forward` using the provided frozen `ModelConfig` dataclass.

After class (`GqaBlockStretchTest`): implement `iso_param_d_ff_for_gqa` and
`run_ablation_ladder`.
