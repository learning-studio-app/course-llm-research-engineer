# Lecture 11 · Pallas custom kernels lab

Drop below XLA using Pallas (`from jax import pallas as pl`, with fallback to
`jax.experimental.pallas`). Every exercise defaults to `interpret=True`, which
evaluates `pl.pallas_call` with portable JAX operations so every kernel runs and
passes on a plain CPU before you ever benchmark on a TPU.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Import Pallas
as `from jax import pallas as pl` (or fall back to `jax.experimental.pallas` on
older JAX releases). The [tests](lab_test.py) default to
[the reference](solutions.py). **Set `LAB_STARTER=1` to check your own code**;
unfinished exercises raise `NotImplementedError`. Start with
`PallasBasicsTest`, then `PallasMatmulTest`, `PallasFlashForwardTest` and
`PallasAutodiffTest`. After-class functions live in `PallasMatmulStretchTest`,
`PallasFlashForwardStretchTest` and `PallasAutodiffStretchTest`.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::PallasBasicsTest
LAB_STARTER=1 python -m pytest lab_test.py::PallasMatmulStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 11.1 · First Pallas kernels with `interpret=True`

Core (`PallasBasicsTest`): implement `add_vectors_pallas`, `fused_swiglu_pallas`
and `rmsnorm_pallas`. Remember that `index_map` returns **block indices** (not
element offsets) and that kernel bodies return `None`, writing exclusively into
output `Ref`s via `o_ref[...] = ...`.

## 11.2 · Blocked matmul and scratchpad sizing

Core (`PallasMatmulTest`): implement `matmul_pallas` on a 3D grid
`(M // bm, N // bn, K // bk)` with an output `BlockSpec` independent of `k` and
`@pl.when(pl.program_id(2) == 0)` zero-initialization, plus
`matmul_scratchpad_bytes` and `tile_pipeline_compute_bound`.

After class (`PallasMatmulStretchTest`): implement `choose_best_matmul_tile` to
pick the largest-volume tile fitting a given scratchpad budget.

## 11.3 · Pallas FlashAttention forward kernel

Core (`PallasFlashForwardTest`): implement `flash_pallas_fwd_head` and
`flash_pallas_fwd`. Keep `m` and `l` as `(block_q, 1)` columns with
`keepdims=True`, store running state in `j`-invariant `float32` output buffers
for portability under `interpret=True`, and skip strictly upper causal blocks
with `@pl.when`.

After class (`PallasFlashForwardStretchTest`): implement `flash_pallas_fwd_gqa`
for grouped-query attention without duplicating `K` or `V`.

## 11.4 · Wiring `jax.custom_vjp` and roofline checks

Core (`PallasAutodiffTest`): implement `flash_pallas_attention` by wrapping
`flash_pallas_fwd` and the provided Lecture 10 `flash_bwd_head` helper in
`@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7))`, then
implement `flash_kernel_tflops` and `check_tpu_tile_alignment`.

After class (`PallasAutodiffStretchTest`): implement `benchmark_flash_vs_pallas`
using `jax.block_until_ready`.
