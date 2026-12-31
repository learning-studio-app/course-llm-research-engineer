# Lecture 9 · Hardware roofline, XLA fusion and MFU lab

Model an accelerator as peak FLOP/s plus HBM bandwidth, place every operation of
a modern Transformer block on the roofline, inspect compiled XLA executables,
and report MFU alongside HFU. A CPU is enough; all tests use tiny tensors or
analytic shapes.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. The
[tests](lab_test.py) default to [the reference](solutions.py). **Set
`LAB_STARTER=1` to check your own code**; unfinished exercises raise
`NotImplementedError`. Start with `HardwareSpecTest`, then `BlockRooflineTest`,
`XlaProfileTest` and `MfuTest`. The after-class functions live in
`BlockRooflineStretchTest`, `XlaProfileStretchTest` and `MfuStretchTest`, so the
core classes pass before you start stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::HardwareSpecTest
LAB_STARTER=1 python -m pytest lab_test.py::BlockRooflineStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 9.1 · Accelerator specs, tile padding and wave quantization

Core (`HardwareSpecTest`): implement `ridge_point_flops_per_byte`,
`padded_gemm_efficiency`, `tpu_padded_shape` and `gpu_wave_efficiency` using the
provided `HardwareSpec`, `H100_SXM` and `TPU_V5P` constants. Notice how adding a
single element past 128 (`129 × 129 × 129`) drops aligned efficiency to 0.128,
and launching 136 blocks on 132 SMs drops wave efficiency to 0.515.

## 9.2 · Per-op roofline analyzer for a Transformer block

Core (`BlockRooflineTest`): implement `critical_batch_tokens`,
`attention_score_intensity`, `elementwise_intensity` and
`block_roofline_report` (nine rows: `qkv_proj`, `attn_scores`, `attn_softmax`,
`attn_value`, `out_proj`, `mlp_gate_up`, `mlp_act`, `mlp_down`, `rmsnorm_pair`).
Check that at `L = 4096, d_h = 128` on H100 SXM, `attn_scores` sits near 120.47
FLOPs/byte (memory-bound) while `mlp_gate_up` is compute-bound.

After class (`BlockRooflineStretchTest`): implement `gqa_kv_proj_intensity` for
the narrower `wk` / `wv` projections of grouped-query attention.

## 9.3 · HLO cost extraction and honest benchmarking

Core (`XlaProfileTest`): implement `count_hlo_fusions`, `compile_stats`,
`benchmark_median_s` and `compare_eager_vs_fused`. Always call
`jax.block_until_ready` on every warmup and timed iteration so async dispatch
does not hide execution time. Guard `cost_analysis()` (dict, list or `None`) and
`memory_analysis()` (may be `None` on some backends).

After class (`XlaProfileStretchTest`): implement `check_no_recompile` to verify
that repeated calls with identical shapes and dtypes trace only once.

## 9.4 · MFU, HFU and roofline gap decomposition

Core (`MfuTest`): implement `model_step_flops`, `compute_mfu`, `compute_hfu` and
`decompose_step_gap`. Compare MFU (`6ND` plus optional attention) with HFU when
full activation checkpointing adds `model_flops / 3` recomputed FLOPs.

After class (`MfuStretchTest`): implement `format_roofline_markdown` to render
the per-op rows and step-gap buckets as Markdown tables.
