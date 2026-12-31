# Lecture 14 · Tensor parallelism, GSPMD and `shard_map` lab

When the per-chip batch can no longer hide FSDP communication, split inside the
matrix multiplications themselves. This lab builds Megatron-style SwiGLU and GQA
tensor parallelism twice: first via automatic partitioning with
`with_sharding_constraint`, then manually via `jax.shard_map` with explicit
collectives, verifying forward and backward parity against a single-device
baseline on eight virtual CPU devices.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py) and configure
`XLA_FLAGS=--xla_force_host_platform_device_count=8` before importing JAX.
**Set `LAB_STARTER=1` to check your own code**; unfinished exercises raise
`NotImplementedError`. Start with `ShardedMatmulTest`, then `TpCostTest`,
`AutoTpTest` and `ShardMapTpTest`. Those four core classes cover the in-class
functions only. The after-class functions have their own classes,
`TpCostStretchTest` and `ShardMapTpStretchTest`, so a core class can pass before
you start the stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::ShardedMatmulTest
LAB_STARTER=1 python -m pytest lab_test.py::ShardMapTpStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 14.1 · Sharded-matmul algebra verifier

Core (`ShardedMatmulTest`): implement `classify_sharded_matmul` and
`verify_matmul_case`. Handle all nine valid 2D pairs over `{None, 'x'}`, taking
care that modern JAX canonicalizes trailing `None`s out of `PartitionSpec`
(`P(None, None) == P()`). Verify numerical agreement within `1e-4` against the
unsharded reference in FP32.

## 14.2 · TP communication cost and maximum profitable TP degree

Core (`TpCostTest`): implement `tp_mlp_roofline`, `max_tp_degree`,
`tp_layer_comm_time` and `residual_activation_bytes`. Check `d_ff = 28672` and
`n_kv_heads = 8`: the largest overlapped power-of-2 TP degree is 8 on 1-axis TPU
v5p (459 TFLOP/s, 100 GB/s) and 2 on H100 over 50 GB/s InfiniBand (989 TFLOP/s,
50 GB/s). Confirm both communication estimates vanish at `tp = 1`.

After class (`TpCostStretchTest`): implement `tp_fsdp_joint_roofline` to combine
intra-layer TP activation traffic with FSDP weight/gradient traffic and report
which resource limits the step.

## 14.3 · Auto-partitioned TP Transformer block

Core (`AutoTpTest`): implement `auto_tp_block_shardings`, `auto_tp_swiglu` and
`auto_tp_gqa` on a `(2, 4)` `('fsdp', 'tp')` mesh. Use
`jax.lax.with_sharding_constraint` for both standard TP and sequence parallelism
(`sequence_parallel=True`), verifying forward outputs and gradients against an
unsharded FP32 baseline within `1e-5`.

## 14.4 · Explicit `shard_map` TP MLP and GQA attention

Core (`ShardMapTpTest`): implement `make_shard_map_swiglu`,
`make_shard_map_sp_swiglu` and `make_shard_map_gqa` on a 1D `'tp'` mesh with
explicit `lax.psum`, `lax.all_gather(..., tiled=True)` and
`lax.psum_scatter(..., tiled=True)`. Confirm forward values and automatic
`jax.grad` gradients match the unsharded reference within `1e-5`.

After class (`ShardMapTpStretchTest`): implement `make_shard_map_2d_swiglu` on a
`(2, 4)` `('fsdp', 'tp')` mesh combining explicit `'fsdp'` weight all-gathers
with `'tp'` `lax.psum`.
