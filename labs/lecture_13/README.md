# Lecture 13 · Meshes, collectives, DP and FSDP lab

Scaling past a single accelerator turns a single-device program into a placement
problem. All exercises run on eight virtual CPU devices so you can verify
global shapes, local shard sizes, collective counts, and numerical equivalence
against single-device training without needing a cluster.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py) and configure
`XLA_FLAGS=--xla_force_host_platform_device_count=8` before importing JAX.
**Set `LAB_STARTER=1` to check your own code**; unfinished exercises raise
`NotImplementedError`. Start with `MeshPytreeTest`, then `CollectiveCostTest`,
`DataParallelTest` and `FsdpTest`. Those four core classes cover the in-class
functions only. The after-class functions have their own classes,
`CollectiveCostStretchTest` and `FsdpStretchTest`, so a core class can pass
before you start the stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::MeshPytreeTest
LAB_STARTER=1 python -m pytest lab_test.py::CollectiveCostStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 13.1 · Build a mesh and inspect sharded pytrees

Core (`MeshPytreeTest`): implement `make_device_mesh`, `shard_tree`,
`local_tree_bytes` and `sharded_init`. Request `AxisType.Auto` explicitly in
`jax.make_mesh` so the compiler can choose intermediate layouts. Verify that a
`(64, 128)` BF16 array placed with `P('fsdp', 'tp')` on a `(4, 2)` mesh holds a
`(16, 64)` local shard (2,048 bytes per device versus 16,384 global bytes), and
compare direct `device_put` with compiled `out_shardings` initialization.

## 13.2 · Collective communication cost model and overlap roofline

Core (`CollectiveCostTest`): implement `all_gather_time`, `reduce_scatter_time`,
`all_reduce_time`, `all_to_all_time` and `critical_link_tokens`. Check the
anchor point: 1.6 GB across 8 devices at 400 GB/s with zero latency takes 3.5 ms
for AllGather and 7.0 ms for AllReduce. On H100 NVLink (989 TFLOP/s, 450 GB/s),
the optimistic whole-step balance point is about 1,465 tokens/chip for BF16 DP
and 2,198 tokens/chip for BF16 FSDP.

After class (`CollectiveCostStretchTest`): implement `torus_all_reduce_time` for
multi-axis torus meshes, scaling bandwidth by the number of active axes and hop
latency by the sum of their lengths.

## 13.3 · Data-parallel train step on an 8-device mesh

Core (`DataParallelTest`): implement `make_dp_step` and `count_hlo_collectives`.
Wrap a pure `(state, batch) -> (new_state, metrics)` update with replicated
state (`P()`) and batch-sharded inputs (`P(axis_name, None)`). Confirm that
three FP32 steps on 8 virtual devices match single-device execution within
`1e-5` and inspect the compiled HLO for the gradient reduction.

## 13.4 · FSDP-sharded state and predicted versus observed memory

Core (`FsdpTest`): implement `zero_memory_bytes`, `build_fsdp_shardings` and
`make_fsdp_step`. Compare ZeRO stages 0–3 under the 16-byte mixed-precision
AdamW model, shard the largest divisible non-scan dimension of each weight leaf
(excluding axis 0 of stacked 3D projections and keeping 2D stacked norm/bias
vectors replicated), and confirm that donated-state FSDP steps match
single-device updates within `1e-5`.

After class (`FsdpStretchTest`): implement `build_hsdp_shardings` on a 2D
`('dp', 'fsdp')` mesh so the batch shards across `('dp', 'fsdp')` while weights
and optimizer state shard only along `'fsdp'`.
