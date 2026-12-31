# Lecture 21 · High-throughput inference I lab

Training builds the weights; serving determines whether anyone can afford to run
them. In this lab you build a static-shape KV cache and decode roofline, a paged
KV block allocator with copy-on-write attention, an iteration-level
continuous-batching scheduler with chunked prefill, and an inference
partitioning analyzer (plus 5D KV-cache sharding on an 8-device virtual CPU
mesh).

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py). **Set `LAB_STARTER=1` to check your own code**;
unfinished exercises raise `NotImplementedError`. Start with `KvCacheTest`, then
try `PagedAttentionTest`, `ContinuousBatcherTest` and `PartitioningTest`. Those
four core classes cover the in-class functions only. The after-class functions
have their own classes — `KvCacheStretchTest`, `PagedAttentionStretchTest`,
`ContinuousBatcherStretchTest` and `PartitioningStretchTest` — so each core
class can pass before you start the stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::KvCacheTest
LAB_STARTER=1 python -m pytest lab_test.py::KvCacheStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

`lab_test.py` sets `XLA_FLAGS=--xla_force_host_platform_device_count=8` before
importing JAX so `PartitioningTest` can shard a 5D `KVCache` across 8 virtual
CPU devices. If your shell already exports `XLA_FLAGS`, keep that flag in it.

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 21.1 · Static-shape KV cache and inference roofline

Core (`KvCacheTest`): implement `kv_cache_bytes`, `init_kv_cache`,
`update_kv_cache`, `cached_forward_step` and `decode_step_roofline`. The starter
provides `ModelConfig`, `KVCache`, `rms_norm`, `rope_cos_sin`,
`apply_rope_half_split`, `init_model_params` and `uncached_forward` so you can
compare cached prefill and decode against the uncached forward pass.

Rotate `Q` and `K` at absolute positions `cache.pos + jnp.arange(step_len)`
*before* writing into the cache, and store `V` without RoPE. Write with
`jax.lax.dynamic_update_slice` without mutating shapes or advancing `cache.pos`
inside `update_kv_cache`; advance `cache.pos` once at the end of
`cached_forward_step`.

After class (`KvCacheStretchTest`): implement
`prefill_then_decode_trace_count` to verify that a jitted `cached_forward_step`
retraces once for prefill and once for decode regardless of how many tokens are
decoded.

## 21.2 · Paged KV block table and copy-on-write attention

Core (`PagedAttentionTest`): implement `BlockAllocator`, `append_slot`,
`fork_sequence_cow`, `paged_attention_step` and `internal_fragmentation_ratio`.
Trace a 20-token sequence forked with `block_size = 16`: appending one token to
the child leaves block 0 shared (`ref_count = 2`) and allocates a private copy
of block 1 for the child.

After class (`PagedAttentionStretchTest`): implement `prefix_hash_reuse` to
reuse full cached prefix blocks by chained SHA-256 content hashes.

## 21.3 · Iteration-level continuous-batching scheduler

Core (`ContinuousBatcherTest`): implement `RequestState`, `ContinuousBatcher`,
`schedule_step` and `simulate_workload`. Reclaim finished requests first, charge
1 token of `token_budget` per active decode, and spend leftover budget on
in-progress prefills and newly admitted prompt chunks. Under memory exhaustion,
preempt the most recently admitted running request (LIFO), free its blocks,
merge its decoded tokens into its prompt for recomputation, and push it to the
front of `waiting`.

After class (`ContinuousBatcherStretchTest`): implement
`compare_swap_vs_recompute` to compare host round-trip swap time against
prefill recompute time.

## 21.4 · Inference partitioning and Pareto latency/cost analyzer

Core (`PartitioningTest`): implement `allreduce_time_s`, `layout_1d_ws_decode`,
`layout_2d_ws_decode` and `pareto_frontier`. Check zero communication at
`tp = 1`, doubled aggregate KV bytes at `tp = 16` versus `tp = 8` when
`n_kv = 8`, OOM rejection when `weights_per_chip + kv_per_chip > hw.hbm_bytes`,
and non-dominated sorting on `(itl_s, chip_sec_per_tok)`. `PartitioningTest` also
places a 5D `KVCache` onto a `(dp, tp)` mesh with the provided
`serving_shardings` helper.

After class (`PartitioningStretchTest`): implement `recommend_dp_tp_grid` to
pick the lowest-cost feasible `(dp, tp)` 1D weight-stationary grid within a
latency SLO.
