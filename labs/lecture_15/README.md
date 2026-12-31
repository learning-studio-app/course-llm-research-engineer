# Lecture 15 · Pipeline, context, expert parallelism and 5D planning lab

Complete the distributed-training toolbox with pipeline parallelism (PP),
context parallelism (CP / Ring Attention), and expert parallelism (EP), then
combine all five dense axes `(dp, fsdp, tp, pp, cp)` inside a cost-model
planner. All tests run on eight virtual CPU devices, including exact causal Ring
Attention with `jax.shard_map` and `jax.lax.ppermute`.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py) and configure
`XLA_FLAGS=--xla_force_host_platform_device_count=8` before importing JAX.
**Set `LAB_STARTER=1` to check your own code**; unfinished exercises raise
`NotImplementedError`. Start with `PipelineTest`, then `RingAttentionTest`,
`ExpertParallelTest` and `PlannerTest`. Those four core classes cover the
in-class functions only. The after-class functions have their own classes,
`RingAttentionStretchTest` and `PlannerStretchTest`, so a core class can pass
before you start the stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::PipelineTest
LAB_STARTER=1 python -m pytest lab_test.py::RingAttentionStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 15.1 · Pipeline bubble and activation-memory simulator

Core (`PipelineTest`): implement `pipeline_bubble_ratio`,
`pipeline_bubble_fraction`, `pipeline_peak_microbatches` and `pp_p2p_time`. At
`p = 8, m = 32`, verify `7/39` for 1F1B and `7/135` with `virtual_stages = 4`.
Confirm both bubble and boundary transfer time vanish when `p = 1`.

## 15.2 · Exact causal Ring Attention in `jax.shard_map`

Core (`RingAttentionTest`): implement `online_lse_merge`, `zigzag_reorder`,
`zigzag_restore` and `make_ring_attention`. Guard wholly masked rows before
softmax/log-sum-exp and guard doubly empty rows (`lse = -inf`) before
`logaddexp` so both values and gradients stay finite. Mark the initial `scan`
carry `(acc, lse)` as varying along `'cp'` with `jax.lax.pcast(..., 'cp',
to='varying')`. Compare contiguous and restored zig-zag outputs and Q/K/V
gradients against dense FP32 attention within `1e-5`.

After class (`RingAttentionStretchTest`): implement
`ring_attention_min_seq_per_chip` returning the ideal BF16 overlap bound in
tokens per chip.

## 15.3 · MoE router dispatch, load-balance loss and AllToAll cost

Core (`ExpertParallelTest`): implement `expert_capacity`,
`aux_load_balance_loss`, `routing_skew_stats` and `ep_layer_comm_time`. Confirm
`4,096` tokens, top-2, 64 experts and factor 1.25 yield 160 slots; uniform
routing gives auxiliary loss 1.0; near-one-hot top-1 collapse approaches `E`;
skew is measured before dropping; and `ep = 1` incurs zero network cost.

## 15.4 · 5D parallelism planner

Core (`PlannerTest`): implement `enumerate_5d_plans`,
`estimate_plan_memory_gb`, `estimate_plan_step_time_s` and `choose_best_plan`.
Evaluate three scenarios: 8B on 8×H100 (1 node), 70B on 256×H100 (32 nodes),
and 70B on 256×TPU v5p (1 slice). Reject infeasible budgets with `ValueError`.

After class (`PlannerStretchTest`): implement `choose_best_moe_plan`, adding
expert parallelism `ep` and MoE AllToAll communication cost.
