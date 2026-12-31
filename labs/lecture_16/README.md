# Lecture 16 · Production JAX stacks, Orbax checkpointing and profiling lab

A production training job wraps the exact pure update and sharding logic of
Lectures 13–15 in configuration rules, ahead-of-time compilation audits,
deterministic input replay, crash-safe checkpointing, and performance
diagnostics. All tests run on eight virtual CPU devices using real
`orbax.checkpoint` saves and restores inside temporary directories.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp` and
`import orbax.checkpoint as ocp`. The [tests](lab_test.py) default to
[the reference](solutions.py) and configure
`XLA_FLAGS=--xla_force_host_platform_device_count=8` before importing JAX.
**Set `LAB_STARTER=1` to check your own code**; unfinished exercises raise
`NotImplementedError`. Start with `LogicalAxesTest`, then `ConfigCompileTest`,
`CheckpointResumeTest` and `ProfileReportTest`. Those four core classes cover
the in-class functions only. The after-class functions have their own classes,
`ConfigCompileStretchTest`, `CheckpointResumeStretchTest` and
`ProfileReportStretchTest`, so a core class can pass before you start the
stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::LogicalAxesTest
LAB_STARTER=1 python -m pytest lab_test.py::CheckpointResumeStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 16.1 · Logical-to-mesh axis rules and hybrid config mapping

Core (`LogicalAxesTest`): implement `logical_to_partition_spec`,
`plan_to_hybrid_flags` and `validate_axis_mapping`. Resolve logical names
left-to-right so `('embed', 'embed')` mapped to a four-way `'fsdp'` yields
`P('fsdp', None)` with no duplicate mesh axis. Map `(2, 8, 4, 2, 1)` onto
16-chip slices as `ici_fsdp = 4, dcn_fsdp = 2`.

## 16.2 · Abstract-shape compilation and sharding audit

Core (`ConfigCompileTest`): implement `derive_param_shardings`,
`make_configured_step` and `audit_compiled_step`. Derive shardings from
`jax.eval_shape` without allocating weights, reject nondivisible axes before
compilation, and inspect compiled HLO collectives, memory statistics and output
shardings.

After class (`ConfigCompileStretchTest`): implement `verify_equiv_to_nanolm` to
confirm two training steps match the unsharded reference across `(1, 8, 1)`
FSDP, `(2, 4, 1)` HSDP, and `(1, 2, 4)` FSDP+TP meshes.

## 16.3 · Crash-safe checkpoint recovery and Orbax async round trip

Core (`CheckpointResumeTest`): implement `DeterministicDataCursor`,
`atomic_save_checkpoint`, `restore_and_reshard` and `run_with_simulated_crash`.
Verify that a simulated mid-save crash at step 4 leaves step 2 as the latest
committed checkpoint, and that resuming onto a `(2, 4)` mesh matches all input
batches exactly and losses within `1e-6`.

After class (`CheckpointResumeStretchTest`): implement
`orbax_async_save_restore` using `orbax.checkpoint.CheckpointManager` with
`Composite(state=StandardSave(...), data=JsonSave(...))`, verifying both
same-mesh recovery and cross-mesh resharding via target `ShapeDtypeStruct`s.

## 16.4 · Compiled memory audit, MFU and goodput report

Core (`ProfileReportTest`): implement `peak_memory_bytes`, `compute_mfu_hfu`,
`effective_goodput` and `diagnose_step_breakdown`. For 70B parameters,
4,194,304 tokens, 15 s step time and 512 chips at 459 TFLOP/s, check MFU ≈ 0.50
and full-remat HFU ≈ 0.67.

After class (`ProfileReportStretchTest`): implement
`young_daly_checkpoint_interval_s` = `sqrt(2 * mtbf_s * ckpt_stall_s)`.
