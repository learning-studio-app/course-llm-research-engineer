# Project 4 · Many devices

**When:** after Lecture 16. **Time:** about 7 hours. **Needs:** a laptop CPU
and Labs 13–16. No GPU.

You keep the model of Project 2 and change nothing in it. You change only how it
is trained: which device holds which array, what the devices send each other,
and how a run survives a crash. Everything runs on 8 virtual CPU devices.

The rule for the whole project: **a layout must not change the answer.** Every
strategy has to reach the same loss and the same weights as one device.

Four strategies:

- `dp`: data parallel. Every device has all the weights and part of the batch.
- `fsdp`: the weights and the Adam moments are split too, over the same `data`
  axis.
- `tp`: tensor parallel. Heads and MLP width are split over a `model` axis.
- `fsdp_tp`: both, on a 2D mesh such as 4 × 2.

## Before you start

Copy this folder into your own workspace, then from your copy:

```shell
python -m pip install -r requirements.txt
LAB_STARTER=1 python -m pytest lab_test.py::MeshRulesTest
```

Work in [exercises.py](exercises.py). The [tests](lab_test.py) check the
[reference](solutions.py) unless `LAB_STARTER=1` is set. Try each part before
you open the reference.

The first half of the starter is Project 2's solution, unchanged. Your work is
below the line that says "Project 4".

JAX shows one CPU device by default. `lab_test.py` and `run.py` set
`XLA_FLAGS=--xla_force_host_platform_device_count=8` before they import jax.
Do the same in your own scripts and notebooks.

Also provided: `project_config` (Project 2's modern model with 8 query heads, 4
key-value heads and a width that divides evenly), `sample_batch` (the batches
of `fit`), `local_bytes` and `SimulatedCrash`.

## Part 1 · A mesh and one table of axes (1 hour 30, `MeshRulesTest`)

Write `make_mesh`, `logical_axes`, `axis_rules`, `logical_to_partition_spec`,
`param_specs`, `state_shardings` and `state_bytes_per_device`.

- Name every dimension of every parameter once. A strategy is then only a small
  dict from logical names to mesh axes. Lab 16 has the same idea.
- The stacked `layers` axis is never split.
- The Adam moments must be split like their parameters. Look at the paths in
  `jax.tree_util.tree_leaves_with_path(opt_state)`.
- Four key-value heads cannot be split over 8 devices. Refuse it.

**Write down before you run:** how many MB of state does one device hold under
each of the four strategies, for 100,000 parameters on 8 devices?

## Part 2 · Let the compiler do it (1 hour 15, `ShardedFitTest`)

Write `make_sharded_step` and `sharded_fit`. This is GSPMD: you pass
`in_shardings` and `out_shardings` to `jax.jit`, and XLA adds the collectives.

- Use the same step as `fit`, and the same batches.
- The test compares losses and every weight matrix with one device, to a
  relative 1e-5.

## Part 3 · Do it by hand and count (1 hour 30, `CollectivesTest`)

Write `count_collectives`, `make_shard_map_swiglu` and
`make_shard_map_dp_grads`.

- The tensor-parallel SwiGLU needs one `psum`.
- For data parallelism, flatten loss and gradients into one vector and call
  `pmean` once. Then there is exactly one all-reduce.
- There is a trap. Inside `shard_map`, `jax.grad` with respect to replicated
  parameters adds up the gradients for you, with a hidden `psum`. Your `pmean`
  then averages 8 equal sums, and the gradient is 8 times too large. The loss is
  still right, so only a gradient test finds it. Read about
  `jax.lax.pcast(..., to='varying')`.

**Write down before you run:** how many all-reduces will the gradient of the
`shard_map` SwiGLU have? Why?

## Part 4 · Checkpoints without a mesh (1 hour 15, `CheckpointTest`)

Write `save_checkpoint`, `restore_checkpoint` and `train_with_checkpoints` with
Orbax.

- Give Orbax an abstract target whose leaves carry the new shardings. The
  checkpoint then loads straight into another layout.
- Save the random key as `jax.random.key_data` and wrap it again on load.
- Orbax wants an absolute path.
- The crash test fails after step 13 of 20. Steps 11 to 13 must be redone, and
  the run finishes on a different mesh.

## Part 5 · What it costs (45 minutes, `CostTest`)

Write `predicted_comm_bytes` and `mfu_report`. The docstring gives the
collective sizes. They describe a good hand-written implementation, not what
the compiler happens to do.

**Write down before you run:** rank the four strategies by bytes sent per step,
for the small model of `run.py`. Which is cheapest?

## Part 6 · Run and report (45 minutes)

```shell
python run.py
```

Inside the course folder the default text is the bundled `nanolm/corpus.txt`.
Elsewhere, add `--text`. The run trains one device and then the four strategies,
crashes and resumes a run, and then trains a larger model. It writes
`out/results.json` and a checkpoint of the large model.

**Virtual devices share one CPU.** They show that a layout is correct and what
each device stores and sends. They cannot show a speedup. Do not read the
seconds as one.

For the large run on more data:

```shell
python run.py --text book.txt --big-steps 600
```

`--big-d-model`, `--big-layers` and `--big-strategy` change the large model.
`--big-steps 0` skips it.

### On real GPUs or TPUs

```shell
python run.py --real-devices
```

This does not create virtual devices. It builds the meshes from the devices JAX
finds and needs a jax build for your accelerator. It covers one host only: for
several hosts you would have to call `jax.distributed.initialize()` first. **We
have not tested this path on any accelerator.** Pass `--peak-flops` with your
chip's rated number, because the measured default is only a small matrix
product.

### What the reference measured

Bundled text (5406 training tokens), 111,712 parameters, 200 steps, batch 16,
8 virtual devices on a shared 4-core cloud CPU that was busy (load about 10).
The whole run took 454 seconds. An idle machine should be much faster.

Baselines in bits per byte: uniform 5.61, unigram 4.05, bigram 3.25. One device
ended at 3.629. The model is still short of the bigram after 200 steps. This
project is about the layout, not the score.

All four strategies also ended at 3.629. Largest relative difference from one
device, over losses and over weight matrices:

- `dp` (mesh 8): losses 2e-7, weights 1.7e-5.
- `fsdp` (mesh 8): losses 2e-7, weights 7e-6.
- `tp` (mesh 4): losses 1e-7, weights 1.3e-5.
- `fsdp_tp` (mesh 4 × 2): losses 2e-7, weights 9e-6.

Floating-point sums in a different order are not bit for bit equal, and the
small differences grow with the number of steps. `run.py` calls it a match
below 1e-5 for losses and 1e-4 for weights.

Per device: state held, predicted bytes sent per step, and collectives in the
compiled step.

- `dp`: 1.341 MB, sends 0.78 MB. 2 all-reduce.
- `fsdp`: 0.171 MB, sends 1.17 MB. 12 all-reduce, 15 all-gather, 5 all-to-all.
- `tp`: 0.511 MB, sends 3.15 MB. 5 all-reduce.
- `fsdp_tp`: 0.200 MB, sends 1.11 MB. 18 all-reduce, 19 all-gather, 3
  all-to-all.

Read these three lessons from the list:

- `dp` sends the least here. The model is so small that its weights are cheaper
  to move than the activations that `tp` moves.
- The compiled `fsdp` step is not the textbook one. There is no reduce-scatter.
  The compiler chose its own mix, and on another backend or version it may
  choose differently. That is why the tests check only which kinds appear.
- A scan body is counted once, so these counts do not grow with the layers.

**Crash and resume:** an `fsdp` run crashed after step 126, restarted from step
100 under `tp`, and ended 7e-6 away from one device.

**MFU and goodput**, `tp` run: 87 ms per step, MFU 7.3%, goodput 31%. Goodput
is low because the crash run is short: compiling, evaluation, saving and 26
redone steps are a large share of it. The peak here is a measured matrix
product on the busy host, divided by 8. Treat both numbers as an exercise, not
as a property of the code.

**The large model:** d_model 128, 4 layers, 776,960 parameters, `fsdp_tp`, 100
steps. One device would hold 9.32 MB of state; each of the 8 holds 1.24 MB. It
is predicted to send 5.77 MB per step. Validation went from 3.786 bits per byte
at step 50 to 3.383 at step 100. The sample is still noise.

We have not run a larger text, so we do not know what more data gives here.

## Your report

One page, `report.md`:

1. Your three predictions and the measured values.
2. For each strategy: mesh, gap to one device, MB per device, predicted MB
   sent, compiled collectives.
3. One place where the compiled program differs from your formula. Find it in
   the HLO text and say what is sent.
4. At which model size, with the same batch, would `fsdp` or `tp` become worth
   its extra bytes? Use your two functions from Parts 1 and 5.
5. Your crash-and-resume result, and your MFU and goodput with the peak you
   used.
6. One sentence on what virtual devices cannot tell you.

## Done when

- `LAB_STARTER=1 python -m pytest lab_test.py` passes.
- `python run.py` shows all four strategies matching one device.
- `report.md` has all six items, and every number comes from a run you made.

**Going further:** add `jax.remat` to the scan body and see how the large model's
memory changes, using `compiled.memory_analysis()` from Lab 16. Or write the
FSDP step with `shard_map` and `jax.lax.psum_scatter`, and count its
reduce-scatter.
