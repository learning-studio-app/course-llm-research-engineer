# Lecture 6 · Optimizers: SGD, AdamW, Shampoo, SOAP and Muon

Implement the optimizer ladder as pure `(init, update)` pytree gradient
transformations: SGD with momentum, AdamW matching Optax step for step under an
explicit key mask, Kronecker-factored Shampoo-lite and SOAP, Newton–Schulz
orthogonalization for Muon, and a hybrid Muon + AdamW partition with a
Warmup–Stable–Decay (WSD) schedule. A CPU is enough.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py). **Set `LAB_STARTER=1` to check your own code**;
unfinished exercises raise `NotImplementedError`. Start with `AdamWTest`, then
try `ShampooSoapTest`, `MuonTest` and `HybridOptimTest`. Those four core classes
cover the main functions only. The after-class stretch functions have their own
classes — `AdamWStretchTest`, `ShampooSoapStretchTest`, `MuonStretchTest` and
`HybridOptimStretchTest` — so a core class can pass before you start the stretch
work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::AdamWTest
LAB_STARTER=1 python -m pytest lab_test.py::ShampooSoapTest
LAB_STARTER=1 python -m pytest lab_test.py::MuonTest
LAB_STARTER=1 python -m pytest lab_test.py::HybridOptimTest
LAB_STARTER=1 python -m pytest lab_test.py
```

Stretch classes run the same way:

```shell
LAB_STARTER=1 python -m pytest lab_test.py::AdamWStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::ShampooSoapStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::MuonStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::HybridOptimStretchTest
```

## 6.1 · SGD-momentum and AdamW matching Optax

Core (`AdamWTest`): implement `sgd_momentum`, `adamw`, `chain_transforms` and
`apply_updates` using the provided `Transform`, `MATRIX_KEYS` and `decay_mask`.
Keep `m` and `v` in `float32`, evaluate callable schedules on the pre-increment
`count`, bias-correct with `count + 1`, and apply decoupled weight decay only on
masked leaves so stacked 2D norm gains stay undecayed.

After class (`AdamWStretchTest`): implement `compare_l2_vs_decoupled_decay` on
an anisotropic 2-parameter problem to contrast AdamW with Adam + coupled L2.

## 6.2 · Shampoo-lite and SOAP eigenbasis rotation

Core (`ShampooSoapTest`): implement `matrix_inv_fourth_root`, `shampoo_2d`
(updating `L` and `R` first, refreshing cached roots periodically with
`jax.lax.cond`) and `soap_2d` (running bias-corrected Adam inside the rotated
eigenbasis `Q_L, Q_R`, reducing to Adam when `update_freq <= 0`).

After class (`ShampooSoapStretchTest`): implement `shampoo_state_bytes`.

## 6.3 · Newton–Schulz orthogonalization and Muon

Core (`MuonTest`): implement `exact_polar_factor`, `newton_schulz_5` (quintic
coefficients `(3.4445, -4.7750, 2.0315)` with transpose-when-tall) and `muon_2d`
(single `float32` momentum buffer, per-layer `jax.vmap` over stacked
`(L, d_in, d_out)` leaves, and `sqrt(max(1, d_out / d_in))` aspect scaling for
`(d_in, d_out)` weights).

After class (`MuonStretchTest`): implement `cubic_vs_quintic_spectrum`.

## 6.4 · Hybrid optimizer partitioning and fair benchmark

Core (`HybridOptimTest`): implement `partition_param_labels` (routing by
`MATRIX_KEYS`, never by `leaf.ndim`), `wsd_schedule` and
`make_hybrid_muon_adamw` (wrapping Muon and AdamW with `optax.multi_transform`).

After class (`HybridOptimStretchTest`): implement `benchmark_optimizers` to
report losses, elapsed seconds and optimizer-state bytes for AdamW,
Shampoo-lite and hybrid Muon + AdamW.
