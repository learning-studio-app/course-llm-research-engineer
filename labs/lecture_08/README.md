# Lecture 8 · Scaling laws, Chinchilla and μP hyperparameter transfer

Fit IsoFLOP parabolas and parametric Chinchilla power laws `L(N, D)`, plan both
compute-optimal (`6 * N * D`) and inference-optimal (`6 * N * D + 2 * N *
D_inf`) budgets, implement the AdamW μP scaling table with
`optax.multi_transform`, and verify width-independent updates with an automated
coordinate check. A CPU is enough.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py). **Set `LAB_STARTER=1` to check your own code**;
unfinished exercises raise `NotImplementedError`. Start with `ScalingFitTest`,
then try `BudgetPlannerTest`, `MupConfigTest` and `CoordCheckTest`. Those four
core classes cover the main functions only. The after-class stretch functions
have their own classes — `ScalingFitStretchTest`, `BudgetPlannerStretchTest`,
`MupConfigStretchTest` and `CoordCheckStretchTest` — so a core class can pass
before you start the stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::ScalingFitTest
LAB_STARTER=1 python -m pytest lab_test.py::BudgetPlannerTest
LAB_STARTER=1 python -m pytest lab_test.py::MupConfigTest
LAB_STARTER=1 python -m pytest lab_test.py::CoordCheckTest
LAB_STARTER=1 python -m pytest lab_test.py
```

Stretch classes run the same way:

```shell
LAB_STARTER=1 python -m pytest lab_test.py::ScalingFitStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::BudgetPlannerStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::MupConfigStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::CoordCheckStretchTest
```

## 8.1 · IsoFLOP parabola fitting and parametric `L(N, D)` fit

Core (`ScalingFitTest`): implement `fit_isoflop_vertex`,
`fit_isoflop_power_law`, `chinchilla_loss` and `fit_chinchilla_parametric`
(multi-restart Huber loss on `log L` with `jax.nn.logsumexp` and centered
`log N`, `log D` coordinates for crisp conditioning).

After class (`ScalingFitStretchTest`): implement `run_toy_isoflop_sweep`.

## 8.2 · Compute-optimal and inference-optimal budget planner

Core (`BudgetPlannerTest`): implement `compute_optimal_split` (closed-form
Lagrange split `a = beta / (alpha + beta)`, `b = alpha / (alpha + beta)`),
`tokens_for_target_loss` and `plan_lifecycle_optimal` (minimizing `6*N*D +
2*N*D_inf` over a candidate `n_grid`).

After class (`BudgetPlannerStretchTest`): implement `estimate_cluster_days`.

## 8.3 · μP parameterization and `optax.multi_transform`

Core (`MupConfigTest`): implement `mup_init_std`, `mup_label_fn` (routing by
parameter key using `MATRIX_KEYS`, never by `leaf.ndim`), `mup_adamw`
(supporting independent weight decay `wd_base * m` on hidden matrices only),
`mup_attention_scale` and `mup_readout_logits`.

After class (`MupConfigStretchTest`): implement `init_mup_transformer_params`.

## 8.4 · Coordinate check and zero-shot LR transfer

Core (`CoordCheckTest`): implement `loglog_slope`, `run_mlp_coord_check`
(covering `'mup'`, `'sp'` and `'mup_buggy_head'`) and `check_mup_invariance`.

After class (`CoordCheckStretchTest`): implement `sweep_lr_sp_vs_mup`.
