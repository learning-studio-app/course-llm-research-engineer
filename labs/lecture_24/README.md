# Lecture 24 · Capstone: evals & paper reproduction lab

A benchmark score without a contamination check and an error bar is an anecdote,
not a measurement. In this lab you implement a contamination auditor with
unbiased `pass@k` and paired bootstrap confidence intervals, a multi-seed
`6·N·D` campaign budgeter with isoFLOP fairness checks, a reproducible config
and `fold_in` PRNG harness, and an honest report generator using a three-verdict
classification rule (`'confirmed'`, `'did_not_replicate'`, `'inconclusive'`).

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py). **Set `LAB_STARTER=1` to check your own code**;
unfinished exercises raise `NotImplementedError`. Start with `EvalAuditTest`,
then try `BudgeterTest`, `HarnessTest` and `ReportTest`. The after-class
functions live in `EvalAuditStretchTest`, `BudgeterStretchTest`,
`HarnessStretchTest` and `ReportStretchTest`.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::EvalAuditTest
LAB_STARTER=1 python -m pytest lab_test.py::EvalAuditStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 24.1 · Contamination auditor, unbiased pass@k and paired bootstrap

Core (`EvalAuditTest`): implement `normalize_text`, `ngram_contamination_flags`,
`unbiased_pass_at_k`, `paired_bootstrap_ci` and `split_clean_scores`. Compute
`unbiased_pass_at_k(n, c, k)` with the overflow-safe product
`1 - Π_{i=0}^{k-1} (n - c - i) / (n - i)` (returning `1.0` when `n - c < k`).
In `paired_bootstrap_ci`, resample shared prompt indices with replacement using
an explicit JAX PRNG key and return `(mean_diff, ci_low, ci_high)` for `b - a`.

After class (`EvalAuditStretchTest`): implement `minhash_jaccard_flag` to
estimate Jaccard overlap from deterministic MinHash signatures.

## 24.2 · Experiment spec and multi-seed `6·N·D` compute budgeter

Core (`BudgeterTest`): implement `training_run_flops`, `chinchilla_config`,
`campaign_budget` and `check_isoflop_fairness`. Cost each sweep run like the
baseline `runs[0]` and apply `(1 + reserve_frac)` to the full nominal sum
`sum(runs) * n_seeds + runs[0] * n_sweep_runs`.

After class (`BudgeterStretchTest`): implement `estimate_moe_vs_dense_parity`
to compare active compute and resident weight memory between sparse and dense
configs.

## 24.3 · Multi-seed configurations, step keys and ablation summaries

Core (`HarnessTest`): implement `config_hash`, `deterministic_step_keys`,
`expand_ablation_matrix`, `is_single_variable_ablation` and `aggregate_seeds`.
Serialize configs with canonical compact JSON
(`sort_keys=True, separators=(',', ':')`) and take the first 12 hex characters
of SHA-256 (`{"width": 64, "seed": 7}` hashes to `3e20230cacc5`). Never mutate
`base_cfg` in `expand_ablation_matrix`, and use unbiased sample standard
deviation (`ddof=1`) in `aggregate_seeds`.

After class (`HarnessStretchTest`): implement `verify_resume_parity` to verify
that splitting a stateful loop across a checkpoint round-trip matches an
uninterrupted run.

## 24.4 · Report artifact generator and discrepancy verdict audit

Core (`ReportTest`): implement `classify_claim_verdict`,
`format_results_summary`, `compute_cost_report` and
`render_capstone_report_md`. `classify_claim_verdict` uses the three verdicts
`'confirmed'`, `'did_not_replicate'` and `'inconclusive'` for superiority claims
(flipping `(ci_low, ci_high)` to `(-ci_high, -ci_low)` when
`higher_is_better=False`). For noninferiority claims such as MLA vs GQA, use
the provided `classify_mla_noninferiority` helper rather than the zero-centered
superiority rule.

After class (`ReportStretchTest`): implement `build_error_taxonomy_counts` to
tally labeled disagreement categories.
