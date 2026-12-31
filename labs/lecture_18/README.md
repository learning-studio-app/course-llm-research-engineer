# Lecture 18 · Reward modeling and Direct Preference Optimization

Bridge classical RLHF and offline preference optimization in JAX: build a
numerically stable Bradley–Terry reward head, verify the four-line DPO
derivation on a discrete completion set, implement DPO with a frozen reference
(cached log-probabilities or LoRA adapter toggling), and audit likelihood
displacement and length bias. A CPU is enough. All tests use tiny local
examples.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py). **Set `LAB_STARTER=1` to check your own code**;
unfinished exercises raise `NotImplementedError`. Start with `RewardModelTest`,
then try `DpoMathTest`, `DpoLossTest` and `DpoAuditTest`. Those four core
classes cover the in-class functions only. The after-class functions have their
own classes — `RewardModelStretchTest`, `DpoMathStretchTest`,
`DpoLossStretchTest` and `DpoAuditStretchTest` — so each core class can pass
before you start the stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::RewardModelTest
LAB_STARTER=1 python -m pytest lab_test.py::RewardModelStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 18.1 · Bradley–Terry reward head and pairwise ranking loss

Core (`RewardModelTest`): implement `gather_last_valid_hidden`,
`reward_head_forward`, `bradley_terry_loss` and `listwise_k_ranking_loss`. Always
use `jax.nn.log_sigmoid` (never `jnp.log(jax.nn.sigmoid(...))`) so large negative
margins stay finite, and verify prompt-level shift invariance when `l2_reg = 0`.

After class (`RewardModelStretchTest`): implement `calibrate_rewards` to
standardize reward scores to zero mean and unit standard deviation.

## 18.2 · Gibbs policy identity and DPO gradient verification

Core (`DpoMathTest`): implement `gibbs_optimal_policy`,
`kl_regularized_objective`, `recover_reward_up_to_shift` and
`analytic_dpo_grad_weights`. On a tiny discrete support `|Y|`, verify that
`π*(y|x) ∝ π_ref(y|x) exp(r(x, y) / β)` achieves the unique global maximum, that
`β (log π* - log π_ref)` recovers `r(x, y)` up to `-β log Z(x)`, and that the
analytic DPO gradient weights match `jax.grad`.

After class (`DpoMathStretchTest`): implement `verify_shift_equivalence` to
confirm constant shifts in reward leave `π*` and all Bradley–Terry pairwise
probabilities unchanged.

## 18.3 · DPO loss with frozen reference and implicit reward margin

Core (`DpoLossTest`): implement `sequence_logprobs`, `dpo_loss`,
`cache_reference_logprobs` and `dpo_train_step`. Concatenate chosen and rejected
sequences along the batch axis `(2B, T)`, sum shifted completion log-probabilities
in FP32, wrap reference log-probabilities in `jax.lax.stop_gradient`, and confirm
step-0 loss equals `ln(2)` with zero margin when `π_θ == π_ref`.

After class (`DpoLossStretchTest`): implement `lora_dpo_train_step` toggling
only a fresh DPO adapter (`adapter` vs `None`) over a frozen SFT checkpoint.

## 18.4 · DPO vs SFT benchmark and likelihood-displacement audit

Core (`DpoAuditTest`): implement `dpo_nll_loss`,
`detect_likelihood_displacement`, `length_margin_correlation` and
`compare_sft_vs_dpo`. Watch `r_chosen` and `r_rejected` separately so a rising
margin cannot hide both log-probabilities falling.

After class (`DpoAuditStretchTest`): implement `simpo_margin_loss`, the
length-normalized reference-free margin objective.
