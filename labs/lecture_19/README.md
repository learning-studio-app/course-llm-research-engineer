# Lecture 19 · Policy gradients: REINFORCE, PPO and GRPO

Move from offline preference pairs to on-policy reinforcement learning with
verifiable rewards (RLVR): derive REINFORCE and unbiased leave-one-out
baselines (RLOO), inspect PPO's clipped importance ratio and four-model memory
bill, implement vectorized `[B, G, T]` GRPO with Schulman's non-negative `k3`
KL estimator, and wire rollouts, inner updates, asymmetric clip-higher and
Dr. GRPO into a pure JAX loop. A CPU is enough. All tests use tiny local
examples.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py). **Set `LAB_STARTER=1` to check your own code**;
unfinished exercises raise `NotImplementedError`. Start with `ReinforceTest`,
then try `PpoClipTest`, `GrpoLossTest` and `GrpoLoopTest`. Those four core
classes cover the in-class functions only. The after-class functions have their
own classes — `ReinforceStretchTest`, `PpoClipStretchTest`,
`GrpoLossStretchTest` and `GrpoLoopStretchTest` — so each core class can pass
before you start the stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::ReinforceTest
LAB_STARTER=1 python -m pytest lab_test.py::ReinforceStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 19.1 · REINFORCE and RLOO baseline estimator

Core (`ReinforceTest`): implement `exact_bandit_grad`, `rloo_advantages`,
`reinforce_surrogate` and `estimate_grad_variance`. Negate the surrogate loss
gradient to obtain the reward-ascent estimator, wrap advantages in
`jax.lax.stop_gradient`, and verify that RLOO advantages sum to zero and stay
invariant when all rewards shift by `+1000`.

After class (`ReinforceStretchTest`): implement `verify_baseline_unbiased` to
compare RLOO variance against raw REINFORCE variance before and after adding a
large constant reward offset.

## 19.2 · PPO clipped surrogate and clip-fraction telemetry

Core (`PpoClipTest`): implement `ppo_clipped_surrogate` and
`ppo_memory_bill_bytes`. Count `clip_frac` only on active tokens where
`|ratio - 1| > clip_eps` *and* the pessimistic `min` picks the clipped branch.
Compare classical 4-model RLHF-PPO (`36 * N` bytes) with critic-free GRPO-RLVR
(`18 * N` full, or `2 * N + 16 * lora_frac * N` with LoRA).

After class (`PpoClipStretchTest`): implement `verify_clip_zero_grad` to check
both clipped (zero-gradient) and unclipped (nonzero-gradient) branches across
both signs of the advantage.

## 19.3 · GRPO group advantages, `k3` KL and clipped loss

Core (`GrpoLossTest`): implement `grpo_advantages`, `schulman_k3_kl` and
`grpo_loss`. Use population standard deviation (`ddof=0`) plus `eps`, return
exact zeros on all-equal reward rows, compute unclipped `k3 = expm1(u) - u`
with `u = stop_gradient(logp_ref) - logp_theta`, and average per sequence before
averaging over groups and prompts.

After class (`GrpoLossStretchTest`): implement `verify_k3_unbiased_mc` to
compare the Monte Carlo mean and standard error of `k3` versus `k1 = -u`.

## 19.4 · End-to-end GRPO loop, asymmetric clipping and Dr. GRPO

Core (`GrpoLoopTest`): implement `sample_group_rollouts`, `token_entropy`,
`grpo_inner_updates`, `filter_zero_variance_groups`,
`asymmetric_ppo_surrogate` and `dr_grpo_loss`. Include the first `eos_id` token
in `gen_mask` and mask all strictly later positions. Compare standard GRPO with
clip-higher (`[1 - eps_low, 1 + eps_high]`) and Dr. GRPO (centered `r - mean`
with fixed divisor `max_gen_len`).

After class (`GrpoLoopStretchTest`): implement `length_by_correctness` to track
mean completion length separately for correct and wrong rollouts.
