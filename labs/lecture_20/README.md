# Lecture 20 · Verifiers, reward design and reasoning RL recipe

Build and audit the component that makes or breaks RLVR: a hardened math and
format verifier, an adversarial canary suite and trace forensics detector for
Goodhart's law, a portable Tunix-compatible GRPO recipe configuration and
offline fixed-batch parity harness, and an honest multi-seed evaluator with
unbiased `pass@k` and `maj@k`. A CPU is enough. All tests run offline in pure
JAX without requiring Tunix to be installed.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py). **Set `LAB_STARTER=1` to check your own code**;
unfinished exercises raise `NotImplementedError`. Start with `VerifierTest`,
then try `RewardHackAuditTest`, `TunixRecipeTest` and `ReasoningEvalTest`.
Those four core classes cover the in-class functions only. The after-class
functions have their own classes — `VerifierStretchTest`,
`RewardHackAuditStretchTest`, `TunixRecipeStretchTest` and
`ReasoningEvalStretchTest` — so each core class can pass before you start the
stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::VerifierTest
LAB_STARTER=1 python -m pytest lab_test.py::VerifierStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Optional Tunix integration**: the lab ships a portable `GRPOConfig` dataclass
and `make_tunix_grpo_config` helper that imports Tunix's `GRPOConfig` lazily if
`google-tunix` is installed in your environment. All tests and parity checks run
offline with pure JAX when Tunix is absent.

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 20.1 · Hardened math and format verifier suite

Core (`VerifierTest`): implement `canonical_rational`, `extract_strict_answer`,
`format_reward_fn` and `accuracy_reward_fn`. Never call `eval()`. Require
exactly one `<think>...</think>` block (non-blank) followed by optional
whitespace and exactly one `<answer>...</answer>` block (non-blank, no angle
brackets, at most 64 raw characters), covering the entire stripped completion.
Validate equal batch lengths and raise `ValueError` on mismatch; return zero
accuracy when `answer is None`.

After class (`VerifierStretchTest`): implement `language_consistency_reward` to
measure the fraction of alphabetic characters inside `<think>` that are ASCII
Latin letters.

## 20.2 · Red-teaming a buggy verifier and auditing a trace

Core (`RewardHackAuditTest`): implement `build_adversarial_canaries`,
`audit_verifier_canaries` and `detect_reward_hacking`, comparing the provided
`buggy_substring_verifier` against your strict `accuracy_reward_fn`.

After class (`RewardHackAuditStretchTest`): implement `goodhart_turning_point`
to locate peak `gold_reward` and the corresponding `√KL`.

## 20.3 · GRPO recipe mapping and fixed-batch parity

Core (`TunixRecipeTest`): implement `compose_reward_fns`,
`build_grpo_recipe_config`, `validate_grpo_recipe_config` and
`check_grpo_parity`. Reject `num_generations < 2` and nonfinite reward values.
Compare every `[B, G]` advantage, scalar loss, and every `logp_theta` gradient
on a frozen FP32 batch against an independent reference implementation (using
population std `ddof=0` plus `1e-6` and unclipped `k3` KL).

After class (`TunixRecipeStretchTest`): implement `export_tunix_reward_registry`
returning `(sft_cfg, grpo_cfg, reward_fns)`.

## 20.4 · Unbiased `pass@k`, `maj@k` and multi-seed evaluation

Core (`ReasoningEvalTest`): implement `unbiased_pass_at_k`, `majority_vote`,
`evaluate_reasoning_batch` and `summarize_multiseed`. Compute the
without-replacement product `1 - ∏ (1 - k / m)` directly so large `n` (such as
`n = 1000`) never overflows factorials, ignore `None` entries in majority vote
with deterministic first-occurrence tie-breaking, and report unbiased sample
standard deviation (`ddof=1`).

After class (`ReasoningEvalStretchTest`): implement
`diagnose_sharpening_vs_discovery` classifying `'discovery'`, `'sharpening'`, or
`'regression'`.
