# Lecture 4 · Backprop through the Transformer by hand

Open the `jax.value_and_grad` black box: derive and register the exact
vector-Jacobian product (VJP) for every Transformer operator using
`jax.custom_vjp`, wire them into a full manual Transformer loss matching
`jax.grad` to `1e-5`, and reconcile analytical FLOP (`2N + 4N`) and
stored-activation byte counts against compiled XLA statistics. The Lecture 2/3
reference model helpers are included so this directory runs standalone on a CPU.

## Run the lab

Edit [the starter](exercises.py), keeping the function names and signatures
intact. Add imports as needed (including `functools`). The [tests](lab_test.py)
default to [the reference](solutions.py). **Set `LAB_STARTER=1` to check your
own code**; unfinished exercises raise `NotImplementedError`. Start with
`BasicVjpTest`, then try `NonlinearVjpTest`, `AttentionAndBlockVjpTest` and
`AuditTest`. Those four core classes cover the in-class functions only. The
after-class functions have their own classes (`BasicVjpStretchTest`,
`NonlinearVjpStretchTest`, `AttentionAndBlockVjpStretchTest` and
`AuditStretchTest`), so a core class can pass before you start the stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::BasicVjpTest
LAB_STARTER=1 python -m pytest lab_test.py::NonlinearVjpTest
LAB_STARTER=1 python -m pytest lab_test.py::AttentionAndBlockVjpTest
LAB_STARTER=1 python -m pytest lab_test.py::AuditTest
LAB_STARTER=1 python -m pytest lab_test.py::BasicVjpStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::NonlinearVjpStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::AttentionAndBlockVjpStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::AuditStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 4.1 · `custom_vjp` for matmul, embedding and fused softmax cross-entropy

Core (`BasicVjpTest`): implement and register `jax.custom_vjp` rules for
`my_matmul`, `my_embedding` and `fused_softmax_cross_entropy`. Support arbitrary
leading batch dimensions on `x` in `my_matmul`, accumulate duplicate token IDs
via `.at[ids].add(dy)` in `my_embedding` (returning `None` for integer `ids`),
and return `(g / N) * (probs - one_hot(targets, V))` in
`fused_softmax_cross_entropy` while saving `(probs, targets)`.

After class (`BasicVjpStretchTest`): implement `masked_fused_cross_entropy`
returning zero cotangent rows for masked tokens and `0.0` loss/gradient when all
tokens are masked out.

## 4.2 · `custom_vjp` for softmax, LayerNorm and exact GELU

Core (`NonlinearVjpTest`): implement `my_softmax`, `my_layer_norm` (using
`functools.partial(jax.custom_vjp, nondiff_argnums=(3,))` so `eps` is static and
passed first to `bwd`), and `my_gelu` (exact `erf`-based GELU). Verify both the
softmax row-sum-zero invariant and LayerNorm's shift/scale invariance
identities without materializing a `K x K` or `D x D` Jacobian.

After class (`NonlinearVjpStretchTest`): implement `my_rmsnorm` with static
`eps` (`nondiff_argnums=(2,)`) and no mean-centering term or `beta`.

## 4.3 · Causal attention and full Transformer-block `custom_vjp`

Core (`AttentionAndBlockVjpTest`): implement `causal_sdpa` (saving only
`(q, k, v, p)` — not the score matrix `s`), `manual_transformer_block`, and
`manual_loss_fn` using your hand-written primitives exclusively. Verify that
`jax.grad(manual_loss_fn)` matches `jax.grad(reference_loss_fn)` to `1e-5` on
every parameter leaf for both tied and untied weights.

After class (`AttentionAndBlockVjpStretchTest`): implement
`verify_flash_rowdot_identity` to check `sum(p * dp, axis=-1) == sum(o * do, axis=-1)`.

## 4.4 · Predicted vs. measured FLOPs and activation bytes

Core (`AuditTest`): implement `activation_bytes`, `training_step_flops` and
`inspect_compiled_step`. Confirm that GPT-2 small (`L=12, D=768, H=12, F=3072,
V=50257`) at `B=16, T=1024, b=2` gives exactly `10,707,304,448` activation
bytes, that `bwd == 2 * fwd` and `total == 3 * fwd`, and that compiled
`temp_bytes` grows from `B=4` to `B=8`. Note that XLA's `cost_analysis()` counts
the body of a `lax.scan` loop only once, so compare FLOPs on a one-layer or
unrolled step.

After class (`AuditStretchTest`): implement `format_audit_table` to render a
Markdown table comparing predicted values, measured values, and their ratio.
