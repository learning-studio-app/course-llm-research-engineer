# Lecture 1 · JAX research engineering lab

Before you build a Transformer in Lecture 2, answer four questions: Will the
weights fit? Are the gradients correct? What do the token IDs mean? What limits
throughput? A CPU is enough. All tests use tiny local examples or abstract
shapes.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py). **Set `LAB_STARTER=1` to check your own code**;
unfinished exercises raise `NotImplementedError`. Start with `BudgetTest`, then
try `JacobianTest`, `BpeTest` and `RooflineTest`. Those four core classes cover
the in-class functions only. The after-class functions have their own classes,
`JacobianStretchTest`, `BpeStretchTest` and `RooflineStretchTest`, so a core
class can pass before you start the stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::BudgetTest
LAB_STARTER=1 python -m pytest lab_test.py::JacobianStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 1.1 · Pytree parameter surgery and memory budget

Use `count_params` and `tree_bytes` to inspect a nested tree, then implement
`cast_floating` with `jax.tree_util.tree_map`. Cast to BF16. Check that token
IDs stay integral and that the original tree is unchanged. For `memory_budget`,
pass only trainable weights. For each scalar budget 2 bytes for a BF16 weight, 2
for its gradient, 4 for an FP32 weight copy and 8 for AdamW's two FP32 moments.
That's **16 bytes total**, excluding activations and temporary buffers. How
would tying an embedding to the output head change what you count? Use a single
leaf for shared weights in your Lecture 2 model.

## 1.2 · Jacobians from first principles

Core (`JacobianTest`): implement `mlp`, `loss` and `jacobian_products`. For a
scalar `loss`, `grad_via_vjp` needs only one cotangent. Use that insight to
implement `train_step`. Compare `Jv` and `uᵀJ` to the direct products, then
check `uᵀ(Jv) = (uᵀJ)v`. Why would you avoid a full Jacobian when
differentiating a scalar Transformer loss?

After class (`JacobianStretchTest`): reconstruct a 3 × 2 Jacobian using
`jacobian_by_jvp_columns` (two input directions) and `jacobian_by_vjp_rows`
(three output directions). Batch directions with `vmap`; these direction counts
are not wall-clock timings.

Trace one update in a standalone Python session after completing the exercise:

```python
import jax
import jax.numpy as jnp
import exercises as lab

weights = (jnp.ones((3, 2)), jnp.ones((2, 1)))
xs, ys = jnp.ones((4, 3)), jnp.zeros((4, 1))
print(jax.make_jaxpr(lab.train_step)(weights, xs, ys, 0.01))
```

Find the projections and the reductions. Which dimension disappears when
per-example gradients become the batch gradient? Reuse this update pattern with
next-token cross-entropy in Lecture 2. For a large model, differentiate a mean
batch loss instead of explicitly constructing per-example gradients.

## 1.3 · Byte-level BPE from scratch

Core (`BpeTest`): implement `train_bpe`, `encode` and `decode`. Train on `abab`
with 258 slots: `ab` gets ID 256, and `(256, 256)` gets ID 257. Test unseen
multilingual text and preserve every whitespace byte. This small exercise uses
one UTF-8 stream, without special tokens or regex pre-tokenization.

After class (`BpeStretchTest`): use `compression_ratio` to measure UTF-8 bytes
per token on new text.

In Lecture 2 you move the tokenizer into your own `nanolm/tokenizer.py` and
reserve 8 special-token IDs after the merges, so the model has
`256 + len(merges) + 8` embedding rows. The first two reserved IDs are
end-of-document and padding. Shift IDs by one for prediction targets.

## 1.4 · FLOPs, arithmetic intensity and roofline

Core (`RooflineTest`): implement `gemm_flops`, `gemm_intensity`, `ridge_point`,
`roofline` and `attainable_flops`.

After class (`RooflineStretchTest`): implement `training_flops`. Count dense
projection work once in `6ND`. Add `12 × layers × width × sum(length²)` for full
attention's two matrix products and their gradients. This is exact for those
matrix products under the two-FLOPs-per-multiply-add convention, not a
measurement of the entire model. Ignore softmax, normalization and
rematerialization.

Try a 600 × 600 square BF16 GEMM: 200 FLOP/byte. Compare with nominal dense BF16
peaks and HBM bandwidth: H100 SXM (989 TFLOP/s, 3.35 TB/s) and TPU v5p (459
TFLOP/s, 2.765 TB/s). Why does the classification change? In Lecture 2, compare
the same projection for a single decoded token and a full prompt. With
`K = N = 4096`, check that `M = 1` gives about 1 FLOP/byte and `M = 8192` gives
1638.4. What reuse makes that difference possible?
