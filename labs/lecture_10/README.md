# Lecture 10 · FlashAttention and online softmax lab

Build exact, IO-aware blocked attention in pure JAX: first prove online softmax
matches full softmax to floating-point precision, then tile the forward pass
with `jax.lax.scan`, attach a recomputing `jax.custom_vjp` saving only `O(L)`
log-sum-exp scalars, and verify the HBM byte counts on the roofline. A CPU is
enough.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed (such as `functools`, `math` and `import jax.numpy as jnp`). The
[tests](lab_test.py) default to [the reference](solutions.py). **Set
`LAB_STARTER=1` to check your own code**; unfinished exercises raise
`NotImplementedError`. Start with `OnlineSoftmaxTest`, then `FlashForwardTest`,
`FlashBackwardTest` and `FlashIoTest`. After-class functions live in
`OnlineSoftmaxStretchTest`, `FlashForwardStretchTest`,
`FlashBackwardStretchTest` and `FlashIoStretchTest`.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::OnlineSoftmaxTest
LAB_STARTER=1 python -m pytest lab_test.py::OnlineSoftmaxStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 10.1 · Streaming online softmax and log-sum-exp

Core (`OnlineSoftmaxTest`): implement `online_softmax_update`,
`online_weighted_sum` and `online_logsumexp`. Guard against `(-inf) - (-inf)`
when an entire leading block is masked to `-inf`.

After class (`OnlineSoftmaxStretchTest`): implement `merge_online_states` to
combine two partial `(m, l, acc)` accumulators associatively.

## 10.2 · Exact tiled forward attention

Core (`FlashForwardTest`): implement `reference_attention`, `flash_fwd_head`
(outer `jax.vmap` over query blocks, inner `jax.lax.scan` over KV blocks) and
`flash_fwd` for `[B, H, L, d_h]` inputs.

After class (`FlashForwardStretchTest`): implement `flash_fwd_gqa` for
grouped-query attention without duplicating `K` or `V`.

## 10.3 · Recomputing backward pass with `jax.custom_vjp`

Core (`FlashBackwardTest`): implement `flash_bwd_head` using
`D_i = sum(dO_i * O_i)` and wrap `flash_attention` with
`@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6))` saving only
`(q, k, v, out, lse)`. Do not forget to multiply both `dQ` and `dK` by `scale`.

After class (`FlashBackwardStretchTest`): implement `flash_attention_with_bias`
supporting additive score biases and their gradients.

## 10.4 · IO-cost calculator and causal tile skipping

Core (`FlashIoTest`): implement `flash_block_sizes`, `standard_attn_hbm_bytes`,
`flash_attn_hbm_bytes` and `causal_tile_counts`.

After class (`FlashIoStretchTest`): implement `flash_training_flop_ratio`
(`14 / 12` with backward `S` recomputation).
