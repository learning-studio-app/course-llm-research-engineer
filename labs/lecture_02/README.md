# Lecture 2 · A Transformer forward pass in pure JAX

Build a decoder-only Transformer as one pure function
`forward(params, ids, cfg) -> logits` over a pytree of weights, with layers
applied by `jax.lax.scan` and every matmul accounted for in parameters and
FLOPs. A CPU is enough. All tests use tiny configurations.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py). **Set `LAB_STARTER=1` to check your own code**;
unfinished exercises raise `NotImplementedError`. Start with `InitAndEmbedTest`,
then try `AttentionTest`, `ForwardTest` and `AuditAndCausalityTest`. Those four
core classes cover the in-class functions only. The after-class functions have
their own classes (`InitAndEmbedStretchTest`, `AttentionStretchTest`,
`ForwardStretchTest` and `AuditAndCausalityStretchTest`), so a core class can
pass before you start the stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::InitAndEmbedTest
LAB_STARTER=1 python -m pytest lab_test.py::AttentionTest
LAB_STARTER=1 python -m pytest lab_test.py::ForwardTest
LAB_STARTER=1 python -m pytest lab_test.py::AuditAndCausalityTest
LAB_STARTER=1 python -m pytest lab_test.py::InitAndEmbedStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::AttentionStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::ForwardStretchTest
LAB_STARTER=1 python -m pytest lab_test.py::AuditAndCausalityStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 2.1 · Parameter pytree initialization and token embeddings

Core (`InitAndEmbedTest`): implement `init_block`, `init_params` and
`embed_tokens` using the frozen `TransformerConfig` dataclass. Split each PRNG
key into disjoint streams so no two weight matrices share noise. Draw
`wq, wk, wv, w_up` from `N(0, 0.02²)` and scale residual output projections
`wo, w_down` by `0.02 / sqrt(2 * n_layers)`. Stack all `n_layers` blocks along
axis 0 via `jax.vmap` so `jax.lax.scan` can iterate over them directly. Add
`lm_head` of shape `(d_model, vocab_size)` only when `cfg.tie_weights` is
`False`. When choosing a vocabulary size with a BPE tokenizer, reserve
`N_SPECIAL = 8` rows (`256 + len(merges) + N_SPECIAL`) so end-of-document,
padding and later special tokens fit without resizing the table.

After class (`InitAndEmbedStretchTest`): implement `unstack_blocks` to slice
axis 0 of `params['blocks']` into a Python list of `n_layers` dicts.

## 2.2 · Stable softmax and causal multi-head self-attention

Core (`AttentionTest`): implement `stable_softmax`, `causal_mask` and
`causal_mha` for a single sequence `x` of shape `(T, D)`. Subtract the row max
before `exp` so large shifts stay finite. Mask future positions with
`jnp.where(mask[None, :, :], scores, -jnp.inf)` instead of multiplying `-inf` by
a boolean mask.

After class (`AttentionStretchTest`): implement `causal_mha_with_weights`,
returning `(out, probs)` with `probs` of shape `(H, T, T)`.

## 2.3 · Pre-norm residual block and `forward` via `lax.scan`

Core (`ForwardTest`): implement `layer_norm`, `mlp`, `transformer_block`,
`forward_single` and `forward(params, ids, cfg)`. Use exact GELU
(`approximate=False`), apply layers with `jax.lax.scan`, and batch
`forward_single` with `jax.vmap`. Wrap `forward` with
`jax.jit(forward, static_argnames=('cfg',))` so repeated calls with matching
shapes trace once.

After class (`ForwardStretchTest`): implement `forward_unrolled_reference` using
a plain Python `for` loop over `unstack_blocks(params)` and verify that
`forward_single` matches it closely.

## 2.4 · Parameter and forward-FLOP audit plus causality verification

Core (`AuditAndCausalityTest`): implement `expected_params`, `forward_flops` and
`check_causality`. Confirm that a GPT-2 small configuration (`n_layers=12`,
`d_model=768`, `n_heads=12`, `d_ff=3072`, `vocab_size=50257`,
`max_seq_len=1024`, tied) gives exactly `124,356,864` bias-free parameters, and
that altering token `perturb_pos` leaves `logits[:, :perturb_pos]` unchanged.

After class (`AuditAndCausalityStretchTest`): implement
`attention_crossover_len`, returning the sequence length `T = 2 * D + F` where
dense attention matmuls match the linear projection and MLP matmuls (`6 * D`
when `F = 4 * D`).
