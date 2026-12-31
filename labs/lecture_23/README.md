# Lecture 23 · Frontier architectures lab

Every frontier Transformer modification answers a concrete cost-model wall:
**sparse MoE** decouples total stored parameters from active FLOPs, **multi-head
latent attention (MLA)** compresses keys and values into one low-rank latent
vector with matrix absorption and decoupled RoPE, **long-context primitives**
extend RoPE frequencies and bound KV cache with sliding-window hybrids, and
**multimodal projectors** map image patches into the same residual stream under
a prefix-LM mask.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py). **Set `LAB_STARTER=1` to check your own code**;
unfinished exercises raise `NotImplementedError`. Start with `MoeTest`, then try
`MlaTest`, `LongContextTest` and `MultimodalTest`. The after-class functions
live in `MoeStretchTest`, `MlaStretchTest`, `LongContextStretchTest` and
`MultimodalStretchTest`.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::MoeTest
LAB_STARTER=1 python -m pytest lab_test.py::MoeStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 23.1 · Sparse top-k MoE layer and load balancing

Core (`MoeTest`): implement `switch_aux_loss`, `update_routing_bias`,
`moe_forward` and `moe_param_and_flop_summary`. `moe_forward` is a dense
reference over three-matrix SwiGLU experts supporting two modes: softmax routing
with Switch auxiliary loss (`bias=None`) and sigmoid-affinity routing with
auxiliary-loss-free selection bias (`bias` provided, gating weights computed
from unbiased sigmoid affinities, `aux_loss = 0.0`).

After class (`MoeStretchTest`): implement `capacity_factor_dispatch` to cap
assignments per expert and report dropped routes.

## 23.2 · Multi-Head Latent Attention with matrix absorption

Core (`MlaTest`): implement `mla_kv_bytes_per_token_layer`,
`compare_kv_compression`, `mla_prefill_unabsorbed` and `mla_decode_absorbed`.
The starter provides `rms_norm`, `apply_rope`, `rope_cos_sin` and
`init_mla_params`. In `mla_decode_absorbed`, append the new `(c_kv, k_rope)`
entry *before* scoring, absorb `w_uk` into `q_c`, aggregate cached `c_kv`
directly by the attention weights, and apply `w_uv` then `w_o` once without
materializing full `[S, n_h, d_h]` keys or values.

After class (`MlaStretchTest`): implement `mla_with_query_compression` to add a
low-rank query path and verify that the KV cache shape does not change.

## 23.3 · RoPE frequency scaling and hybrid sliding-window KV audit

Core (`LongContextTest`): implement `rope_inv_freq`,
`sliding_window_causal_mask` and `hybrid_kv_cache_bytes`. Compute `ntk` inverse
frequencies via `scaled_base = base * scale ** (d_head / (d_head - 2))` in
log space so `θ_0 = 1.0` stays unchanged and large scales never overflow.

After class (`LongContextStretchTest`): implement `zigzag_ring_partition` to
pair early and late sequence chunks so every rank executes equal causal work.

## 23.4 · Image patch projector and prefix-LM multimodal fusion

Core (`MultimodalTest`): implement `patchify`, `mlp_projector`,
`prefix_lm_mask` and `build_multimodal_inputs`. Keep prefix queries
bidirectional over the prefix only (`(k <= q) | (k < prefix_len)`) and set
`loss_mask` to `1.0` strictly on suffix tokens.

After class (`MultimodalStretchTest`): implement `pixel_shuffle_2x2` to fold
each `2 × 2` spatial group of tokens into one token with `4 × D` features.
