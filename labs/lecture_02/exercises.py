"""Lecture 2: starter exercises for a pure-JAX Transformer forward pass."""

from dataclasses import dataclass
from typing import Any

import jax

# Reserved special-token slots (EOD, PAD, plus 6 spare IDs) appended after bytes
# and learned BPE merges: vocab_size = 256 + len(merges) + N_SPECIAL.
N_SPECIAL = 8

BlockParams = dict[str, jax.Array]
Params = dict[str, Any]


@dataclass(frozen=True)
class TransformerConfig:
  """Structural hyperparameters for a bias-free GPT-2-style decoder."""

  vocab_size: int
  max_seq_len: int
  n_layers: int
  d_model: int
  n_heads: int
  d_ff: int
  tie_weights: bool = True
  eps: float = 1e-5


# 2.1: Parameter pytree initialization and token embeddings.
def init_block(key: jax.Array, cfg: TransformerConfig) -> BlockParams:
  """Initializes one pre-norm Transformer block's bias-free weight dict.

  Split key into 6 disjoint keys for wq, wk, wv, wo, w_up, w_down. Draw
  wq, wk, wv, w_up from N(0, 0.02^2), and scale wo and w_down by
  0.02 / sqrt(2 * cfg.n_layers). Initialize ln1_g and ln2_g to ones and
  ln1_b and ln2_b to zeros, each of shape (d_model,).
  """
  raise NotImplementedError('init_block')


def init_params(key: jax.Array, cfg: TransformerConfig) -> Params:
  """Initializes the full parameter pytree with vmap-stacked blocks.

  Validate positive dimensions and cfg.d_model % cfg.n_heads == 0 (ValueError).
  Return a dict containing wte (V, D), wpe (S_max, D), blocks (each leaf with
  leading axis n_layers via jax.vmap over init_block), ln_f_g (D,), ln_f_b (D,),
  and lm_head (D, V) only when cfg.tie_weights is False.
  """
  raise NotImplementedError('init_params')


def embed_tokens(params: Params, ids: jax.Array) -> jax.Array:
  """Returns wte[ids] + wpe[arange(T)] for a 1D sequence ids of shape (T,).

  Raise ValueError if T exceeds params['wpe'].shape[0].
  """
  raise NotImplementedError('embed_tokens')


def unstack_blocks(params: Params) -> list[BlockParams]:
  """Splits stacked params['blocks'] into a list of n_layers per-layer dicts."""
  raise NotImplementedError('unstack_blocks')


# 2.2: Stable softmax and causal multi-head self-attention.
def stable_softmax(logits: jax.Array, axis: int = -1) -> jax.Array:
  """Computes max-shifted softmax along axis without overflow on large shifts."""
  raise NotImplementedError('stable_softmax')


def causal_mask(seq_len: int) -> jax.Array:
  """Returns a (seq_len, seq_len) bool mask with True where j <= i.

  Raise ValueError if seq_len <= 0.
  """
  raise NotImplementedError('causal_mask')


def causal_mha(
    block_params: BlockParams,
    x: jax.Array,
    n_heads: int,
    mask: jax.Array,
) -> jax.Array:
  """Applies causal multi-head self-attention to x of shape (T, D).

  Project Q, K, V, split heads to (H, T, d_h), compute scaled dot products
  Q @ K^T / sqrt(d_h), mask future entries with jnp.where(mask[None], ..., -inf),
  apply stable_softmax, contract with V, merge to (T, D), and multiply by wo.
  """
  raise NotImplementedError('causal_mha')


def causal_mha_with_weights(
    block_params: BlockParams,
    x: jax.Array,
    n_heads: int,
    mask: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Like causal_mha, returning (out, probs) where probs has shape (H, T, T)."""
  raise NotImplementedError('causal_mha_with_weights')


# 2.3: Pre-norm residual block and forward pass via lax.scan.
def layer_norm(
    x: jax.Array,
    gamma: jax.Array,
    beta: jax.Array,
    eps: float = 1e-5,
) -> jax.Array:
  """Normalizes x across its last axis and applies scale gamma and shift beta."""
  raise NotImplementedError('layer_norm')


def mlp(block_params: BlockParams, x: jax.Array) -> jax.Array:
  """Computes jax.nn.gelu(x @ w_up, approximate=False) @ w_down."""
  raise NotImplementedError('mlp')


def transformer_block(
    block_params: BlockParams,
    x: jax.Array,
    n_heads: int,
    eps: float,
    mask: jax.Array,
) -> jax.Array:
  """Runs one pre-norm attention residual followed by one pre-norm MLP residual."""
  raise NotImplementedError('transformer_block')


def forward_single(
    params: Params, ids: jax.Array, cfg: TransformerConfig
) -> jax.Array:
  """Maps one token sequence ids of shape (T,) to logits of shape (T, V).

  Embed ids, scan transformer_block over params['blocks'] using jax.lax.scan,
  apply the final layer norm, and project with wte.T (tied) or lm_head (untied).
  """
  raise NotImplementedError('forward_single')


def forward(
    params: Params, ids: jax.Array, cfg: TransformerConfig
) -> jax.Array:
  """Maps a batch of token IDs (B, T) to logits (B, T, V) using jax.vmap."""
  raise NotImplementedError('forward')


def forward_unrolled_reference(
    params: Params, ids: jax.Array, cfg: TransformerConfig
) -> jax.Array:
  """Reference single-sequence forward pass using a plain Python for loop."""
  raise NotImplementedError('forward_unrolled_reference')


# 2.4: Parameter and forward-FLOP audit plus causality verification.
def expected_params(cfg: TransformerConfig) -> dict[str, int]:
  """Returns {'nonemb', 'embeddings', 'total'} exact bias-free param counts."""
  raise NotImplementedError('expected_params')


def forward_flops(
    cfg: TransformerConfig,
    batch_size: int,
    seq_len: int,
    include_unembed: bool = True,
) -> int:
  """Returns exact dense forward matmul FLOPs (2 * M * N * K) for (B, T).

  Counts QKV, Q @ K^T, P @ V, W_o, MLP up/down, and optionally unembedding.
  Reject nonpositive batch_size or seq_len with ValueError.
  """
  raise NotImplementedError('forward_flops')


def check_causality(
    params: Params,
    ids: jax.Array,
    cfg: TransformerConfig,
    perturb_pos: int,
) -> float:
  """Alters ids[:, perturb_pos] and returns max |diff| in logits[:, :perturb_pos].

  Reject out-of-range perturb_pos with ValueError. Return 0.0 when
  perturb_pos == 0.
  """
  raise NotImplementedError('check_causality')


def attention_crossover_len(cfg: TransformerConfig) -> int:
  """Returns T where dense attention FLOPs equal projection + MLP FLOPs."""
  raise NotImplementedError('attention_crossover_len')
