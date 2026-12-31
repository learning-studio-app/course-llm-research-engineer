"""Cached and uncached autoregressive decoding with exact parity checks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from .model import (
    NanoLMConfig,
    forward,
    forward_cached_step,
    prefill_cache,
)


class DecodeParityResult(NamedTuple):
  """Comparison between KV-cached and full uncached autoregressive decode."""

  cached_ids: list[int]
  uncached_ids: list[int]
  max_logit_diff: float
  tokens_match: bool


def _sample_next_token(
    logits: jax.Array,
    temperature: float,
    key: jax.Array | None,
) -> jax.Array:
  """Selects next token IDs of shape (B,) via greedy argmax or sampling."""
  if temperature <= 0.0:
    return jnp.argmax(logits, axis=-1).astype(jnp.int32)
  if key is None:
    raise ValueError('key is required when temperature > 0.0')
  scaled = logits.astype(jnp.float32) / float(temperature)
  return jax.random.categorical(key, scaled, axis=-1).astype(jnp.int32)


def _as_batch_prompt(prompt_ids: Sequence[int] | jax.Array) -> jax.Array:
  arr = jnp.asarray(prompt_ids, dtype=jnp.int32)
  if arr.ndim == 1:
    arr = arr[None, :]
  if arr.ndim != 2 or arr.shape[1] == 0:
    raise ValueError(f'Expected non-empty 1D or 2D prompt, got shape {arr.shape}')
  return arr


def generate(
    params: dict[str, Any],
    prompt_ids: Sequence[int] | jax.Array,
    cfg: NanoLMConfig,
    max_new_tokens: int,
    temperature: float = 0.0,
    key: jax.Array | None = None,
    return_logits: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  """Autoregressively decodes using the per-layer KV cache."""
  prompt = _as_batch_prompt(prompt_ids)
  bsz, prompt_len = prompt.shape
  if prompt_len + max_new_tokens > cfg.max_seq_len:
    raise ValueError(
        f'prompt_len ({prompt_len}) + max_new_tokens ({max_new_tokens}) '
        f'exceeds cfg.max_seq_len ({cfg.max_seq_len})'
    )

  prefill_logits, cache, pos = prefill_cache(params, prompt, cfg)
  step_fn = jax.jit(forward_cached_step, static_argnums=(4,))

  generated: list[jax.Array] = []
  step_logits: list[jax.Array] = []
  next_logits = prefill_logits[:, -1, :]

  for step in range(max_new_tokens):
    step_logits.append(next_logits)
    step_key = jax.random.fold_in(key, step) if key is not None else None
    next_tok = _sample_next_token(next_logits, temperature, step_key)
    generated.append(next_tok)
    if step + 1 < max_new_tokens:
      out_logits, cache = step_fn(
          params, next_tok[:, None], pos, cache, cfg
      )
      next_logits = out_logits[:, 0, :]
      pos += 1

  if generated:
    new_tokens = jnp.stack(generated, axis=1)
    full_seq = jnp.concatenate([prompt, new_tokens], axis=1)
  else:
    full_seq = prompt

  if return_logits:
    stacked_logits = (
        jnp.stack(step_logits, axis=1)
        if step_logits
        else jnp.zeros((bsz, 0, cfg.vocab_size), dtype=prefill_logits.dtype)
    )
    return full_seq, stacked_logits
  return full_seq


def generate_uncached(
    params: dict[str, Any],
    prompt_ids: Sequence[int] | jax.Array,
    cfg: NanoLMConfig,
    max_new_tokens: int,
    temperature: float = 0.0,
    key: jax.Array | None = None,
    return_logits: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  """Reference autoregressive decoder that recomputes the full forward pass."""
  seq = _as_batch_prompt(prompt_ids)
  bsz, prompt_len = seq.shape
  if prompt_len + max_new_tokens > cfg.max_seq_len:
    raise ValueError(
        f'prompt_len ({prompt_len}) + max_new_tokens ({max_new_tokens}) '
        f'exceeds cfg.max_seq_len ({cfg.max_seq_len})'
    )

  step_logits: list[jax.Array] = []
  for step in range(max_new_tokens):
    logits = forward(params, seq, cfg)[:, -1, :]
    step_logits.append(logits)
    step_key = jax.random.fold_in(key, step) if key is not None else None
    next_tok = _sample_next_token(logits, temperature, step_key)
    seq = jnp.concatenate([seq, next_tok[:, None]], axis=1)

  if return_logits:
    stacked_logits = (
        jnp.stack(step_logits, axis=1)
        if step_logits
        else jnp.zeros((bsz, 0, cfg.vocab_size), dtype=jnp.float32)
    )
    return seq, stacked_logits
  return seq


def verify_decode_parity(
    params: dict[str, Any],
    prompt_ids: Sequence[int] | jax.Array,
    cfg: NanoLMConfig,
    max_new_tokens: int = 8,
    temperature: float = 0.0,
    key: jax.Array | None = None,
) -> DecodeParityResult:
  """Verifies exact token and logit parity between cached and uncached decode."""
  cached_seq, cached_logits = generate(
      params,
      prompt_ids,
      cfg,
      max_new_tokens=max_new_tokens,
      temperature=temperature,
      key=key,
      return_logits=True,
  )
  uncached_seq, uncached_logits = generate_uncached(
      params,
      prompt_ids,
      cfg,
      max_new_tokens=max_new_tokens,
      temperature=temperature,
      key=key,
      return_logits=True,
  )
  cached_list = [int(x) for x in cached_seq[0]]
  uncached_list = [int(x) for x in uncached_seq[0]]
  max_diff = (
      float(jnp.max(jnp.abs(cached_logits - uncached_logits)))
      if max_new_tokens > 0
      else 0.0
  )
  return DecodeParityResult(
      cached_ids=cached_list,
      uncached_ids=uncached_list,
      max_logit_diff=max_diff,
      tokens_match=(cached_list == uncached_list),
  )
