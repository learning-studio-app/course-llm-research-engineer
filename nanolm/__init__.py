"""NanoLM: integrated pure-JAX language model evolving across the course.

Modules:
  tokenizer: Byte-level BPE tokenizer trained on the bundled public-domain text.
  model: Modern pre-norm Transformer (RMSNorm, RoPE, QK-Norm, SwiGLU, GQA, KV cache).
  train: Shifted-CE + z-loss jitted training loop, AdamW, held-out eval, checkpoints.
  serve: Cached and uncached autoregressive decoding with exact parity checks.
"""

from .model import (
    KVCache,
    NanoLMConfig,
    count_params,
    forward,
    forward_cached_step,
    init_kv_cache,
    init_params,
    prefill_cache,
    rms_norm,
    rope_cos_sin,
)
from .serve import (
    generate,
    generate_uncached,
    verify_decode_parity,
)
from .tokenizer import (
    BPETokenizer,
    load_corpus,
    split_corpus,
    train_bpe,
)
from .train import (
    TrainConfig,
    TrainState,
    eval_loss,
    init_train_state,
    load_checkpoint,
    make_train_step,
    multi_seed_train,
    save_checkpoint,
    shifted_ce_and_z_loss,
    train_model,
)

__all__ = [
    'BPETokenizer',
    'KVCache',
    'NanoLMConfig',
    'TrainConfig',
    'TrainState',
    'count_params',
    'eval_loss',
    'forward',
    'forward_cached_step',
    'generate',
    'generate_uncached',
    'init_kv_cache',
    'init_params',
    'init_train_state',
    'load_checkpoint',
    'load_corpus',
    'make_train_step',
    'multi_seed_train',
    'prefill_cache',
    'rms_norm',
    'rope_cos_sin',
    'save_checkpoint',
    'shifted_ce_and_z_loss',
    'split_corpus',
    'train_bpe',
    'train_model',
    'verify_decode_parity',
]
