# NanoLM — Integrated Pure-JAX Course Codebase

`nanolm/` is the runnable, self-contained pure-JAX language model that ties
together the progression taught across Lectures 01–24. Unlike the isolated
per-lecture unit exercises in `labs/lecture_01..24/`, `nanolm/` chains every
component end-to-end on real text with strictly held-out evaluation and
disk-backed checkpoint parity.

## Modules and Course Mapping

| Module | Course Phase | What it implements |
|---|---|---|
| `corpus.txt` | Foundations | Bundled ~10 KB public-domain prose corpus split into deduplicated, disjoint train and held-out validation paragraphs. |
| `tokenizer.py` | Phase 1 (L01) | Lossless byte-level BPE (`train_bpe`, `BPETokenizer`) with deterministic tie-breaking and JSON serialization. |
| `model.py` | Phases 1–2 (L02, L07) | Modern pre-norm Transformer executed via `jax.lax.scan`: FP32-safe RMSNorm, RoPE, QK-Norm, SwiGLU, GQA, and stacked per-layer `KVCache`. |
| `train.py` | Phases 1–4, 6 (L03–L06, L16, L24) | Shifted-logit cross-entropy + raw-LSE z-loss, AdamW with name-based matrix decay mask (never decaying stacked 1D gains), cosine warmup schedule, gradient clipping, multi-seed held-out evaluation, and `.npz` serialize/restore with finite-leaf checks. |
| `serve.py` | Phase 6 (L21–L22) | Prefill + KV-cached autoregressive decoding (`generate`), full-recompute reference decoding (`generate_uncached`), and exact logit/token parity verification (`verify_decode_parity`). |
| `checkpoints_test.py` | End-to-end | Verifies real-text BPE compression, Transformer causality & shifted CE, held-out val loss drop across 2 seeds, greedy + sampled cached/uncached parity, and bitwise checkpoint restore + NaN rejection. |

## Running the Phase Checkpoints

**Standalone** (Python 3.11 or 3.12 with `jax` and `numpy` installed):

```shell
python -m pytest nanolm/checkpoints_test.py
```

Or from inside `nanolm/`:

```shell
python -m pytest checkpoints_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.
