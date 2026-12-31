# Lecture 17 · Supervised fine-tuning, chat templates and LoRA

Turn a pretrained next-token predictor into an instruction-following assistant
using the same pure JAX machinery: serialize chat turns with atomic role tokens,
mask the loss strictly to assistant tokens (including the closing stop token),
attach low-rank LoRA adapters as a separate pytree, compare full fine-tuning
with LoRA, and judge checkpoints with a deterministic held-out harness. A CPU is
enough. All tests use tiny local examples or abstract shapes.

## Run the lab

Edit [the starter](exercises.py), keeping the signatures intact. Add imports as
needed, including `import jax.numpy as jnp`. The [tests](lab_test.py) default to
[the reference](solutions.py). **Set `LAB_STARTER=1` to check your own code**;
unfinished exercises raise `NotImplementedError`. Start with `ChatMaskTest`,
then try `LoraPytreeTest`, `SftTrainTest` and `SftEvalTest`. Those four core
classes cover the in-class functions only. The after-class functions have their
own classes — `ChatMaskStretchTest`, `LoraPytreeStretchTest`,
`SftTrainStretchTest` and `SftEvalStretchTest` — so each core class can pass
before you start the stretch work.

**Standalone** (Python 3.11 or 3.12): from this directory in a fresh virtual
environment, install [the dependencies](requirements.txt) and run:

```shell
python -m pip install -r requirements.txt
python -m pytest lab_test.py
LAB_STARTER=1 python -m pytest lab_test.py::ChatMaskTest
LAB_STARTER=1 python -m pytest lab_test.py::ChatMaskStretchTest
LAB_STARTER=1 python -m pytest lab_test.py
```

**Source checkout**: if your copy includes a `BUILD` file, use the hermetic test
commands at the top of that file instead of installing packages.

## 17.1 · Chat template formatter and masked SFT loss

Core (`ChatMaskTest`): implement `encode_chat_turns`,
`format_generation_prompt`, `pad_sft_batch` and `masked_sft_loss`. Append
`special_ids['im_start']` and `special_ids['im_end']` directly as atomic integer
IDs rather than passing tag strings through the text tokenizer. Supervise every
assistant turn's content tokens and its closing `<|im_end|>` token (not the role
header or trailing newline). Shift by one (`logits[:, :-1]`, `ids[:, 1:]`,
`token_mask[:, 1:]`), compute cross-entropy in FP32, and guard against all-zero
masks by dividing by `max(sum(shift_mask), 1.0)`.

After class (`ChatMaskStretchTest`): implement `packed_causal_and_loss_mask` to
build the `[T, T]` block-diagonal causal attention mask and `[T - 1]`
cross-boundary-safe loss mask from `segment_ids`.

## 17.2 · LoRA pytree adapters, scaling and weight merging

Core (`LoraPytreeTest`): implement `init_lora_tree`, `lora_linear`,
`count_lora_params`, `lora_memory_budget` and `merge_lora_tree`. Walk
`base_params` with `jax.tree_util.tree_flatten_with_path` and select targeted 2D
`(d_in, d_out)` or stacked 3D `(L, d_in, d_out)` weights by key name. Initialize
`A ~ N(0, 1 / d_in)` (with a distinct key per leaf and per stacked layer) and
`B = 0` in FP32 so `ΔW = 0` at step 0 while `∂L/∂B ≠ 0`. Compute
`x @ w_base + (alpha / rank) * ((x @ a) @ b)` so you never materialize `A @ B`
during training.

After class (`LoraPytreeStretchTest`): implement `unmerge_lora_tree` and check
the small BF16 round-trip drift after merging and unmerging.

## 17.3 · Split-pytree SFT loop: full fine-tuning vs LoRA

Core (`SftTrainTest`): implement `make_sft_optimizer`, `lora_train_step`,
`full_train_step` and `effective_delta_norm`. Differentiate only `lora_params`
in `lora_train_step` so every frozen base leaf stays bit-identical. Compare both
paths in weight space via the global Frobenius norm `√(∑ ‖ΔW‖_F²)`.

After class (`SftTrainStretchTest`): implement `partitioned_optax_train_step`
using `optax.partition` and `optax.set_to_zero()` to freeze base weights while
updating LoRA adapters and split-out new special-token embedding rows.

## 17.4 · Deterministic held-out evaluation harness and bootstrap CI

Core (`SftEvalTest`): implement `normalize_answer`, `detect_ngram_leakage`,
`summarize_eval` and `paired_bootstrap_ci`. Track exact match and clean EOS stop
rate separately, flag shared normalized n-grams between train and eval prompts,
and use an explicit JAX PRNG key for reproducible paired bootstrap intervals.

After class (`SftEvalStretchTest`): implement `retention_perplexity` on held-out
pretraining tokens to measure forgetting.
