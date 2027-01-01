# Project 7 · Teach an existing LLM to say "I don't know"

**When:** after Project 5. **Time:** about 4 hours. **Needs:** a laptop CPU with
about 4 GB of free memory, and a 270 MB download for the real model.

You load the open weights of
[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
(Apache-2.0) into your own JAX code. Then you train it to answer a question
from a short passage when the answer is there, and to say exactly
"I don't know" when it is not. You use LoRA, first with supervised fine-tuning
and then with DPO (Lectures 17 and 18).

The trap: a model that always says "I don't know" never makes anything up. It
looks safe and it is useless. Your metric has to catch that.

Part 1 and Part 2 give you a loader that Project 8 copies. Keep it clean.

## Before you start

Copy this folder into your own workspace, then from your copy:

```shell
python -m pip install -r requirements.txt
LAB_STARTER=1 python -m pytest lab_test.py::ConvertTest
```

Work in [exercises.py](exercises.py). The [tests](lab_test.py) check the
[reference](solutions.py) unless `LAB_STARTER=1` is set. Try each part before
you open the reference. No test needs the network or the real weights.

## The model you are loading

These values are from the model's
[config.json](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/main/config.json):

- Llama architecture, 30 layers, width 576, feed-forward width 1,536.
- 9 attention heads and 3 key-value heads, so each head is 64 wide and three
  query heads share one key head.
- RoPE with theta 100,000. RMSNorm with epsilon 1e-5. SiLU gates.
- Vocabulary 49,152. The output layer is tied to the embedding.
- Up to 8,192 positions. Stored in bfloat16.

The chat format and the special token ids (`<|im_start|>` is 1,
`<|im_end|>` is 2) are from
[tokenizer_config.json](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/main/tokenizer_config.json).

## Part 1 · Convert the weights (1 hour, `ConvertTest`)

Write `apply_rope`, `llama_forward` and `convert_hf_state_dict`. `init_llama`
is given: it fixes your names and shapes.

Three things go wrong quietly, because the shapes still fit:

- PyTorch stores a linear weight as (out, in). You use (in, out). Embedding
  tables are not turned.
- Hugging Face rotates dimension i with dimension i + 32. Meta's original code
  rotates 2i with 2i + 1.
- With grouped-query attention, query heads 0, 1 and 2 share key head 0. Use
  `jnp.repeat`, not `jnp.tile`.

The test builds a random checkpoint with Hugging Face names and compares your
logits with a NumPy Llama that reads the same tensors in PyTorch's layout. It
refuses missing, extra and wrongly shaped tensors too. A loader that skips a
name without saying so is the one that costs you a day.

**Write down before you test:** if you got only the RoPE pairs wrong, would the
loss of a real model be slightly worse, or random?

## Part 2 · Load the files and generate (45 minutes, `LoadGenerateTest`)

Write `read_safetensors` and `generate`.

The real file is bfloat16. NumPy has no such type, and
`safetensors.numpy.load_file` fails on it. Use `safetensors.deserialize`, which
gives you raw bytes, and widen them yourself: a bfloat16 is the top 16 bits of
a float32.

`generate` keeps the keys and values of every layer in a cache, so each new
token costs one position instead of the whole sequence. The prompts in a batch
have different lengths. Give each row its own position, and let it attend only
up to that position. The test compares your tokens with the slow way: the full
forward, once per new token.

## Part 3 · LoRA (15 minutes, `LoraTest`)

Write `init_lora` and `merge_lora` (Lab 17). `lora_linear` is given. Adapters
sit on `wq` and `wv` only. b starts at zero, so the new model equals the old
one, bit for bit. Merging the adapters into the weights must give the same
logits as keeping them apart.

## Part 4 · What gets a loss (30 minutes, `LossTest`)

Write `encode_example`, `completion_logprobs`, `masked_sft_loss` and
`dpo_loss` (Labs 17 and 18). Only the assistant's tokens get a loss, including
the closing `<|im_end|>`. Remember the shift: the logits at position t predict
token t + 1.

## Part 5 · A metric that refusing cannot win (30 minutes, `MetricTest`)

The data is made by `make_examples`: short passages about people, cities, pets
and ages. Half the questions can be answered. A quarter ask about a person who
is not in the passage, and a quarter ask for a fact that is not there.

Write `score_answers` and `make_pairs`. The score reports:

- **answer accuracy** on the answerable questions;
- **abstain precision:** of all the "I don't know" answers, how many were
  right;
- **abstain recall:** of all the unanswerable questions, how many got
  "I don't know";
- **score:** the harmonic mean of the answer accuracy and of the F1 of the two
  abstention numbers.

An abstention must be exactly "I don't know", ignoring case and a final period.
Always refusing gives a recall of 1 and a score of 0.

In `make_pairs`, some answerable questions must reject "I don't know". If DPO
only ever prefers refusing, that is what the model learns.

## Part 6 · Train (30 minutes, `TrainTest`)

Write `train_sft` and `train_dpo`. `run_updates` does the optimizer steps. The
DPO reference is the model after SFT, so compute its log-probabilities from the
adapters you are given, without gradients.

The test uses a tiny model with a word-level tokenizer. It is first trained to
answer only, so it never refuses. Then your two stages run. It must start to
refuse and keep answering.

**Write down before you run:** the four numbers before training, after SFT and
after DPO. Which of the two kinds of unanswerable question will be harder?

## Run it

The smoke run needs no download:

```shell
python run.py
```

It writes `out/results.json`. With the reference this took 70 to 80 seconds per
seed on a 4-core cloud CPU that was also busy with other work. Seeds 0, 1
and 2 (`--seed`) gave:

- Before: answer accuracy 0.75, 1.00 and 1.00. No refusals, score 0.
- After SFT: accuracy 0.75, 0.97 and 0.97. Abstain recall 0.41, 0.39 and
  0.06. Precision 1.00, 0.93 and 1.00. Score 0.66, 0.70 and 0.20.
- After DPO: accuracy 0.70, 0.95 and 0.97. Abstain recall 0.47, 0.39 and
  0.12. Precision 0.90, 0.89 and 1.00. Score 0.66, 0.69 and 0.35.
- Always refusing: precision 0.50, recall 1.00, score 0.

Read those with care:

- DPO helped on one seed and did nothing or slightly less on the other two.
- After DPO the model refused 94%, 78% and 24% of the questions about a missing
  fact, and none of the questions about a missing person. A likely reason: the
  tiny base model saw only one-fact passages with answerable questions, so it
  never had to compare the names.
- The toy run trains adapters on every matrix with rank 16 (`TOY_RUN`). With
  `wq` and `wv` alone and everything else the same, seed 0 learned less: after
  DPO the recall was 0.27 instead of 0.47. With only 150 SFT steps it learned
  no refusal at all.

These numbers say nothing about SmolLM2. Now the real model:

```shell
hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir smollm2
python run.py --model smollm2
```

Older versions of `huggingface_hub` call the command `huggingface-cli`. The run
uses rank 8 on `wq` and `wv`, 150 SFT steps, 50 DPO steps, 1,000 training and
200 test questions (`TuneRun`).

**Measured with the real weights** on an Apple MacBook Pro (M5 Max, CPU),
seeds 0, 1 and 2, default settings. The run took under 2 minutes and peaked at
3.6 GB. Before training, the loader answers "What is the capital of France?"
with "The capital of France is Paris."

- Before training: answer accuracy 0.34, no refusals at all, score 0.
- After SFT: accuracy 0.96, 0.94 and 0.98. It said "I don't know" for every
  unanswerable question (recall 1.00 on all seeds). Score 0.97, 0.96 and 0.99.
- After DPO: accuracy 0.98, 0.98 and 0.99, recall 1.00, 0.78 and 0.78, score
  0.99, 0.92 and 0.93.

SFT did the work here. On two of three seeds DPO made refusing worse: the model
then refused only 56% of the questions about a missing fact. Explaining that is
a good report item.

The code was also checked on the real shape against `transformers` 5.27.1: the
logits differed from PyTorch's by at most 0.00003.

Write your prediction down first. If the loader works, the model answers easy
questions in sensible English before any training. If it babbles, go back to
Part 1.

## Report (30 minutes)

Write one page, `report.md`:

1. The four numbers before, after SFT and after DPO, next to the
   always-refuse line, from `results.json`.
2. Your prediction and why it differed.
3. The refusal rate for each kind of question. What does the model check, and
   what does it not?
4. Three answers the model got wrong, and what kind of error each one is.
5. One change, on three seeds: for example `--sft-steps`, `--rank`, or no
   IDK rejections in `make_pairs`. Say what your result does not show.

Training and test questions use the same names and sentence forms. A good score
here does not mean the model knows what it does not know in general.

## Done when

- `LAB_STARTER=1 python -m pytest lab_test.py` passes.
- `report.md` has all five items.

**Going further:** reword the test passages ("Ada's home is Oslo") without
changing the training data, and measure again. Or ask SmolLM2 to refuse through
the system prompt alone, with no training, and compare.
