# Project 5 · Specialize it

**When:** after Lecture 20. **Time:** about 6 hours. **Needs:** a laptop CPU.

Until now your model only continued text. Now you post-train it to do one job:
in a chat format, reply to a short word with the word reversed. The job is
small enough to learn on a CPU in minutes, and a program can check every answer.

The data is made by code, and it is sloppy on purpose. In about half of the
demonstrations the reply only copies the word. A model that imitates this data
learns both behaviours. You then use DPO and GRPO to pick the right one, and
you measure what each stage makes the model forget.

The first half of the file is your Project 1 model, provided. Your work starts
at the heading "Project 5".

## Before you start

Copy this folder into your own workspace, then from your copy:

```shell
python -m pip install -r requirements.txt
LAB_STARTER=1 python -m pytest lab_test.py::ChatTest
```

Work in [exercises.py](exercises.py). The [tests](lab_test.py) check the
[reference](solutions.py) unless `LAB_STARTER=1` is set. Try each part before
you open the reference. The tests use very small models and take one or two
minutes in total.

The tests use the Project 1 model, so this project stands alone. If you finished
Projects 2 to 4, you may run your own model in `run.py` instead, behind the same
functions. It must use a byte tokenizer (`prepare_corpus(text, 256)`). If its
weight matrices have other names, change `LORA_TARGETS` and `lora_forward`.

Three things are provided, and it pays to read them first:

- `train(trainable, loss_fn, data, steps, lr)` is the only training loop for SFT,
  LoRA and DPO. It updates `trainable` and nothing else.
- `sample_completions` generates a reply for each word and marks the generated
  tokens.
- The task: `make_words`, `sft_examples`, `wrong_answer` and
  `preference_batches`.

## Part 1 · Chat format, masked loss, checker (1 hour 30 minutes, `ChatTest`)

- `add_special_tokens` adds three rows to the embedding table: start of turn,
  end of turn and padding. The old rows must not change.
- `encode_chat` writes one exchange as tokens and marks the reply, including its
  closing `<|im_end|>`. Text is spelled one byte per token.
- `make_batch` pads, shifts by one and keeps the mask aligned with the targets.
- `masked_loss` averages the loss over reply tokens only. `sft_loss` applies it
  to the model.
- `check_answer` returns 1.0 for the exact reversal followed by `<|im_end|>`.
  Everything else is 0.0.

One test replaces every prompt and padding target with another token. The loss
must stay the same to the last bit, and the gradient at those positions must be
exactly zero.

## Part 2 · LoRA (1 hour, `LoRATest`)

Write `lora_init`, `lora_linear`, `apply_lora` and `train_lora`, as in Lab 17.
With `b` at zero the model must not change at all. Merged weights and separate
adapters (`lora_forward`, provided) must give the same logits. Training must
leave the base weights untouched.

**Write down before Part 3:** half of the demonstrations copy the word. What
share of held-out words will the model get right after SFT? Will LoRA or full
fine-tuning forget more of the pretraining text, and by how much?

## Part 3 · DPO (1 hour, `DPOTest`)

Each pair has the same prompt with a right reply and a wrong one. The wrong one
is a copy of the word, or a reversal with one letter changed.

- `sequence_logprobs` sums the log-probabilities of the reply tokens.
- `dpo_loss` returns the loss and one margin per pair. The reference model gets
  no gradient.
- `preference_accuracy` is the share of pairs where the right reply is more
  probable.
- `train_dpo` trains new LoRA adapters against the frozen SFT model. Compute the
  reference log-probabilities once, before training.

Before you code, work out the loss when β goes to 0, and when β is very large
and the margin has the wrong sign. The test checks both.

## Part 4 · GRPO with a reward you can check (1 hour 30 minutes, `GRPOTest`)

- `grpo_advantages` standardizes the rewards inside each group. A group whose
  rewards are all equal gives exact zeros.
- `grpo_loss` is the clipped ratio objective plus a KL penalty toward the
  reference.
- `train_grpo` is the loop: sample a group for each prompt, score every reply
  with `check_answer`, and take one step.

**Write down before you run it:** what is the mean reward of the first step?
Can GRPO improve a word for which all 8 samples are wrong?

## Part 5 · What did it forget? (30 minutes, `ForgettingTest`)

`stage_report` scores each stage twice: task accuracy on held-out words, and
bits per byte on the held-out pretraining text from Project 1. `forgotten_bpb`
is the increase over the pretrained model.

Now run the whole project:

```shell
python run.py
```

Inside the course folder it uses the bundled `nanolm/corpus.txt`. Elsewhere,
pass `--text path/to/corpus.txt`. It writes `out/results.json`.

The model has 117,568 parameters. The LoRA adapters of rank 8 have 18,432.
With the reference and seed 0, on a shared 4-core cloud CPU, the run took
3 minutes. Each stage is listed with its accuracy on 200 unseen words, its
preference accuracy and its bits per byte:

- Pretrained: 0.00, 0.53 and 3.38.
- Full SFT (1200 steps): 0.45, 0.74 and 11.26.
- LoRA SFT (1500 steps): 0.07, 0.59 and 7.33.
- Full SFT, then DPO (100 steps): 0.98, 0.99 and 10.19.
- Full SFT, then GRPO (150 steps): 1.00, 1.00 and 11.99. The sampled reward
  rose from 0.37 to 0.95.

LoRA SFT starts from the pretrained model. DPO and GRPO both start from the
full SFT model, so you can compare them.

What to read in these numbers:

- SFT copied its data: fewer than half of the greedy answers are right.
- Full SFT forgot a lot. The pretraining text went from 3.38 to over 11 bits per
  byte, which is worse than a uniform guess over bytes (8 bits).
- LoRA forgot less, but it also learned much less of the task. This is not a
  free lunch.
- One seed is not a result. Seeds 1 and 2 gave SFT 0.45 and 0.35, LoRA 0.16 and
  0.06, DPO 0.97 and 0.76, and GRPO 1.00 and 0.74.

Your numbers will differ a little.

## Part 6 · Report (30 minutes)

Write one page, `report.md`:

1. Your predictions from Parts 2 and 4, the results, and why they differ.
2. The table of stages from `results.json`, for three seeds (`--seed`).
3. Where DPO and GRPO got their information. One used pairs that you wrote in
   advance, and the other used the model's own samples. What does that change?
4. One comparison of your own, for example `--copy-rate 0.7`, `--rank 2` or
   fewer GRPO steps. Change one thing and say what the result does not show.
5. One way your checker or your data could mislead you.

## Done when

- `LAB_STARTER=1 python -m pytest lab_test.py` passes.
- `report.md` has all five items, and every number comes from `results.json`.

**Going further:**

- Mix pretraining text into the SFT batches. How little of it stops most of the
  forgetting, and what does it cost in accuracy?
- Start GRPO from the DPO model.
- Change the reward to give 0.5 for the right length. Watch what the model
  learns first.
- Raise the GRPO learning rate to 3e-2. On the small test task this drove the
  reward to zero. Find out why from the sampled replies.
