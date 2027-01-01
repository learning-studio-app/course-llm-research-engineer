# Project 2 · The modern block

**When:** after Lecture 8. **Time:** about 6 hours. **Needs:** a laptop CPU and
your Project 1 code.

You keep the model from Project 1 and change its inside: RMSNorm, RoPE, SwiGLU,
grouped-query attention (GQA) and QK-Norm. Each one is a field of
`ModelConfig`, and the defaults still give Project 1, bit for bit. Then you
compare the pieces at equal parameter count, try the Muon optimizer and fit a
small scaling law of your own.

The function names of Project 1 stay. Project 3 starts from this file.

## Before you start

Copy this folder into your own workspace, then from your copy:

```shell
python -m pip install -r requirements.txt
LAB_STARTER=1 python -m pytest lab_test.py::NormAndMlpTest
```

Work in [exercises.py](exercises.py). The [tests](lab_test.py) check the
[reference](solutions.py) unless `LAB_STARTER=1` is set. Try each part before
you open the reference.

The starter holds the Project 1 code you keep: tokenizer, data, baselines,
training, saving and generation. `init_params`, `forward` and `predict_cost`
are empty again, because you must change them. Paste your Project 1 versions in
first, then extend them. Lab 07 and Lab 06 have most of the new pieces.

New fields, all provided:

- `ModelConfig`: `norm` ('layernorm' or 'rmsnorm'), `positions` ('learned',
  'rope' or 'none'), `mlp` ('gelu' or 'swiglu'), `n_kv_heads` (None means
  `n_heads`; read `cfg.kv_heads`), `qk_norm` and `rope_base`. The old
  `use_positions=False` still switches positions off, whatever the kind.
- `RunConfig`: `optimizer` ('adamw' or 'muon') and `muon_lr`.
- `modern_config(vocab_size)` turns everything on.

Use these parameter names, because later projects rely on them: `w_gate`,
`w_up`, `w_down`, `q_norm_g` and `k_norm_g` (shape (n_layers, head_dim)).
RMSNorm keeps `ln1_g`, `ln2_g` and `ln_f_g` and has no `_b` entries.

## Part 1 · RMSNorm and SwiGLU (30 minutes, `NormAndMlpTest`)

Write `rms_norm` and `swiglu`. RMSNorm divides by the root of the mean square.
It does not subtract the mean. Take the mean in float32 and return the input's
dtype.

## Part 2 · Rotary positions (45 minutes, `RopeTest`)

Write `apply_rope`, with the half-split pairing of Lab 07. The test shifts all
positions by 37 and expects the same q·k scores. Make sure you can say why
before you run it.

## Part 3 · Grouped-query attention (45 minutes, `AttentionTest`)

Write `grouped_attention`. Each group of query heads shares one key-value head.
With as many key-value heads as query heads it is ordinary multi-head
attention.

## Part 4 · One model with switches (1 hour, `ModelTest`)

Extend `init_params` and `forward`.

- With default fields the parameters must be exactly those of Project 1. Draw
  `w_gate` from its own key, so that the other matrices do not change.
- Apply QK-Norm before the rotation.
- Create only the parameters the configuration uses. There is no `wpe` with
  RoPE.

Also load your Project 1 `run.npz` with `load_run`. It should evaluate to the
number you reported.

## Part 5 · Equal size (45 minutes, `CostTest`)

A smaller model that loses proves little. A larger one that wins proves little
too.

- `predict_cost` must stay exact for every setting, including the optimizer
  state.
- `match_d_ff` finds the MLP width that hits a parameter count. Plain SwiGLU
  ends at two thirds of the GELU width.
- `ablation_ladder` adds RMSNorm, RoPE, SwiGLU, GQA and QK-Norm one after the
  other, each at the size of the baseline.

**Write down before you run the ladder:** which rung helps most, and which one
could hurt?

## Part 6 · Muon (1 hour, `MuonTest`)

Write `newton_schulz` and `muon`. Muon replaces each matrix's momentum by a
nearly orthogonal matrix. It is used only for the hidden matrices
(`MATRIX_KEYS`). Embeddings and norm gains stay on AdamW; `make_optimizer`
already does that split.

## Part 7 · Your own scaling law (30 minutes, `ScalingTest`)

Write `fit_power_law` for L(N) = E + A·N^(−alpha). For a fixed alpha the
model is linear in E and A, so a search over alpha is enough.

Three points and three unknowns always fit. So the fit proves nothing until it
predicts a fourth point.

**Write down before you run:** will the fourth model land above or below the
prediction?

## Part 8 · Run and report (45 minutes)

```shell
python run.py --compare --scaling --p1-run path/to/your/p1/out/run.npz
```

Inside the course folder the default text is the bundled `nanolm/corpus.txt`.
Elsewhere, add `--text`. Without flags, `run.py` trains the Project 1 model and
the modern model once. It writes `out/results.json` and `out/run.npz`. Keep the
second file for Project 3.

### What the reference measured

Bundled text (5406 training tokens), 2 layers, d_model 64, 600 steps, on a
shared 4-core CPU. Without flags the run took 70 seconds and with `--scaling`
7 minutes. With `--compare --scaling` it took 26 minutes while the machine was
very busy. On an idle machine expect less.

Bits per byte, lower is better. Baselines: uniform 5.61, unigram 4.05, bigram
3.25.

**The ladder**, loss at the last step, mean of three seeds, about 122,000
parameters each. "Better" or "worse" means all three seeds agree with each
other, against the rung above.

- Project 1 baseline: 3.235.
- + RMSNorm: 3.249. Worse, by 0.01 to 0.02.
- + RoPE: 3.165. Better, by 0.07 to 0.10.
- + SwiGLU: 3.166. Unclear.
- + GQA: 3.146. Unclear.
- + QK-Norm: 3.408. Worse, by 0.25 to 0.29.

Do not conclude that QK-Norm is bad. On this tiny text every model overfits
long before step 600. The modern model reached 3.22 around step 350 and then
rose to 3.36, while its training loss kept falling. A change that speeds up
learning then looks worse at the end.

So we ran the ladder again with `--steps 300`:

- Baseline 3.326, RMSNorm 3.340 (worse), RoPE 3.237 (better).
- SwiGLU 3.324: now worse than the rung above on all seeds.
- GQA 3.292: better than the rung above.
- QK-Norm 3.320: worse than the rung above, and unclear against the baseline.

Only two results hold at both lengths: RoPE helps and RMSNorm costs a little.
The verdicts for SwiGLU, GQA and QK-Norm depend on when you stop. Three seeds
on 8 kilobytes cannot settle them. Use `--text` with a larger public-domain
book for a clearer result. We have not run that, so we do not know what it
shows.

**Optimizers**, modern model, three seeds: last step, and the lowest loss on the
way.

- AdamW at 1e-3: 3.408 at the end, 3.244 at the lowest.
- AdamW at 3e-3: 4.560, 3.198.
- Muon at 1e-3: 3.397, 3.383.
- Muon at 1e-2: 3.874, 3.449.

Muon did not win here: its lowest point was clearly behind AdamW's. We tried
only two rates each, and had no separate data to choose between them. In the
setup of `MuonTest`, on a far more repetitive text, Muon does learn quickly.

**Scaling law**, modern model, lowest loss of each run, mean of three seeds:

- 32,256 parameters (d_model 32): 3.405.
- 65,376 (d_model 48): 3.296.
- 109,824 (d_model 64): 3.226.
- Fit: L(N) = 2.599 + 6.78·N^(−0.205).
- Predicted for 232,128 (d_model 96): 3.137. Measured: 3.229.

The prediction was too optimistic by 0.09. The fourth model was no better than
the third. With this little text the data is the limit, and a law in model size
alone cannot see that. That is why Lecture 8's Chinchilla form has a term for
the data too.

## Your report

One page, `report.md`:

1. Your two predictions, the results, and why they differ.
2. The ladder as a list, with parameter counts and seed-by-seed verdicts.
3. The ladder again at another `--steps` or on a larger text. Which verdicts
   survive?
4. AdamW against Muon, with the rates you tried.
5. Your scaling fit, its prediction and the measured value.
6. One sentence on what these runs do not show.

## Done when

- `LAB_STARTER=1 python -m pytest lab_test.py` passes.
- `report.md` has all six items, and every number comes from a run you made.

**Going further:** add a second term for the data, as in Lecture 8, and measure
three training sizes on a larger book. Or set `rope_base` to 100 and explain
what changes at a context of 64 tokens.
