# FaultIQ LoRA sweep configs (Step 2.1)

QLoRA fine-tuning of `mlx-community/Qwen2.5-3B-Instruct-4bit` on a **16 GB Apple M4**
with **mlx-lm 0.32.2** (installed in `.venv/`, Python 3.11).

```bash
# validate (schema, token lengths, iteration math), zero training steps
.venv/bin/python scripts/validate_configs.py
# + load the weights and run one forward/backward per config to measure peak memory
.venv/bin/python scripts/validate_configs.py --memory-probe

# train one sweep arm
.venv/bin/mlx_lm.lora --config configs/run1_r16_lr1e4.yaml
```

## The sweep

| config | rank | scale | effective α (= scale × rank) | learning rate | iters | epochs | LoRA params |
|---|---|---|---|---|---|---|---|
| `run1_r16_lr1e4.yaml` | 16 | 2.0 | 32 | 1e-4 | 688 | 2 | 3.28 M (0.11 %) |
| `run2_r8_lr2e4.yaml`  | 8  | 2.0 | 16 | 2e-4 | 688 | 2 | 1.64 M (0.05 %) |
| `run3_r32_lr5e5.yaml` | 32 | 2.0 | 64 | 5e-5 | 1032 | 3 | 6.55 M (0.21 %) |

The arms trade adapter capacity against step size. A smaller rank gets a larger LR, and a larger rank gets
a smaller LR plus an extra epoch to make up for it. Run 1 is the middle-of-the-road baseline.

Each config writes to its own `adapter_path` (`adapters/<config-name>/`), so the runs never overwrite
each other's checkpoints.

## Why each hyperparameter

**Base model: 4-bit quantised (QLoRA).** The frozen 3B base takes about 1.75 GB in 4-bit
(group size 64) versus about 6 GB in bf16, which leaves most of the 16 GB unified memory for activations.
LoRA adapters train in full precision on top of the quantised weights.

**`fine_tune_type: lora`, `num_layers: 16`.** LoRA goes on the **last 16 of 36** transformer blocks.
The lower blocks hold general token and syntax features that this task doesn't need to change. The
upper blocks are where the label decision and the JSON output style get formed. Adapting only those
halves the adapter's size and backward-pass work compared with adapting all 36.

**`lora_parameters.keys`: `self_attn.{q,k,v,o}_proj` (attention only).** The task is
pattern recognition over log tokens, which mostly means deciding what the classifier attends to.
Attention projections are the standard, memory-light LoRA target. Leaving out the MLP
(`gate/up/down_proj`, 11008 wide) keeps the adapter 3 to 4 times smaller. Qwen2.5-3B uses GQA (16 query heads,
2 KV heads), so `k_proj`/`v_proj` are only 2048→256, which makes them cheap to adapt.
(mlx-lm's default with no `keys` would adapt every Linear in those blocks, including the MLP.)

**`rank` 8 / 16 / 32.** Five-way classification with templated JSON output is a low-intrinsic-rank
task. r=8 is probably enough and r=32 tests whether more capacity helps. All three fit easily.

**`scale: 2.0` means α = 2 × rank.** In mlx-lm the LoRA output is `W·x + scale · B·A·x`, and `scale`
directly replaces PEFT's `alpha / rank`. So `scale: 2.0` is the usual "α = 2r" convention
(α = 16, 32, 64 for the three ranks), and the update magnitude stays the same across ranks, so the LR
comparison is fair. mlx-lm's default `scale` is 20.0 (α = 20r), which is very aggressive for a
small dataset and tends to make loss spike. Note that mlx-lm has **no `alpha` key**, and the validator rejects one.

**`dropout: 0.05`.** Light regularisation. The training set has only 1,377 rows and many of them
are near-duplicate templated logs (for example repeated `Out of Memory: Killed process` lines), so
overfitting to surface strings is the main risk. Values ≥ 0.1 tend to slow convergence at this size.

**`mask_prompt: true`.** Loss is computed only on the assistant's JSON
(`{"category", "reason", "confidence"}`, 57 tokens at most). The system prompt (~67 tokens, identical
in every row) and the log line are context, not targets. Without masking, about 75 % of each row's loss
would go to reproducing a fixed system prompt and the input log.

**`max_seq_length: 768` (the spec said 512; changed after measuring).** Tokenising every split with the
model's own chat template through mlx-lm's `ChatDataset`:

| split | rows | max | p95 | mean | max completion |
|---|---|---|---|---|---|
| train | 1377 | 681 | 216 | 190 | 57 |
| valid | 49 | 234 | 210 | 180 | 53 |
| test | 74 | 693 | 210 | 186 | 50 |
| gold_benchmark | 50 | 375 | 322 | 220 | 51 |

8 rows (7 train, 1 test) are 577 to 693 tokens. All of them are EC2 `Client.UnauthorizedOperation`
CloudTrail events that carry AWS's base64 *encoded authorization failure message*. mlx-lm truncates
from the end of the sequence, which is exactly where the assistant label is, so 512 would have dropped
their targets. 768 covers 100 % of rows with no truncation. It costs very little because mlx-lm sorts
by length and pads each batch only to its own longest row (rounded up to a multiple of 32). Only about 2 batches per
epoch reach ~700 tokens. Everything else is ≤ 224.

**`batch_size: 4`.** Measured peak memory for one forward and backward pass (rank 16, mlx 0.32.5, M4 16 GB,
GPU working-set limit 12.71 GB):

| padded batch length | peak |
|---|---|
| 224 (p95 batch) | 4.85 GB |
| 384 | 7.03 GB |
| 512 | 8.35 GB |
| 705 (longest batch) | 10.70 GB |

Peak memory is dominated by the 151,936-entry vocabulary logits (4 × L × 152 k), not by the adapter.
Batch 4 fits the worst case with about 2 GB of headroom. Batch 8 would not. Close heavy apps
(browsers, IDE indexers) while training.

**`grad_checkpoint: false`.** It isn't needed at batch 4. It recomputes activations in the backward
pass and costs about 30 % speed. It's the first lever to pull if a run hits memory pressure, but
it does not shrink the logits.

**`iters`.** `iterate_batches` builds `len(train) // batch_size = 1377 // 4 = 344` batches per
epoch (the last row is dropped, and a different row each epoch because the order is shuffled). So 688 = 2 epochs
and 1032 = 3 epochs.

**`learning_rate`, `optimizer: adam`.** These are typical LoRA LRs (5e-5 to 2e-4), scaled inversely
with rank (see the sweep table). mlx-lm uses a constant LR when `lr_schedule` isn't set, which keeps
the three arms directly comparable.

**`seed: 42`.** Fixes LoRA init, dropout masks and batch shuffling, so every run is reproducible.

**Logging and checkpointing.** `steps_per_report: 25` and `steps_per_eval: 50` give 15 (2-epoch) or 22 (3-epoch) validation points per run (iteration 1, every 50, and the final one).
`val_batches: -1` evaluates the **whole** validation set (49 // 4 = 12 batches, 48 rows) rather than
mlx-lm's default 25-batch cap, so every validation point is comparable. `save_every: 50` writes
`NNNNNNN_adapters.safetensors` checkpoints, so the best-val-loss step can be picked afterwards. mlx-lm
also always evaluates at the final iteration and writes `adapters.safetensors` at the end, even though 688
and 1032 aren't multiples of 50.

## mlx-lm schema notes (0.32.2)

- Valid top-level keys are exactly `mlx_lm.lora.CONFIG_DEFAULTS`. `lora_parameters` accepts
  `rank`, `scale`, `dropout` and `keys`.
- mlx-lm **silently accepts unknown YAML keys**, so a typo or a removed key (`lora_layers` is now
  `num_layers`, and there is no `alpha`) is ignored without any error.
  `scripts/validate_configs.py` exists to catch that.
- mlx-lm's YAML loader adds a float resolver, so `1e-4` parses as a float. Stock PyYAML reads it as
  a string. The validator uses mlx-lm's loader, and the configs write `1.0e-4` to be safe with either.
- Command-line flags override YAML values.
