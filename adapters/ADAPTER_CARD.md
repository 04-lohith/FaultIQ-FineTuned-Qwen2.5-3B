# FaultIQ LoRA Adapter: `run2_r8_lr2e4`

A LoRA adapter that turns **Qwen2.5-3B-Instruct (4-bit, MLX)** into a cloud-infrastructure log triage classifier. Given one log entry, it returns:

```json
{"category": "Database connection failure", "reason": "…", "confidence": 0.93}
```

`category` is always one of: **Authentication failure · Database connection failure · Memory exhaustion · Network timeout · Configuration error**.

## Bundle

| File | Size | Purpose |
|---|---|---|
| `adapters.safetensors` | 6.57 MB | LoRA weights (128 float32 tensors) |
| `adapter_config.json` | 0.6 KB | Fields the loader needs + provenance (no local paths) |
| `winner_metadata.json` | 3.5 KB | Selection history, benchmark scores, SHA-256 of the weights, deployment settings |
| `ADAPTER_CARD.md` | – | This file |

SHA-256 of `adapters.safetensors`: `27f9f5ad8c565035…` (full value in `winner_metadata.json`).
`adapters/run*/` holds training checkpoints and is **not** part of the deployable bundle.

## Base model

| | |
|---|---|
| Base | [`mlx-community/Qwen2.5-3B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-3B-Instruct-4bit) (3.09B params, 4-bit, group size 64) |
| Runtime | `mlx-lm` 0.32.2 / `mlx` 0.32.5, Apple Silicon |
| Memory at inference | ~2.5 GB peak (base + adapter) |

## Adapter architecture

| | |
|---|---|
| Method | LoRA (QLoRA: frozen 4-bit base) |
| Rank / alpha | **r = 8**, **α = 16** (mlx `scale = 2.0` = α / r) |
| Target modules | `self_attn.{q,k,v,o}_proj` (attention only) |
| Layers | last 16 of 36 transformer blocks (64 LoRA layers) |
| Trainable params | **1,638,400** (0.053% of the base) |
| Dropout | 0.05 (training only) |

## Training

- **Data:** 1,377 chat-format rows across 5 classes (real public logs plus synthetic rows); prompt tokens masked (`mask_prompt`).
- **Optimiser:** Adam, LR 2e-4 (constant), batch 4, `max_seq_length` 768, seed 42.
- **Schedule:** early stopping (patience 3) on validation loss. Best checkpoint at **step 300** (val loss 0.1604), about 0.9 epochs. Trained in 43 min on an M4 16 GB.
- **Selection:** a 3-arm sweep (r8 / r16 / r32). run2 tied run3 on held-out macro F1 (0.9634 vs 0.9636) and was chosen as the smaller adapter. See `reports/finetuning_comparison.md`.

## Benchmark results

| Dataset | Base model | This adapter (eval decoding¹) | **This adapter (deployed settings²)** |
|---|---|---|---|
| `test.jsonl` (74 real logs) | 93.2% acc · 0.928 macro F1 | 100% · 1.000 | **100%** |
| `gold_benchmark.jsonl` (50 adversarial) | 84.0% acc · 0.834 macro F1 | 90.0% · 0.908 | **92.0%** |
| Schema-valid JSON (both) | 4.8% | 99.2% | **100%** |
| Outputs cut off at the token limit | 0 | 1 (repetition loop) | **0** (max 58 tokens) |

¹ greedy, no repetition penalty, max_tokens 256 (`scripts/eval_benchmark.py`). ² the required parameters below (`scripts/verify_inference.py`). The repetition penalty fixes gold #7, which looped under eval decoding.

**Strengths:** telling database connection timeouts apart from network timeouts (gold DB recall 50% → 80%), and resisting keyword traps (Boundary Trap accuracy 70% → 95%).

## Required inference parameters

| Parameter | Value | Why |
|---|---|---|
| `temp` | **0.0** (greedy) | Deterministic triage; the benchmarks were measured this way |
| `repetition_penalty` | **1.1** (over the last 20 tokens) | Prevents the repetition loop seen on gold #7. Costs no accuracy on the benchmarks. |
| `max_tokens` | **96** | Targets are at most 57 tokens; a hard cap bounds latency when generation goes wrong |
| System prompt | the exact training prompt (`SYSTEM_PROMPT` in `src/inference.py`) | The adapter was trained only with this prompt |
| Chat template | Qwen chat template, `add_generation_prompt=True` | Same as training |

## Usage

```python
from src.inference import FaultIQEngine

engine = FaultIQEngine()                          # loads base + this adapter once
r = engine.classify("pymongo.errors.ServerSelectionTimeoutError: 10.0.3.7:27017: timed out")
r.category, r.confidence, r.needs_review          # ('Database connection failure', 0.96, False)
engine.classify(log, mode="base").category        # 'Network timeout': same weights in memory, LoRA scale 0.0
```

Each result also carries `quality`: `strict_json`, `schema_valid`, `taxonomy_valid`, `confidence_valid`, `truncated`, `salvaged`, `latency_ms`, `tokens_per_sec`, `prompt_tokens`, `generation_tokens`.

CLI: `.venv/bin/python src/inference.py "<log line>"`

Raw mlx-lm (without the guardrails):
`mlx_lm.generate --model mlx-community/Qwen2.5-3B-Instruct-4bit --adapter-path adapters --temp 0.0 --max-tokens 96 --prompt "<chat-templated prompt>"`
