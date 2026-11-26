---
base_model: mlx-community/Qwen2.5-3B-Instruct-4bit
library_name: mlx
license: other
license_name: qwen-research
license_link: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE
datasets:
  - lohithp04/faultiq-cloud-logs-mlx
language:
  - en
pipeline_tag: text-generation
tags:
  - mlx
  - lora
  - qlora
  - peft
  - log-classification
  - aiops
  - root-cause-analysis
  - qwen2.5
---

# FaultIQ: Qwen2.5-3B LoRA adapter for cloud log triage (MLX)

A **6.57 MB LoRA adapter** that turns [`mlx-community/Qwen2.5-3B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-3B-Instruct-4bit) into a cloud-infrastructure log triage classifier. Given one log entry, it returns strict JSON:

```json
{"category": "Database connection failure", "reason": "HikariCP could not open a socket to MySQL on port 3306 within the connection attempt timeout.", "confidence": 0.91}
```

`category` is always one of: **Authentication failure · Database connection failure · Memory exhaustion · Network timeout · Configuration error**.

Trained with QLoRA on an Apple M4 (16 GB) using [`mlx-lm`](https://github.com/ml-explore/mlx-lm), on [`lohithp04/faultiq-cloud-logs-mlx`](https://huggingface.co/datasets/lohithp04/faultiq-cloud-logs-mlx).

💻 **Code:** [github.com/04-lohith/FaultIQ](https://github.com/04-lohith/FaultIQ). It has the training, evaluation, FastAPI serving (including an OpenAI-compatible endpoint) and the full experiment report.

## Results

Same prompt and greedy decoding for both models, on 124 held-out rows:

| | Base Qwen2.5-3B (zero-shot) | **This adapter** |
|---|---|---|
| `test` (74 real logs): accuracy / macro F1 | 93.2% / 0.928 | **100% / 1.000** |
| `gold_benchmark` (50 adversarial logs): accuracy / macro F1 | 84.0% / 0.834 | **90.0% / 0.908** (92.0% with the recommended settings) |
| Boundary-trap accuracy (gold) | 70% | **95%** |
| Schema-valid JSON | 4.8% | 99.2% (**100%** with the recommended settings) |

**Main gain:** telling database-connection timeouts (Postgres `i/o timeout`, `pymongo ServerSelectionTimeoutError`, HikariCP, ioredis `ETIMEDOUT`) apart from network timeouts, and configuration errors apart from auth and timeout symptoms. Gold DB-connection recall rose from 50% to 80%.

**Example** (base vs this adapter on the same log):

| Log | Base | This adapter |
|---|---|---|
| `HikariPool-2 - Exception during pool initialization. Caused by: java.net.SocketTimeoutException: Connect timed out (10.0.4.2:3306)` | ❌ `"Network timeout"`, `"confidence": 100` | ✅ `"Database connection failure"`, `0.91` |
| `kubectl describe pod …` → `MountVolume.SetUp failed for volume "tls-certs" : secret "orders-tls" not found … timed out waiting for the condition` | ❌ `"Network timeout"`, `"confidence": 8` | ✅ `"Configuration error"`, `0.91` |

## Usage with mlx-lm

Requires Apple Silicon. Install with `pip install mlx-lm huggingface_hub`.

```python
import json
from huggingface_hub import snapshot_download
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler, make_logits_processors

adapter_dir = snapshot_download("lohithp04/faultiq-qwen2.5-3b-mlx-lora")
model, tokenizer = load("mlx-community/Qwen2.5-3B-Instruct-4bit", adapter_path=adapter_dir)

CATEGORIES = ["Authentication failure", "Database connection failure", "Memory exhaustion",
              "Network timeout", "Configuration error"]
# The adapter was trained with exactly this system prompt; keep it byte-identical.
SYSTEM_PROMPT = ("You are FaultIQ, a cloud infrastructure log triage classifier. Classify the input log into "
                 "exactly one category from: " + json.dumps(CATEGORIES) + ". Respond with valid JSON containing "
                 "keys: \"category\", \"reason\", and \"confidence\".")

log = "pymongo.errors.ServerSelectionTimeoutError: 10.0.3.7:27017: timed out"
messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": log}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

out = generate(model, tokenizer, prompt=prompt, max_tokens=96,
               sampler=make_sampler(temp=0.0),
               logits_processors=make_logits_processors(repetition_penalty=1.1, repetition_context_size=20))
print(json.loads(out))
# {'category': 'Database connection failure', 'reason': '...', 'confidence': 0.96}
```

CLI equivalent (no repetition penalty):
```bash
mlx_lm.generate --model mlx-community/Qwen2.5-3B-Instruct-4bit --adapter-path <adapter_dir> \
  --temp 0.0 --max-tokens 96 --system-prompt "<SYSTEM_PROMPT above>" --prompt "<log line>"
```

### Recommended inference settings

| Parameter | Value | Why |
|---|---|---|
| `temp` | **0.0** (greedy) | Deterministic triage; benchmarks were measured this way |
| `repetition_penalty` | **1.1** over the last 20 tokens | Prevents a rare repetition loop seen on one benchmark log; costs no accuracy |
| `max_tokens` | **96** | Targets are at most 57 tokens; the cap bounds latency |
| System prompt | the exact string above | The adapter was trained only with this prompt |
| Output check | parse JSON, require `category` ∈ the 5 labels and `0 ≤ confidence ≤ 1` | Send anything else to human review |

Measured speed on an Apple M4: about **1.1 s per log** (P50), **53 tokens/s**, and **about 1.7 GB** of GPU memory for base plus adapter.

## Files

| File | Size | Purpose |
|---|---|---|
| `adapters.safetensors` | 6.57 MB | LoRA weights (128 float32 tensors) |
| `adapter_config.json` | 0.6 KB | mlx-lm adapter config + training hyperparameters |
| `winner_metadata.json` | 3.5 KB | Sweep selection record, benchmark scores, SHA-256 of the weights |

## Adapter architecture

| | |
|---|---|
| Method | LoRA on a frozen 4-bit base (QLoRA) |
| Rank / alpha | **r = 8**, **α = 16** (mlx `scale = 2.0` = α / r) |
| Target modules | `self_attn.{q,k,v,o}_proj` (attention only) |
| Layers | last 16 of 36 transformer blocks (64 LoRA layers) |
| Trainable params | **1,638,400** (0.053% of 3.09B) |
| Dropout | 0.05 (training only) |

## Training

- **Data:** 1,377 chat-format rows across 5 balanced classes. They mix real public logs (Loghub, AnoMod, RCAEval, public CloudTrail samples) with synthetic rows. Loss is computed on the assistant JSON only (`mask_prompt`). See the [dataset card](https://huggingface.co/datasets/lohithp04/faultiq-cloud-logs-mlx).
- **Optimiser:** Adam, LR 2e-4 (constant), batch 4, `max_seq_length` 768, seed 42.
- **Schedule:** early stopping (patience 3) on validation loss. Best checkpoint at **step 300** (val loss 0.1604, about 0.87 epochs). Trained in 43 minutes on an M4 16 GB, with 11.3 GB peak memory.
- **Selection:** a 3-run sweep (r8 / r16 / r32). This r8 adapter tied the r32 run on held-out macro F1 (0.9634 vs 0.9636) and was chosen for being 4× smaller.

## Limitations

- **Wrong answers aren't flagged.** Confidence averages about 0.93 whether the answer is right or wrong, so don't use it as an uncertainty score.
- **`reason` can contain hallucinated details**, such as a wrong port or database name. Treat it as a hint, not as the root cause.
- **No "other / healthy" class:** every input is forced into one of the 5 labels.
- **Weakest on implicit authentication failures** (Kerberos, expired registry tokens).
- **Small evaluation:** 124 held-out rows. The gold set was written by the same project that built the training data.

## License

This adapter is a derivative of **Qwen2.5-3B-Instruct** and is released under the same [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE), which covers research and non-commercial use. Using it means also accepting the base model's license terms.
