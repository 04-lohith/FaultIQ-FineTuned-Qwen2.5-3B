# FaultIQ

**Cloud-infrastructure log triage with a 6.6 MB LoRA adapter.** FaultIQ fine-tunes `Qwen2.5-3B-Instruct` (4-bit) with QLoRA on Apple Silicon (MLX) to classify any log line into one of five root causes and return strict JSON:

```json
{"category": "Database connection failure", "reason": "The MongoDB driver timed out because no server responded within the configured timeouts.", "confidence": 0.97}
```

**Authentication failure · Database connection failure · Memory exhaustion · Network timeout · Configuration error**

The whole pipeline, from curation and training through evaluation to an OpenAI-compatible API, runs on a **16 GB M4 MacBook**. Every stage is one `make` command.

📊 **Experiment dashboard:** [W&B on CoreWeave Forge: FaultIQ](https://forge.coreweave.com/wandb/lohith_04-iiitdm-kancheepuram/FaultIQ/reports/FaultIQ-QLoRA-Fine-Tuning-Evaluation-of-Qwen2-5-3B--VmlldzoxODM2NzkzMQ?accessToken=37gst0rq69fv5912j1apufko4vj4ehfvjkw98a56o1mic17gbzxk9t7pqpu7rc1w)
🤗 **Model (LoRA adapter):** [lohithp04/faultiq-qwen2.5-3b-mlx-lora](https://huggingface.co/lohithp04/faultiq-qwen2.5-3b-mlx-lora)
🤗 **Dataset:** [lohithp04/faultiq-cloud-logs-mlx](https://huggingface.co/datasets/lohithp04/faultiq-cloud-logs-mlx)
🦙 **GGUF for Ollama / llama.cpp:** [lohithp04/faultiq-qwen2.5-3b-gguf](https://huggingface.co/lohithp04/faultiq-qwen2.5-3b-gguf), runnable with `ollama run hf.co/lohithp04/faultiq-qwen2.5-3b-gguf`
📄 **Full write-up:** [`reports/experiment_report.md`](reports/experiment_report.md)

---

## 🤗 Pretrained artifacts on Hugging Face Hub

| Artifact | Hub link | What's inside |
|---|---|---|
| **LoRA adapter** | [**lohithp04/faultiq-qwen2.5-3b-mlx-lora**](https://huggingface.co/lohithp04/faultiq-qwen2.5-3b-mlx-lora) | `adapters.safetensors` (6.57 MB, r = 8, α = 16), `adapter_config.json`, model card |
| **Curated dataset** | [**lohithp04/faultiq-cloud-logs-mlx**](https://huggingface.co/datasets/lohithp04/faultiq-cloud-logs-mlx) | train 1,377 · validation 49 · test 74 · gold_benchmark 50 (mlx-lm chat JSONL) |
| **GGUF model (any platform)** | [**lohithp04/faultiq-qwen2.5-3b-gguf**](https://huggingface.co/lohithp04/faultiq-qwen2.5-3b-gguf) | Adapter fused into Qwen2.5-3B, Q4_K_M, **1.93 GB**, runs in Ollama / llama.cpp / LM Studio. Same accuracy as the MLX adapter: test 100%, gold 92% |

**Run it anywhere with one command** (Mac, Linux or Windows; CPU or GPU) via [Ollama](https://ollama.com):

```bash
ollama run hf.co/lohithp04/faultiq-qwen2.5-3b-gguf "HikariPool-1 - Connection is not available, request timed out after 30000ms. (total=10, active=10, idle=0, waiting=24)"
# {"category": "Database connection failure", "reason": "HikariPool could not obtain a connection from the pool within the allocated time.", "confidence": 0.91}
```
The Hub repo includes the FaultIQ system prompt and the decoding settings (temperature 0, repeat penalty 1.1, max 96 tokens), so Ollama applies them automatically. With llama.cpp: `llama-server -hf lohithp04/faultiq-qwen2.5-3b-gguf --jinja`, then send the system prompt from the model card.

**Use the adapter straight from the Hub (MLX, Apple Silicon).** This doesn't need the repo, only Apple Silicon and `pip install mlx-lm huggingface_hub`:

```python
import json
from huggingface_hub import snapshot_download
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler, make_logits_processors

adapter_dir = snapshot_download("lohithp04/faultiq-qwen2.5-3b-mlx-lora")
model, tokenizer = load("mlx-community/Qwen2.5-3B-Instruct-4bit", adapter_path=adapter_dir)

CATEGORIES = ["Authentication failure", "Database connection failure", "Memory exhaustion",
              "Network timeout", "Configuration error"]
SYSTEM_PROMPT = ("You are FaultIQ, a cloud infrastructure log triage classifier. Classify the input log into "
                 "exactly one category from: " + json.dumps(CATEGORIES) + ". Respond with valid JSON containing "
                 "keys: \"category\", \"reason\", and \"confidence\".")   # must match training byte-for-byte

messages = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "pymongo.errors.ServerSelectionTimeoutError: 10.0.3.7:27017: timed out"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
out = generate(model, tokenizer, prompt=prompt, max_tokens=96, sampler=make_sampler(temp=0.0),
               logits_processors=make_logits_processors(repetition_penalty=1.1, repetition_context_size=20))
print(json.loads(out))
# {'category': 'Database connection failure', 'reason': 'A MongoDB server selection operation timed out on port 27017.', 'confidence': 0.96}
```

**Load the dataset:** `load_dataset("lohithp04/faultiq-cloud-logs-mlx")`, or with the `"gold_benchmark_meta"` config to get each gold row's trap type.

All three artifacts are released for research and non-commercial use. The adapter and GGUF follow the base model's [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE), and the dataset is derived from public research log collections (see its card for attribution).

---

## Results

| | Base Qwen2.5-3B (zero-shot) | **FaultIQ** |
|---|---|---|
| Pooled held-out accuracy (124 rows) | 89.5% | **96.0%** |
| Pooled macro F1 | 0.891 | **0.963** |
| Adversarial gold benchmark | 84.0% | **92.0%** (with guardrails) |
| Boundary-trap accuracy ("timeout" that's really a DB failure, …) | 70% | **95%** |
| Schema-valid JSON | 4.8% | **100%** (with guardrails) |

**Training** (Apple M4, 16 GB)

| Run | LoRA rank | LR | Params | Best val loss | Peak memory | Time | |
|---|---|---|---|---|---|---|---|
| run1_r16_lr1e4 | 16 | 1e-4 | 3.28M | 0.1628 | 11.36 GB | 67.6 min | |
| **run2_r8_lr2e4** | **8** | **2e-4** | **1.64M** | 0.1604 | 11.33 GB | **42.6 min** | ⭐ deployed |
| run3_r32_lr5e5 | 32 | 5e-5 | 6.55M | 0.1592 | 11.42 GB | 63.0 min | |

run2 and run3 tie on held-out macro F1 (0.9634 vs 0.9636). The rank-8 adapter wins on size: **6.57 MB vs 26.2 MB**.

**Serving** (`POST /classify`, FastAPI, M4)

| Concurrency | P50 | P95 | Throughput | Errors |
|---|---|---|---|---|
| 1 | **1.09 s** | **1.33 s** | 0.87 req/s (52.8 tok/s) | 0% |
| 2 | 2.29 s | 2.76 s | 0.84 req/s | 0% |
| 4 | 4.39 s | 5.13 s | 0.87 req/s | 0% |
| 8 | 8.77 s | 9.56 s | 0.88 req/s | 0% |

About 1.7 GB of GPU memory in use. The recommended ceiling is **2 concurrent requests per instance** (P95 ≤ 5 s), because generation runs one request at a time.

---

## Example: base model vs fine-tuned (deployed)

One log was sent to the running server's `POST /compare`. It runs the **same loaded model** twice: once with the LoRA adapter off (base) and once with it on (FaultIQ).

**Input log:** a Java service can't open its MySQL connection pool at startup.
```
HikariPool-2 - Exception during pool initialization. Caused by: java.net.SocketTimeoutException: Connect timed out (10.0.4.2:3306)
```
**Correct answer:** `Database connection failure`. The thing that timed out is the connection to MySQL on port 3306, not the network in general.

<table>
<tr><th>Base Qwen2.5-3B (adapter off)</th><th>FaultIQ, deployed adapter run2_r8_lr2e4</th></tr>
<tr><td>

```json
{
  "category": "Network timeout",
  "reason": "The connection to the database timed out due to a socket timeout exception.",
  "confidence": 100
}
```

</td><td>

```json
{"category": "Database connection failure",
 "reason": "HikariCP could not open a socket to MySQL on port 3306 within the connection attempt timeout.",
 "confidence": 0.91}
```

</td></tr>
</table>

| Check | Base | FaultIQ |
|---|---|---|
| Category | ❌ Network timeout (fooled by the word *timeout*) | ✅ **Database connection failure** |
| Reason | Generic ("socket timeout exception") | Names the component (HikariCP), the database (MySQL) and the port (3306) |
| Confidence | ❌ `100`: wrong scale, the contract is 0–1 | ✅ `0.91` |
| Passes schema validation | ❌ No, `needs_review: true` | ✅ Yes, `needs_review: false` |
| Latency / output tokens | 1.32 s / 39 tokens | 1.42 s / 46 tokens |
| **Verdict** | | **`finetuned_wins`** |

The base model notices that the database was involved, as its own reason shows. It still picks the class that matches the keyword *timeout*, and it breaks the output contract. FaultIQ classifies by **what** timed out. This is the main error fine-tuning fixed: boundary-trap accuracy went from **70% to 95%**.

### Second example: the base model sees the cause but picks the wrong class

**Input log** (gold benchmark #30): a Kubernetes pod stuck in `Pending`, as shown by `kubectl describe pod`.
```
Name:         orders-api-<POD_ID>
Namespace:    prod
Status:       Pending
Containers:
  api:
    State:       Waiting
      Reason:    ContainerCreating
Events:
  Normal   Scheduled    3m                default-scheduler  Successfully assigned prod/orders-api-<POD_ID> to ip-<IP>.ec2.internal
  Warning  FailedMount  52s (x9 over 3m)  kubelet            MountVolume.SetUp failed for volume "tls-certs" : secret "orders-tls" not found
  Warning  FailedMount  40s               kubelet            Unable to attach or mount volumes: unmounted volumes=[tls-certs], unattached volumes=[tls-certs kube-api-access-<RESOURCE_ID>]: timed out waiting for the condition
```
**Correct answer:** `Configuration error`. The pod references a Kubernetes secret (`orders-tls`) that doesn't exist. Nothing is wrong with the network. The *"timed out waiting for the condition"* line is only a consequence of the missing secret.

<table>
<tr><th>Base Qwen2.5-3B (adapter off)</th><th>FaultIQ, deployed adapter run2_r8_lr2e4</th></tr>
<tr><td>

```json
{
  "category": "Network timeout",
  "reason": "MountVolume.SetUp failed for volume 'tls-certs' : secret 'orders-tls' not found",
  "confidence": 8
}
```

</td><td>

```json
{"category": "Configuration error",
 "reason": "The kubelet timed out waiting for tls-certs to be mounted.",
 "confidence": 0.91}
```

</td></tr>
</table>

| Check | Base | FaultIQ |
|---|---|---|
| Category | ❌ Network timeout | ✅ **Configuration error** |
| What went wrong | It copied the real cause ("secret not found") into its reason, then labelled it by the last line's *"timed out"* | It treats the missing secret as the root cause and the timeout as a symptom |
| Confidence | ❌ `8`: invalid, the contract is 0–1 | ✅ `0.91` |
| Passes schema validation | ❌ No, `needs_review: true` | ✅ Yes, `needs_review: false` |
| **Verdict** | | **`finetuned_wins`** |

In this multi-line log the root cause is buried in the middle, and the word *timeout* sits on the last line. The base model has the right evidence in front of it and still picks the keyword. FaultIQ picks the class the evidence points to. Its `reason` is weaker than its label: it describes the timeout, not the missing secret. That's why the reason should be read as a hint.

**The same pattern on the held-out benchmark** (`eval/comparison.json`):

| Log (abridged) | Correct class | Base | FaultIQ |
|---|---|---|---|
| `startup db ping failed … dial tcp <IP>:5432: i/o timeout` | Database | ❌ Network timeout | ✅ Database |
| `pymongo.errors.ServerSelectionTimeoutError: <IP>:27017: timed out` | Database | ❌ Network timeout | ✅ Database |
| `[ioredis] … connect ETIMEDOUT … port: 6379` | Database | ❌ Network timeout | ✅ Database |
| `botocore … (AccessDenied) when calling the PutObject operation … kms.DescribeKey -> NotFoundException` | Configuration | ❌ Authentication failure | ✅ Configuration |

To try it yourself, run `make serve` and then use the `/compare` curl command under [API examples](#api-examples).

---

## Architecture

```
 public logs (Loghub, AnoMod, RCAEval, CloudTrail) + provenance-tracked synthetic rows
        │  curation: masking (<IP>/<UUID>/<EMAIL>), templating, 300 rows/class
        ▼
 curated_bins/ ──► build_mlx_splits.py ──► train 1377 · valid 49 · test 74  (template-disjoint, SHA-256 pinned)
                   build_gold_benchmark.py ──► gold 50 (boundary traps / implicit clues / multi-line)
        │
        ▼
 train_lora.py ─► mlx-lm QLoRA (frozen 4-bit base, LoRA r∈{8,16,32} on attention)
        │         early stopping · best checkpoint export · W&B logging
        ▼
 run_sweep.py ─► sweep_summary.csv ─► eval_benchmark.py (base + adapters, 124 held-out rows)
        │                               └► compare_results.py ─► benchmark-based promotion
        ▼
 adapters/  (6.57 MB, run2_r8_lr2e4 + ADAPTER_CARD.md)
        │
        ▼
 src/inference.py  FaultIQEngine: load once · LoRA hot-swap (scale 2.0 ↔ 0.0)
        │          guardrails: greedy · repetition_penalty 1.1 · max_tokens 96 · schema/taxonomy checks
        ▼
 scripts/serve.py  FastAPI: /health · /classify · /compare · /v1/chat/completions
                   single MLX worker thread · bounded queue (503 on overload)
```

**Base and fine-tuned from one model:** setting every LoRA layer's `scale` to 0.0 makes the adapter term exactly zero. The same loaded model then reproduces the original Qwen outputs **byte-for-byte** (verified on 124/124 rows), with no reload.

---

## Quickstart

Requires an Apple Silicon Mac and Python 3.11. The first run downloads the base model (about 1.7 GB) from Hugging Face.

```bash
make setup     # create .venv and install the pinned requirements.txt
make data      # rebuild + validate datasets (checked against mlx_data/SHA256SUMS)
make train     # retrain the winning config as run2_r8_lr2e4_repro (~45 min)
make eval      # benchmark base + adapter, compare, verify the inference engine
make serve     # API on http://127.0.0.1:8000  (interactive docs at /docs)
make bench     # P50/P95 serving benchmark at concurrency 1/2/4/8
```

`make help` lists every target. Useful options:
- `make eval QUICK=1` or `LIMIT=10` for a quicker run;
- `make sweep FORCE=1` to re-run all three configs;
- `make serve PORT=8001` to use another port.

Nothing overwrites the trained adapter or the published results by default:
- `make train` uses a new run name;
- `make eval` writes to `eval/repro/`;
- promotion needs `PROMOTE=1`.

---

## API examples

Start the server with `make serve`, then in another terminal:

**Classify a log**
```bash
curl -s -X POST http://127.0.0.1:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"log": "pymongo.errors.ServerSelectionTimeoutError: 10.0.3.7:27017: timed out"}'
```
```json
{"category": "Database connection failure", "reason": "A MongoDB server selection operation timed out on port 27017.",
 "confidence": 0.96, "mode": "finetuned", "needs_review": false,
 "quality": {"schema_valid": true, "taxonomy_valid": true, "confidence_valid": true, "strict_json": true,
             "truncated": false, "salvaged": false, "needs_review": false},
 "latency_ms": 1321.0, "tokens_per_sec": 52.6, "usage": {"prompt_tokens": 102, "completion_tokens": 38},
 "raw_output": "{\"category\": \"Database connection failure\", ...}"}
```
Add `"mode": "base"` to the request body to get the original model's answer from the same server.

**Base vs fine-tuned, side by side**
```bash
curl -s -X POST http://127.0.0.1:8000/compare \
  -H "Content-Type: application/json" \
  -d '{"log": "HikariPool-2 - Exception during pool initialization. Caused by: java.net.SocketTimeoutException: Connect timed out (10.0.4.2:3306)", "expected_category": "Database connection failure"}'
```
The response has `base` and `finetuned` results with quality scores, a `verdict`, and the offline benchmark summary. For this log the base model says *Network timeout*, FaultIQ says *Database connection failure*, and the verdict is `finetuned_wins`.

**OpenAI-compatible chat completions**
```bash
curl -s -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "faultiq", "messages": [{"role": "user", "content": "sshd[2211]: Failed password for invalid user admin from 203.0.113.9 port 52144 ssh2"}]}'
```
- `choices[0].message.content` comes back as `{"category": "Authentication failure", "reason": "sshd refused admin's invalid SSH2 client connection.", "confidence": 0.97}`.
- Model names: `faultiq` (fine-tuned) and `faultiq-base` (original model).
- The FaultIQ system prompt is added automatically when you don't send one.
- Works with the `openai` Python client via `base_url="http://127.0.0.1:8000/v1"`.

**Health:** `curl -s http://127.0.0.1:8000/health` returns the model, adapter (size, SHA-256, rank), memory and queue stats.

---

## Repository layout

```
configs/        sweep YAMLs (run1/run2/run3) + rationale (configs/README.md)
curated_bins/   1,500 curated rows (300/class) + synthetic provenance
mlx_data/       train/valid/test/gold_benchmark .jsonl + SHA256SUMS
scripts/        curation, training, sweep, eval, compare, verify, serve, benchmark
src/inference.py  FaultIQEngine (hot-swap + guardrails)
adapters/       deployed adapter bundle + ADAPTER_CARD.md (training checkpoints are not tracked)
experiments/    per-run metrics.json, train.log, config_used.yaml, sweep_summary.csv
eval/           benchmark results, comparison, verification, serving + forgetting probes
reports/        experiment_report.md, finetuning_comparison.md, serving_benchmark.md
Makefile, requirements.txt
```
`raw_data/` (4.1 GB of source logs) isn't tracked. You don't need it: `make data` rebuilds everything from `curated_bins/`. To re-fetch the raw logs, use `scripts/fetch_*.py`.

See [`reports/experiment_report.md`](reports/experiment_report.md) and [`adapters/ADAPTER_CARD.md`](adapters/ADAPTER_CARD.md) for the full details.
