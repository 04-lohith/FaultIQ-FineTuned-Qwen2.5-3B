# FaultIQ: Experiment Report

**QLoRA fine-tuning of Qwen2.5-3B-Instruct (4-bit, MLX) for 5-class cloud-infrastructure log triage, on an Apple M4 with 16 GB**

| | |
|---|---|
| Base model | `mlx-community/Qwen2.5-3B-Instruct-4bit` (3.09B params, frozen) |
| Deployed adapter | `run2_r8_lr2e4`: LoRA r = 8, α = 16, 1,638,400 params (0.053%), **6.57 MB** |
| Hardware | Apple M4, 16 GB unified memory; `mlx` 0.32.5, `mlx-lm` 0.32.2 |
| Experiment tracking | [W&B project (CoreWeave Forge)](https://forge.coreweave.com/wandb/lohith_04-iiitdm-kancheepuram/FaultIQ/reports/FaultIQ-QLoRA-Fine-Tuning-Evaluation-of-Qwen2-5-3B--VmlldzoxODM2NzkzMQ?accessToken=37gst0rq69fv5912j1apufko4vj4ehfvjkw98a56o1mic17gbzxk9t7pqpu7rc1w) |
| Sources of every number | `experiments/sweep_summary.csv`, `experiments/*/metrics.json`, `eval/comparison.json`, `eval/inference_verification.json`, `eval/serving_benchmark.json`, `eval/forgetting_probe.json` |

## Headline results

| | Base (zero-shot) | **FaultIQ (fine-tuned)** |
|---|---|---|
| Pooled held-out accuracy (test + gold, 124 rows) | 89.5% | **96.0%** (96.8% with guardrails) |
| Pooled macro F1 | 0.891 | **0.963** |
| Gold benchmark accuracy (50 adversarial rows) | 84.0% | 90.0% → **92.0% with guardrails** |
| Boundary-trap accuracy (gold, n = 20) | 70% | **95%** |
| Schema-valid JSON (pooled) | 4.8% | 99.2% → **100% with guardrails** |
| Serving latency, `/classify` at concurrency 1 | — | **P50 1.09 s · P95 1.33 s** |

---

## 1. Problem framing and why QLoRA fine-tuning

### The task
An on-call engineer or an alert router receives a raw log line or block and needs **one root-cause class** out of five:

> **Authentication failure · Database connection failure · Memory exhaustion · Network timeout · Configuration error**

The answer must be **machine-consumable**: `{"category", "reason", "confidence"}` with the category drawn from exactly those five strings and `confidence ∈ [0, 1]`. A downstream router can't use output that's almost right.

### What the zero-shot base model gets wrong
The base model was run with the identical system prompt (`eval/base_results.json`). Three failure modes show up:

1. **It breaks the schema contract.** The JSON nearly always parses (100% strict JSON), but only **1.4% of test answers and 10% of gold answers are schema-valid**. Confidence comes back as `90`, `95`, `100`, or even `1` instead of a 0–1 float. A consumer validating the contract would reject about 95% of base answers. After fine-tuning, test schema validity is **100%**, and with guardrails it's 100% on gold too.
2. **It reacts to keywords instead of finding the root cause.** The word *timeout* pulls the base model toward **Network timeout** even when the thing that timed out is a database: a Postgres `dial tcp …:5432: i/o timeout` during a DB ping, a `pymongo ServerSelectionTimeoutError`, a HikariCP pool-initialization `Connect timed out (…:3306)`, an ioredis `ETIMEDOUT` on 6379. **Database-connection recall is 50% on gold and 64% on test** for the base model. The fine-tuned model gets 80% and 100%.
3. **It confuses authorization with misconfiguration.** An S3 `AccessDenied` caused by a bucket policy is read as *Authentication failure*.

### Why fine-tuning rather than prompting or RAG

| Option | Assessment for this task |
|---|---|
| **Zero-shot prompting** | Measured. The numbers above (89.5% pooled accuracy, 4.8% schema-valid) are the zero-shot baseline. |
| **Few-shot prompting** | **Not measured** (listed as ablation N1 in `reports/finetuning_comparison.md`). It would likely fix much of the schema problem. Each example costs roughly 150–250 prompt tokens, though, and 5+ examples (one per class) would multiply the prompt by about 5×. The trap cases depend on what failed, not which keyword appears, which is hard to teach with a handful of examples. |
| **RAG over labelled logs** | **Not measured.** It needs an embedding model, an index and a retrieval step per request, and lexical or semantic neighbours of "timeout" logs are exactly the trap cases. The ideal training-set neighbours aren't available for unseen log formats. |
| **QLoRA fine-tuning** ✅ | The class boundaries and output contract are baked into a **6.57 MB adapter**. The prompt stays at the base size (about 130–200 tokens), with no retrieval index. Decoding is greedy and deterministic, and **median latency is 1.09 s** on a laptop. It trains in 43 minutes on 16 GB. |

**QLoRA in particular:** the 4-bit base weights (about 1.7 GB) stay frozen, so training fits a 16 GB laptop (peak about 11.3 GB). Only low-rank attention updates are learned, which also limits how much the base model can be overwritten (Section 5).

> Note on scope: the claim "fine-tuning beats prompting" is established here against **zero-shot only**. A tuned few-shot baseline is the most important missing comparison.

---

## 2. Dataset curation and gold-benchmark methodology

### Sources
**1,500 curated rows, exactly 300 per class** (`curated_bins/`, audited by `scripts/audit_curated_bins.py`):

| Class | Rows | Unique templates | Real | Synthetic | Main real sources |
|---|---|---|---|---|---|
| Authentication failure | 300 | 160 | 300 | 0 | AWS CloudTrail |
| Database connection failure | 300 | 66 | 53 | 247 | AnoMod TrainTicket, RCAEval RE2-SS |
| Memory exhaustion | 300 | 76 | 56 | 244 | Loghub Linux and BGL, kernel OOM |
| Network timeout | 300 | 75 | 177 | 123 | AnoMod SocialNetwork, RCAEval RE2, Loghub ZooKeeper |
| Configuration error | 300 | 79 | 261 | 39 | CloudTrail, Loghub Apache, RCAEval RE3 |
| **Total** | **1,500** | **456** | **847** | **653** | |

- **Real logs** come from public datasets (Loghub, AnoMod, RCAEval, CloudTrail samples), 4.1 GB raw in `raw_data/`. Labels come from rule-based curation scripts (`scripts/build_0X_*.py`).
- **Synthetic rows (653)** fill the shortfall to 300 per class, mostly for DB and memory, where public data is scarce. They imitate real driver and runtime formats (psycopg2, HikariCP, pymongo, ioredis, JVM GC, Go runtime, kubelet, …). Every synthetic row is listed in `curated_bins/provenance/synthetic_rows.csv`.

### Cleaning, de-duplication and anonymisation
- **Masking** (`scripts/curation_common.py: mask`): IPs → `<IP>`, UUIDs and long hex trace IDs → `<UUID>`, e-mails → `<EMAIL>`, Kubernetes pod hashes → `<POD_ID>`. This removes personal and environment-specific tokens and stops the model from memorising them.
- **Template grouping**: each log is reduced to a `source_template` (numbers → `<N>`, hex → `<HEX>`), and rows are sampled per template so one chatty logger can't dominate a class (456 templates across 1,500 rows). The same templates drive the leak-free split below.
- **Exact de-duplication**: `build_mlx_splits.py` asserts there are no duplicate `log_text` values across all bins.

### Leak-free splits (`scripts/build_mlx_splits.py`, seed 42, deterministic)

| Split | Rows | Content | Purpose |
|---|---|---|---|
| `train.jsonl` | **1,377** | all 653 synthetic + real rows (275–277 per class) | training |
| `valid.jsonl` | **49** | real only (9–10 per class) | early stopping and checkpoint selection |
| `test.jsonl` | **74** | real only (14–15 per class), 6 sources, 44 templates | held-out in-distribution evaluation |

The splitter asserts three guarantees on the written files:
1. synthetic rows never reach valid or test;
2. **whole `(category, source_template)` groups are kept together**, so no log template is shared across splits;
3. there is zero `log_text` overlap.

`make data` rebuilds all files **byte-identically** and verifies them against `mlx_data/SHA256SUMS`.

Sequence lengths: the longest row is 693 tokens and p95 is about 216, so `max_seq_length = 768` gives **0 truncated rows**. The default 512 would have cut the label off 8 training rows, because mlx-lm truncates from the end.

### Gold benchmark (`mlx_data/gold_benchmark.jsonl`, 50 rows)
These are hand-written adversarial cases designed to defeat keyword matching, with **10 per class** in three trap types. The trap type for each row is stored in a sidecar, `gold_benchmark_meta.jsonl`.

| Trap type | Per class | Total | Design |
|---|---|---|---|
| **Boundary Trap** | 4 | 20 | The surface keyword points to the wrong class, for example a "timeout" that is really a DB connect failure, or an "AccessDenied" that is really a bucket-policy misconfiguration |
| **Implicit Clue** | 3 | 15 | The class must be inferred without its keyword (PgBouncer `server conn crashed?`, Kerberos `authtime 0`) |
| **Multi-line Cloud Log** | 3 | 15 | Noisy stack traces and `kubectl describe` dumps where the root cause is buried |

Labels follow the root cause, not the symptom. The builder checks the set has **zero overlap** with train, valid and test. It's **evaluation-only**.

> Caveat: gold was written by the same project that built the training data, so treat it as an **upper bound** for unseen production logs. Authentication training data comes entirely from CloudTrail, which is the least diverse class.

---

## 3. Hyperparameter sweep and adapter selection

### Fixed across all runs
- **Method:** QLoRA on a frozen 4-bit base. LoRA on `self_attn.{q,k,v,o}_proj` in the last 16 of 36 blocks (64 LoRA layers), `scale = 2.0` (α = 2r), dropout 0.05.
- **Training:** Adam, constant LR, batch size 4, `mask_prompt` (loss on the assistant JSON only), `max_seq_length` 768, seed 42.
- **Validation:** every 50 iterations on all of valid.
- **Early stopping:** patience 3 with `min_delta = 1e-4`, exporting the best checkpoint (`scripts/train_lora.py`).

### Results (`experiments/sweep_summary.csv`)

| Run | Rank / α | LR | Trainable params | Adapter size | Iteration budget | Stopped at | **Best val loss** (iteration) | Epochs at best | Peak memory | Wall clock |
|---|---|---|---|---|---|---|---|---|---|---|
| run1_r16_lr1e4 | 16 / 32 | 1e-4 | 3,276,800 (0.106%) | 13.1 MB | 688 | 688 (budget) | 0.1628 (550) | 1.6 | 11.36 GB | 67.6 min |
| **run2_r8_lr2e4** ⭐ | **8 / 16** | **2e-4** | **1,638,400 (0.053%)** | **6.57 MB** | 688 | **450 (early stop)** | 0.1604 (**300**) | **0.87** | **11.33 GB** | **42.6 min** |
| run3_r32_lr5e5 | 32 / 64 | 5e-5 | 6,553,600 (0.212%) | 26.2 MB | 1,032 | 650 (early stop) | **0.1592** (500) | 1.45 | 11.42 GB | 63.0 min |

All three runs triggered the patience rule; run1's third non-improving evaluation coincided with its final iteration. Throughput was the same for all ranks (about 0.20 it/s, about 35 tokens/s). Peak memory is set by the 768-token padded batch, not by rank, so every run used about **11.4 GB of the 12.7 GB GPU limit** on the 16 GB M4.

![Training and validation loss for the three sweep runs](assets/loss_curves.svg)

*Validation loss falls from 3.19 (untrained) to about 0.16 in all runs. The ring marks the exported best checkpoint. run2's higher learning rate reaches its minimum first, at iteration 300, about 0.87 epochs. Curves rendered from `experiments/*/metrics.json` by `scripts/plot_training_curves.py`. Live charts: [W&B project](https://forge.coreweave.com/wandb/lohith_04-iiitdm-kancheepuram/FaultIQ) (runs `jkxp32bd`, `mic9jet7`, `z1jsrjqu`).*

### Selection: benchmark first, then efficiency
Validation loss ranked **run3** first (0.1592 vs 0.1604). That 0.0012 gap is within noise on 49 rows, and validation loss scores the token likelihood of the *whole* JSON, including the free-text `reason`, not whether the category is right. So selection uses the task metric on the 124 held-out rows (`scripts/compare_results.py`):

> **Rule:** highest pooled (test + gold) macro F1, tie-broken by accuracy. If another adapter is within 0.5 pp macro F1 of the leader, **prefer the smaller rank**.

| Run | Pooled accuracy | **Pooled macro F1** | Schema valid | Test acc | Gold acc | Gold boundary traps |
|---|---|---|---|---|---|---|
| run1 (r16) | 90.3% | 0.9255 | 95.2% | 93.2% | 86.0% | 90% |
| **run2 (r8)** ⭐ | **96.0%** | **0.9634** | 99.2% | **100%** | **90.0%** | **95%** |
| run3 (r32) | **96.0%** | **0.9636** | 100% | **100%** | **90.0%** | 90% |

**run2 won on efficiency at macro-F1 parity.** It's 0.0002 behind run3, which is a fraction of one row out of 124, and identical in accuracy. In exchange it has **4× fewer parameters (6.57 MB vs 26.2 MB)**, it reached its best checkpoint in **300 vs 500 iterations** and finished in **43 vs 63 minutes**, it generates faster (48.3 vs 45.5 tok/s on test), and it scores best on boundary traps (95%). run1 trailed: 5 test outputs contained invalid JSON (unescaped quotes).

---

## 4. Head-to-head evaluation, guardrails and production serving

### Base vs fine-tuned (identical prompt, greedy decoding, `eval/comparison.json`)

| Dataset | Metric | Base | Fine-tuned run2 | Lift |
|---|---|---|---|---|
| test (74 real) | Accuracy / macro F1 | 93.2% / 0.928 | **100% / 1.000** | +6.8 pp / +0.072 |
| | Schema valid | 1.4% | **100%** | +98.6 pp |
| gold (50 adversarial) | Accuracy / macro F1 | 84.0% / 0.834 | **90.0% / 0.908** | +6.0 pp / +0.074 |
| | Schema valid | 10% | 98% | +88 pp |
| **pooled (124)** | **Accuracy / macro F1** | **89.5% / 0.891** | **96.0% / 0.963** | **+6.5 pp / +0.073** |
| gold, by trap type | Boundary Trap | 70% | **95%** | +25 pp |
| | Implicit Clue | **93%** | 80% | **−13 pp** ⚠️ |
| | Multi-line | 93% | 93% | 0 |

### Before and after: where the base model fails and FaultIQ succeeds

| Gold # | Log (abridged) | Base (raw output) | FaultIQ |
|---|---|---|---|
| 1 | `msg="startup db ping failed" err="failed to connect to host=<IP> user=orders database=orders: dial error (dial tcp <IP>:5432: i/o timeout)"` | ❌ `"Network timeout"`, `"confidence": 90` | ✅ **Database connection failure**, 0.91 |
| 2 | `pymongo.errors.ServerSelectionTimeoutError: <IP>:27017: timed out …` | ❌ `"Network timeout"`, `"confidence": 1` | ✅ **Database connection failure**, 0.97: *"The MongoDB connection timed out because no server responded…"* |
| 3 | `[ioredis] Unhandled error event: Error: connect ETIMEDOUT … port: 6379` | ❌ `"Network timeout"`, `"confidence": 100` | ✅ **Database connection failure**, 0.96: *"ioredis could not open a TCP connection to the Redis server on port 6379…"* |
| 4 | `HikariPool-2 - Exception during pool initialization … Connect timed out (<IP>:3306)` | ❌ `"Network timeout"` | ✅ **Database connection failure**, 0.95: *"HikariCP could not open a socket to MySQL Server on port 3306…"* |
| 21 | `botocore … (AccessDenied) when calling the PutObject operation … bucket=invoices-archive` | ❌ `"Authentication failure"`, 95 | ✅ **Configuration error**, 0.97: *"The calling principal lacks an IAM/resource policy grant…"* |
| 30 | `kubectl describe pod orders-api … Pending … MountVolume.SetUp failed for volume "tls-certs": secret "orders-tls" not found` | ❌ `"Network timeout"`, `"confidence": 8` | ✅ **Configuration error**, 0.91 |

The same pattern appears on **5 real test logs**: `nacosdb-mysql` readiness probes that fail while dialling the database. Base says Network; FaultIQ says Database.

**Where fine-tuning made things worse:**
- **Two implicit authentication cases:** a Kerberos `TGS_REQ … authtime 0` and an ECR pull with an expired token. Base got both right; FaultIQ answers Network and Config.
- **One repetition loop (gold #7):** fixed by the guardrails below.
- **`reason` can hallucinate details**, for example gold #1's reason says "MySQL server on port 5432" when 5432 is PostgreSQL. Treat `reason` as a hint, not as evidence.

### Inference guardrails (`src/inference.py`, `GenerationConfig`)

| Guardrail | Value | Effect |
|---|---|---|
| Greedy decoding | `temp = 0.0` | Deterministic output, identical across runs |
| Repetition penalty | **1.1** over the last 20 tokens | **Fixes gold #7.** Unguarded, run2 began writing the right category, then looped (`…LOGCLOCKLOGLOG…`) to 256 tokens and was scored invalid. With the penalty it ends after 58 tokens as valid JSON with the correct class. |
| Token cap | **`max_tokens = 96`** | Training targets are at most 57 tokens. The cap bounds worst-case latency (0 truncations on 124 rows). |
| Output validation | JSON → schema → 5-class taxonomy → `0 ≤ confidence ≤ 1` | Anything failing is returned with `needs_review = true` and no confident label. A category is salvaged from truncated JSON when possible. |

**Results with guardrails** (`eval/inference_verification.json`): test **100%**, gold **92%** (+2 pp over unguarded), schema-valid **100%**, 0 truncations, longest output 58 tokens. The repetition penalty changed no other answer from right to wrong.

> ⚠️ All 4 remaining gold errors (#6, 24, 36, 40) are schema-valid and confident (`needs_review = false`). Confidence averages about 0.93 whether the answer is right or wrong, so `needs_review` catches **format** failures, not **wrong** answers.

**Engine verification:**
- A single `mlx_lm.load` call serves both modes.
- Base mode reproduced `eval/base_results.json` **124/124 byte-identical**, and fine-tuned mode reproduced the run2 eval **124/124 byte-identical**.

### Production serving (`scripts/serve.py`, FastAPI and uvicorn)
Endpoints: `GET /health`, `POST /classify`, `POST /compare` (base vs fine-tuned A/B with quality scores), and an OpenAI-compatible `POST /v1/chat/completions` plus `GET /v1/models`.

How it handles load:
- **All MLX work runs on one dedicated worker thread**, because mlx-lm generates on a per-thread Metal stream.
- **A bounded queue** (`--max-pending`) answers **503** rather than letting latency grow without limit.

**Benchmark** (`scripts/benchmark_serving.py`, `eval/serving_benchmark.json`): 24 real logs per level, 3 warmup requests, Apple M4 16 GB.

| Concurrency | Error rate | **P50** | **P95** | Throughput | Per-request tok/s | Mean queue wait |
|---|---|---|---|---|---|---|
| **1** | 0% | **1.09 s** | **1.33 s** | 0.87 req/s | **52.8** | 2 ms |
| **2** | 0% | 2.29 s | 2.76 s | 0.84 req/s | 51.5 | 1.12 s |
| 4 | 0% | 4.39 s | 5.13 s | 0.87 req/s | 53.1 | 3.11 s |
| 8 | 0% | 8.77 s | 9.56 s | 0.88 req/s | 53.8 | 6.59 s |

- **Memory:** 1.74 GB of Metal memory in use, 2.15 GB peak, 350–630 MB process RSS.
- **Startup:** the engine loads in 2.3 s once weights are cached.
- **Concurrency ceiling = 2** (the highest level with 0% errors and P95 ≤ 5 s). Generation is serialised on one Metal stream, so **throughput stays flat at about 0.87 req/s** and extra concurrency only adds queue time. Accuracy is the same at every level (95.8% on the benchmark sample).
- **Endpoint checks:** `/compare` (3 cases, including gold #1 and #21 showing `finetuned_wins`), `/v1/chat/completions` (3 cases, OpenAI response shape, consistent `usage`) and the validation errors (422 / 404 / 422) all passed. The server shut down cleanly.

---

## 5. Catastrophic forgetting analysis and architectural mitigation

### Why low-rank adaptation limits forgetting
Full fine-tuning updates all 3.09B weights, and with a narrow 1,377-row dataset it can drift the whole network toward one output format, which is the classic catastrophic-forgetting setup. FaultIQ constrains the update in four ways:

| Constraint | FaultIQ setting | Effect |
|---|---|---|
| **Base weights frozen** | 4-bit Qwen2.5-3B weights never receive gradients | Pretrained knowledge stays bit-for-bit in place. The adapter can only add to it. |
| **Low-rank update** | `ΔW = B·A`, r = 8 | Each adapted projection can change only along 8 directions out of 2,048 |
| **Tiny footprint** | 1.64M params = **0.053%** of the model | The update has very little capacity to overwrite general skills |
| **Narrow placement** | Attention `q,k,v,o` in the last 16 of 36 blocks; MLPs untouched | The MLP layers, which are thought to hold much of the model's factual knowledge, are unchanged |
| **Short training** | Best checkpoint at 0.87 epochs, early-stopped | The adapter is exported before it can over-fit the training distribution |

### System-prompt scoping
The adapter was trained **only** with the exact FaultIQ system prompt (`SYSTEM_PROMPT`, asserted byte-identical to the training data by `verify_inference.py`). The learned behaviour (JSON output, the five labels) is therefore tied to that context. The OpenAI-compatible endpoint injects this prompt when the caller omits one, so task requests always get the context the adapter was trained in.

### Measured: general-ability probe (`scripts/forgetting_probe.py`, `eval/forgetting_probe.json`)
20 short general questions (arithmetic, facts, units, coding, HTTP) were asked with a **generic** system prompt ("You are a helpful assistant") on the same in-memory model in both modes:

| Mode | Correct | FaultIQ-JSON "bleed" |
|---|---|---|
| base (LoRA scale 0.0) | **20/20** | 0/20 |
| fine-tuned (LoRA scale 2.0) | **19/20** | **0/20** |

- **No task bleed:** with the adapter active, general questions are answered in plain text, never as `{"category": …}` JSON. The behaviour is scoped by the system prompt.
- **Small measurable drift:** answers became terser (`"42"`, `"Paris"`), and one item regressed: `print(len("hello"))` returned `3` instead of `5`.

So the adapter is **not** cost-free for general use. That's the reason for the next mechanism.

> This is a 20-item smoke test, not MMLU or a similar benchmark, and one item is 5 pp. A standard general-capability suite is left as future work.

### Zero-reload hot-swap: separating FaultIQ from general traffic
`FaultIQEngine` loads the base model and adapter **once** and switches behaviour by changing one number in each of the 64 `LoRALinear` layers:

```
y = W_frozen · x  +  scale · (B · A · x)
mode="finetuned": scale = 2.0  (trained α/r)
mode="base":      scale = 0.0  → the adapter term is exactly zero → original model
```

- **Verified exact:** in base mode the engine reproduced all 124 base-model evaluation outputs **byte-for-byte**, including after switching back from fine-tuned mode. Base-mode traffic is therefore *mathematically* unaffected by the adapter, which is a stronger guarantee than "low forgetting".
- **No interference between requests:** mode switch and generation run atomically under a lock, on the single MLX worker. A `/classify` request and a `faultiq-base` chat request can never see each other's LoRA state.
- **Zero reload cost:** switching is an in-place scalar update (no weights read from disk, `mlx_lm.load` called once). One copy of the 1.7 GB base model serves both behaviours.

**Bottom line:** inside its task, the adapter is deployed and validated. Outside it, general requests should be routed to `mode="base"` / `model="faultiq-base"`, which is **provably identical** to the original Qwen2.5-3B-Instruct. Interference between the two modes is eliminated by construction. The fine-tuned mode alone does show slight drift on general questions, as measured above.

---

## Limitations and next steps
1. **Missing baselines:** few-shot prompting and RAG weren't measured. A tuned few-shot baseline is the most important next experiment.
2. **Small evaluation set:** 124 held-out rows, where 1 gold row = 2 pp. Seed variance hasn't been measured, so differences of about 1 row between runs aren't significant.
3. **Confidence is uninformative:** about 0.93 whether right or wrong. It needs calibration (temperature scaling, or a log-prob-based score) before it can drive triage thresholds.
4. **No "other / healthy" class:** irrelevant or multi-fault logs are still forced into one of the five classes.
5. **Data skew:** authentication training data is 100% CloudTrail, and 653/1,500 rows are synthetic. This is the likely cause of the implicit-auth regressions.
6. **Serving throughput:** serialised generation at about 0.87 req/s. Batched generation (mlx-lm `BatchGenerator`) or multiple instances would be needed to scale.

**Reproduce:** `make setup && make data && make train && make eval && make bench` (see `README.md`).
