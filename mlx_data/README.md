---
license: other
license_name: research-only-derived
pretty_name: FaultIQ Cloud Logs (MLX chat format)
language:
  - en
task_categories:
  - text-classification
  - text-generation
tags:
  - logs
  - aiops
  - root-cause-analysis
  - log-classification
  - cloud
  - mlx
  - chat
  - synthetic
size_categories:
  - 1K<n<10K
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.jsonl
      - split: validation
        path: valid.jsonl
      - split: test
        path: test.jsonl
      - split: gold_benchmark
        path: gold_benchmark.jsonl
  - config_name: gold_benchmark_meta
    data_files:
      - split: gold_benchmark
        path: gold_benchmark_meta.jsonl
---

# FaultIQ Cloud Logs (MLX chat format)

**1,550 labelled cloud-infrastructure log entries for 5-class root-cause triage**, in the chat format used by [`mlx-lm`](https://github.com/ml-explore/mlx-lm) for LoRA fine-tuning. It includes a **50-row adversarial gold benchmark** built to defeat keyword matching.

This dataset was used to train [`lohithp04/faultiq-qwen2.5-3b-mlx-lora`](https://huggingface.co/lohithp04/faultiq-qwen2.5-3b-mlx-lora), a 6.57 MB LoRA adapter for Qwen2.5-3B-Instruct. That adapter raised held-out accuracy from 89.5% to 96.0% and boundary-trap accuracy from 70% to 95%.

💻 **Code:** [github.com/04-lohith/FaultIQ](https://github.com/04-lohith/FaultIQ). It has the curation and split scripts (`make data` rebuilds these files byte-for-byte), training and evaluation.

## Task

Given one log entry, the model returns JSON whose `category` is exactly one of these five classes:

| Class | Typical evidence |
|---|---|
| **Authentication failure** | invalid credentials, expired or invalid tokens, `UnauthorizedOperation`, failed SSH or Kerberos logins |
| **Database connection failure** | a DB / cache client can't connect or loses its connection (Postgres, MySQL, MongoDB, Redis, PgBouncer, HikariCP, …) |
| **Memory exhaustion** | OOM kills, `OutOfMemoryError`, heap/GC exhaustion, container memory limits |
| **Network timeout** | timeouts and unreachable hosts between services, load balancers, DNS, gRPC/HTTP upstreams |
| **Configuration error** | missing or invalid settings, secrets, policies, parameters, permissions caused by misconfiguration |

## Format

Each row is one chat with three messages (`system`, `user` = the log, `assistant` = the label as a JSON string):

```json
{"messages": [
  {"role": "system", "content": "You are FaultIQ, a cloud infrastructure log triage classifier. Classify the input log into exactly one category from: [\"Authentication failure\", \"Database connection failure\", \"Memory exhaustion\", \"Network timeout\", \"Configuration error\"]. Respond with valid JSON containing keys: \"category\", \"reason\", and \"confidence\"."},
  {"role": "user", "content": "HikariPool-2 - Exception during pool initialization. ... Caused by: java.net.SocketTimeoutException: Connect timed out (<IP>:3306)"},
  {"role": "assistant", "content": "{\"category\": \"Database connection failure\", \"reason\": \"HikariCP could not open its initial JDBC connections because the socket connect to MySQL on 3306 timed out.\", \"confidence\": 0.93}"}
]}
```

The system prompt is identical in every row. `confidence` is a float in [0, 1].

## Splits and class distribution

| Split | File | Rows | Auth | Database | Memory | Network | Config | Content |
|---|---|---|---|---|---|---|---|---|
| `train` | `train.jsonl` | 1,377 | 275 | 277 | 275 | 275 | 275 | real + all 653 synthetic rows |
| `validation` | `valid.jsonl` | 49 | 10 | 9 | 10 | 10 | 10 | real only |
| `test` | `test.jsonl` | 74 | 15 | 14 | 15 | 15 | 15 | real only (6 sources, 44 templates) |
| `gold_benchmark` | `gold_benchmark.jsonl` | 50 | 10 | 10 | 10 | 10 | 10 | hand-written adversarial cases, **eval only** |

```python
from datasets import load_dataset
ds = load_dataset("lohithp04/faultiq-cloud-logs-mlx")            # train / validation / test / gold_benchmark
meta = load_dataset("lohithp04/faultiq-cloud-logs-mlx", "gold_benchmark_meta")  # trap type per gold row
```

For mlx-lm training, download the files and point `--data` at the folder: `mlx_lm.lora` reads `train.jsonl` and `valid.jsonl` directly.

## Gold benchmark

The gold benchmark has 50 hand-written logs, 10 per class, in three trap types. Each row's trap type is stored in `gold_benchmark_meta.jsonl` (`line`, `trap_type`, `category`).

| Trap type | Per class | Design |
|---|---|---|
| **Boundary Trap** | 4 | The surface keyword points to the wrong class, for example a "timeout" that is really a DB connect failure, or an "AccessDenied" caused by a missing KMS key |
| **Implicit Clue** | 3 | The class must be inferred without its usual keyword (PgBouncer `server conn crashed?`, Kerberos `authtime 0`) |
| **Multi-line Cloud Log** | 3 | Stack traces and `kubectl describe` dumps where the root cause is buried in noise |

Labels follow the **root cause**, not the symptom. The gold rows have zero overlap with train, validation and test. Don't train on them.

## How it was built

1. **Sources (1,500 curated rows, 300 per class):**
   - **847 real log lines:**
     - [Loghub](https://github.com/logpai/loghub): Linux, BGL, ZooKeeper, Apache, Hadoop
     - [RCAEval](https://huggingface.co/datasets/phamquiluan/RCAEval) RE2/RE3: Online Boutique, Sock Shop, Train Ticket
     - AnoMod: SocialNetwork, TrainTicket
     - the public *flaws.cloud* AWS CloudTrail sample logs
   - **653 synthetic rows** that imitate real driver and runtime formats (psycopg2, HikariCP, pymongo, ioredis, JVM, Go, Node, kubelet, …). Almost all of them are Database (247) and Memory (244), where public data is scarce. All 300 Authentication rows are real CloudTrail events.
2. **Anonymisation:**
   - IPv4 addresses → `<IP>`
   - UUIDs and long hex IDs → `<UUID>`
   - e-mails → `<EMAIL>`
   - Kubernetes pod hashes → `<POD_ID>`
   - AWS account and resource IDs → `<ACCOUNT_ID>` / `<RESOURCE_ID>`
3. **De-duplication:** rows are grouped by `source_template` (numbers and hex normalised), sampled per template so no single logger dominates, and exact duplicates are removed.
4. **Leak-free splits (seed 42):**
   - synthetic rows go to train only;
   - whole `(category, source_template)` groups are kept in one split, so no template appears in two splits;
   - there is no text overlap between splits.
5. **Labels** come from rule-based curation scripts. Each `reason` is a one-sentence root-cause explanation, and `confidence` reflects how explicit the evidence is.
6. **Integrity:** `SHA256SUMS` lists the checksum of every `.jsonl` file. The curation pipeline reproduces them byte-for-byte.

Token lengths with the Qwen2.5 chat template: max 693, p95 about 216, mean about 190. Use `max_seq_length ≥ 768` to avoid truncating the label.

## Known limitations

- Authentication data comes from one source (CloudTrail), so it is less diverse than the other classes.
- About 42% of the training rows are synthetic.
- Labels were assigned automatically by curation rules and were not individually reviewed by a person. The gold benchmark is hand-written.
- There's no "healthy / other" class. Every row belongs to exactly one of the 5 faults.
- A privacy scan found no API keys, credentials, local paths, real e-mails or unmasked IPs. Some public-dataset artefacts remain:
  - encrypted AWS "authorization failure message" blobs;
  - a 2005 BGL file path;
  - fictional `@CORP.EXAMPLE` Kerberos principals.

## License and attribution

This dataset is a derivative of third-party public log collections and is released **for research and non-commercial use only**. When you use it, follow the original terms of each source:

- **Loghub:** please cite *Zhu, He, He, Liu, Lyu, "Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics", ISSRE 2023*. For BGL, also cite *Oliner & Stearley, "What Supercomputers Say", DSN 2007*.
- **RCAEval:** MIT license.
- **AnoMod:** follow the original dataset's terms.
- **flaws.cloud CloudTrail logs:** published by Summit Route for research.

The synthetic rows, the gold benchmark and the labels and reasons were written by the FaultIQ project.
