# FaultIQ: Base vs Fine-Tuned Model Comparison

**Task:** classify a cloud-infrastructure log into one of 5 failure classes (Authentication failure, Database connection failure, Memory exhaustion, Network timeout, Configuration error) and return JSON `{"category", "reason", "confidence"}`.
**Base model:** `mlx-community/Qwen2.5-3B-Instruct-4bit` · **Method:** QLoRA with mlx-lm 0.32.2 on an Apple M4 (16 GB)
**Shipped adapter:** `run2_r8_lr2e4` (rank 8, LR 2e-4, step 300), promoted to `adapters/`

---

## TL;DR

| Held-out (test + gold, 124 rows) | Base | Fine-tuned (run2) | Change |
|---|---|---|---|
| Accuracy | 89.5% | **96.0%** | **+6.5 pp** |
| Macro F1 | 0.891 | **0.963** | **+7.3 pp** |
| Schema-valid JSON | 4.8% | **99.2%** | **+94.4 pp** |
| Misclassified rows | 13 | **5** | **−62% errors** |
| Generation speed | 53.5 / 50.4 tok/s | 48.3 / 48.2 tok/s | about −5% |

- **Fine-tuning fixes the base model's one systematic failure:** it calls database connection timeouts "Network timeout". Database recall goes from **50% to 80%** on the adversarial gold set and from **64% to 100%** on test.
- **The output becomes usable by a machine.** The base model writes confidence as `90` instead of `0.90`, so 95% of its answers break the output schema. The fine-tuned model follows it 99% of the time.
- **Accuracy gains are moderate because the base model is already strong** (89.5%). The model and scale were chosen at the start; this report doesn't revisit them.

---

## 1. Evaluation setup

| | |
|---|---|
| Prompt | Training chat template, `apply_chat_template(messages[:-1], add_generation_prompt=True)` (system + user turn) |
| Decoding | Greedy, `make_sampler(temp=0.0)`, `max_tokens=256`, deterministic |
| Scoring | Same parser and metrics for every model. A category outside the 5 labels counts as wrong (`INVALID`). |
| Script | `scripts/eval_benchmark.py` (+ `--compare`) |

**Datasets**

| Dataset | Rows | What it is |
|---|---|---|
| `test.jsonl` | 74 (~15/class) | **Real logs** from public datasets (CloudTrail, Loghub Linux/Zookeeper, RCAEval, AnoMod). Split by whole log template, with **0 template overlap with train**. Labels come from the project's curation rules, and the format is normalised like training. It's in-distribution: an easy sanity check. |
| `gold_benchmark.jsonl` | 50 (10/class) | **Hand-written adversarial logs** in raw native formats, never trained on. Per class: **4 Boundary Traps** (keywords point to the wrong class), **3 Implicit Clues** (no category keyword), **3 Multi-line logs** (6–17 lines of noise). This is the hard test. |

---

## 2. Headline results

### test.jsonl (74 rows, in-distribution)

| Model | Rank | Accuracy | Macro F1 | Weighted F1 | Schema valid | tok/s |
|---|---|---|---|---|---|---|
| Base | – | 93.2% | 0.928 | 0.930 | 1.4% | 53.5 |
| run1_r16_lr1e4 | 16 | 93.2% (+0.0) | 0.957 (+2.9) | 0.959 (+2.9) | 93.2% (+91.9) | 50.9 |
| **run2_r8_lr2e4** ⭐ | 8 | **100.0% (+6.8)** | **1.000 (+7.2)** | **1.000 (+7.0)** | **100.0% (+98.6)** | 48.3 |
| run3_r32_lr5e5 | 32 | **100.0% (+6.8)** | **1.000 (+7.2)** | **1.000 (+7.0)** | **100.0% (+98.6)** | 45.5 |

### gold_benchmark.jsonl (50 rows, adversarial)

| Model | Rank | Accuracy | Macro F1 | Weighted F1 | Schema valid | tok/s |
|---|---|---|---|---|---|---|
| Base | – | 84.0% | 0.834 | 0.834 | 10.0% | 50.4 |
| run1_r16_lr1e4 | 16 | 86.0% (+2.0) | 0.875 (+4.1) | 0.875 (+4.1) | 98.0% (+88.0) | 48.8 |
| **run2_r8_lr2e4** ⭐ | 8 | **90.0% (+6.0)** | **0.908 (+7.4)** | **0.908 (+7.4)** | 98.0% (+88.0) | 48.2 |
| run3_r32_lr5e5 | 32 | **90.0% (+6.0)** | **0.908 (+7.5)** | **0.908 (+7.5)** | **100.0% (+90.0)** | 42.0 |

_Lift over base in percentage points. On gold, one row = 2 pp._

### By trap type (gold)

| Trap type | Base | run1 | **run2** | run3 |
|---|---|---|---|---|
| **Boundary Trap** (n=20) | 70% | 90% | **95%** | 90% |
| Implicit Clue (n=15) | **93%** | 80% | 80% | 87% |
| Multi-line Cloud Log (n=15) | **93%** | 87% | **93%** | **93%** |

---

## 3. Per-class breakdown

### F1 per class (precision / recall)

| Class | Base, test | **run2, test** | Base, gold | **run2, gold** | run3, gold |
|---|---|---|---|---|---|
| Authentication failure | 1.00 (1.00/1.00) | 1.00 | **0.91** (0.83/1.00) | 0.84 (0.89/0.80) | 0.84 |
| Database connection failure | 0.78 (1.00/**0.64**) | **1.00** | 0.67 (1.00/**0.50**) | **0.89** (1.00/0.80) | **0.95** |
| Memory exhaustion | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Network timeout | 0.86 (**0.75**/1.00) | **1.00** | 0.77 (**0.62**/1.00) | **0.91** (0.83/1.00) | **0.95** |
| Configuration error | 1.00 | 1.00 | 0.82 (1.00/0.70) | **0.90** (0.90/0.90) | 0.80 |

### Confusion matrices: gold benchmark (rows = true, columns = predicted)

**Base**

| true \ pred | Auth | DB | Mem | Net | Conf | INV |
|---|---|---|---|---|---|---|
| **Auth** | **10** | · | · | · | · | · |
| **DB** | · | **5** | · | **5** | · | · |
| **Mem** | · | · | **10** | · | · | · |
| **Net** | · | · | · | **10** | · | · |
| **Conf** | 2 | · | · | 1 | **7** | · |

**Fine-tuned (run2)**

| true \ pred | Auth | DB | Mem | Net | Conf | INV |
|---|---|---|---|---|---|---|
| **Auth** | **8** | · | · | 1 | 1 | · |
| **DB** | · | **8** | · | 1 | · | 1 |
| **Mem** | · | · | **10** | · | · | · |
| **Net** | · | · | · | **10** | · | · |
| **Conf** | 1 | · | · | · | **9** | · |

The base model's errors sit in **one block (DB → Net: 5 of 8 gold errors)**. Fine-tuning breaks that block up. The errors that remain are scattered and single.

---

## 4. Where the fine-tuned model shines ✨

### 4.1 Separating database failures from network timeouts (the main win)
The base model sees "timeout" and answers **Network timeout**, even when the timeout is on a database socket. Fine-tuning taught it to look at what timed out:

| Gold # | Log (abridged) | Base | Fine-tuned |
|---|---|---|---|
| 1 | `startup db ping failed … dial tcp <IP>:5432: i/o timeout` | ❌ Network | ✅ **Database** |
| 2 | `pymongo.errors.ServerSelectionTimeoutError: <IP>:27017: timed out` | ❌ Network | ✅ **Database** |
| 3 | `[ioredis] … connect ETIMEDOUT … port: 6379` | ❌ Network | ✅ **Database** |
| 4 | `HikariPool-2 … CommunicationsException … Connect timed out (<IP>:3306)` | ❌ Network | ✅ **Database** |
| test 27/30/36/48/63 | `nacosdb-mysql … Readiness probe failed: xenon.go:49 … dial` (×5) | ❌ Network | ✅ **Database** |

All 4 are **Boundary Traps**, which is why boundary-trap accuracy goes from **70% to 95%**.

### 4.2 Telling configuration errors apart from auth errors and timeouts
| Gold # | Log (abridged) | Base | Fine-tuned |
|---|---|---|---|
| 21 | `botocore … (AccessDenied) when calling the PutObject operation` (a bucket-policy misconfiguration) | ❌ Auth | ✅ **Config** |
| 30 | `kubectl describe pod orders-api … Pending … tls-certs volume` (multi-line) | ❌ Network | ✅ **Config** |

Configuration-error F1 on gold goes from **0.82 to 0.90**.

### 4.3 Machine-usable output
| | Base | Fine-tuned (run2) |
|---|---|---|
| Strict JSON (the whole output parses) | 100% | 99.2% |
| **Schema-valid** (3 keys, confidence in [0, 1]) | **4.8%** | **99.2%** |
| Confidence scale | `90`, `1`, `100` (percent or integer) | `0.91`, `0.95` (0–1, as trained) |
| Category outside the 5 labels | 0% | 1.6% |

The base model's JSON parses, but it almost never matches the schema, so a downstream consumer would reject nearly every answer.

### 4.4 Same cost, small adapter
- **run2 adds 1.6M trainable parameters**, 0.05% of the 3.09B model, in a **6.6 MB** adapter.
- Inference speed drops only about 5% (48 vs 50–53 tok/s). Latency is about 1.5 s per log on an M4.
- Training took **43 minutes** on a 16 GB laptop, peaking at 11.3 GB of unified memory.

---

## 5. Where it does NOT shine ⚠️

| Issue | Evidence |
|---|---|
| **Authentication regressions** | Auth F1 on gold drops from **0.91 to 0.84**. The fine-tuned model misreads 2 auth logs the base got right: a Kerberos `TGS_REQ … authtime 0` (→ Network), and an ECR image pull rejected because the token expired (→ Config). Implicit-clue accuracy drops from **93% to 80%**. |
| **One repetition loop** | Gold #7 (a PgBouncer `connect failed` line): run2 started writing the right category, then looped (`…LOGCLOCKLOGLOG…`) until it hit 256 tokens. The output was cut off and scored as invalid. |
| **Invented labels** | run3 and run1 answered "Container start failure" for a runc/containerd permission error, which isn't one of the 5 classes. |
| **Reasons can be factually wrong** | The category is right, but the explanation hallucinates details: *"MySQL backend did not answer on **port 53**"* (that's DNS), and *"MySQL server on **port 5432**"* (that's PostgreSQL). **Don't show `reason` to operators as an authoritative root cause.** |
| **Confidence has no signal** | On gold, the average confidence is **0.937 when correct and 0.933 when wrong**. ECE is low (0.019) only because accuracy (0.90) happens to sit near the constant confidence. **Confidence can't be used to triage uncertain predictions.** |

**Recommended inference guards:**
- set `max_tokens` to about 96 (targets are at most 57 tokens),
- validate the label against the 5 classes, with a fallback,
- add a repetition penalty,
- treat `reason` as a hint, not ground truth.

---

## 6. Ablation studies

### 6.1 Ablations run

#### A1. Fine-tuning vs no fine-tuning (base model)
The comparison in sections 2–5. **Fine-tuning helps on every axis except auth recall and implicit clues.**

#### A2. LoRA capacity and learning rate (3-arm sweep)
All arms share: 4-bit base, attention-only LoRA (q/k/v/o) on the last 16 of 36 layers, `scale=2.0` (α = 2r), dropout 0.05, `mask_prompt`, batch 4, `max_seq_length=768`, seed 42, early stopping with patience 3.

| Run | Rank | LR | Trainable params | Best step | Best val loss | Stopped at | Train time | Peak mem | Pooled macro F1 | Pooled acc |
|---|---|---|---|---|---|---|---|---|---|---|
| run1 | 16 | 1e-4 | 3.28M | 550 | 0.1628 | 688* | 67.6 min | 11.36 GB | 0.926 | 90.3% |
| **run2** | **8** | **2e-4** | **1.64M** | **300** | 0.1604 | 450 | **42.6 min** | 11.33 GB | **0.963** | **96.0%** |
| run3 | 32 | 5e-5 | 6.55M | 500 | **0.1592** | 650 | 63.0 min | 11.42 GB | **0.964** | **96.0%** |

\*run1's patience ran out at its final evaluation, so it effectively finished all 688 steps.

**What this shows:**
- **4× more adapter capacity bought nothing.** Rank 8 matches rank 32 (0.9634 vs 0.9636, less than one row apart) with 4× fewer parameters.
- **The middle arm was the worst.** run1 (r16, LR 1e-4) trails both others, mainly because it **broke the JSON on 5 test rows** (unescaped quotes in `reason`). Its categories were right; the JSON wasn't.
- **A higher LR converges faster:** run2 peaked at step 300, run3 at 500, run1 at 550.
- **Caveat:** rank, LR and epoch budget changed **together** in each arm, so the effects are confounded. This is a sweep, not a clean one-factor-at-a-time ablation.

#### A3. Choosing the adapter: validation loss vs benchmark
| Criterion | Picks | Why it's not decisive |
|---|---|---|
| Validation loss (48 rows) | run3 (0.1592) | Gaps of 0.001–0.004 are noise. Val loss measures likelihood of the whole JSON text (including the free-text `reason`), not whether the category is right. |
| Held-out macro F1 (124 rows) | run3 = run2 (0.9636 vs 0.9634) | A tie. |
| **Tie rule** (smaller rank within 0.5 pp) | **run2** | Same quality, 4× smaller (6.6 MB vs 26.2 MB), 6–15% faster to generate. |

**Takeaway:** val-loss ranking **didn't predict** benchmark ranking. run1 is 3rd on val loss *and* clearly 3rd on the benchmark; run2 and run3 swap places. Pick adapters by task metrics on held-out data, not by val loss alone.

#### A4. Early stopping: best checkpoint vs last checkpoint (validation loss)
| Run | Best val loss (step) | Val loss at stop (step) | Degradation |
|---|---|---|---|
| run1 | 0.1628 (550) | 0.1670 (688) | +2.6% |
| run2 | 0.1604 (300) | 0.1841 (450) | **+14.8%** |
| run3 | 0.1592 (500) | 0.1732 (650) | +8.8% |

Every arm **overfits after its best step**: train loss keeps falling (to 0.06–0.08) while val loss rises. Run2's high LR overfits fastest. Without early stopping and best-checkpoint export, the shipped run2 adapter would have been noticeably worse.

#### A5. Sequence length: 512 vs 768 tokens (data-level)
With `max_seq_length=512`, **8 rows (7 train, 1 test) would be truncated**. mlx-lm truncates from the end, which is exactly where the assistant label is. All 8 are EC2 `UnauthorizedOperation` events carrying a long base64 blob. Raising the limit to 768 covers 100% of rows, and peak memory stays under the 12.7 GB GPU limit. _(This is analysis of the data, not a trained comparison.)_

### 6.2 Ablations not run (recommended next)

| # | Ablation | Question it answers | Priority |
|---|---|---|---|
| N1 | **Prompt-engineered base** (state the 0–1 confidence scale, add few-shot examples of DB vs Net) | How much of the lift is just format and instructions? This is the fairest baseline. | 🔴 High |
| N2 | **Seed variance** (3 seeds × run2 config) | Is the run2 ≈ run3 > run1 ordering real, or seed noise? | 🔴 High |
| N3 | **Rank with LR held fixed** (r8/16/32 at the same LR) | Separates the capacity effect from the LR effect, which A2 confounds. | 🟠 Medium |
| N4 | `mask_prompt: false` | Does training on the prompt tokens hurt or help? | 🟠 Medium |
| N5 | Attention-only vs attention + MLP (`gate/up/down_proj`) | Would adapting the MLP layers fix the auth and implicit-clue regressions? | 🟠 Medium |
| N6 | `num_layers` 16 vs 36 | Does adapting the lower layers help with the raw-format gold logs? | 🟡 Low |
| N7 | **Data: without the 653 synthetic training rows** | How much do the synthetic rows help or hurt real-log accuracy? | 🔴 High |
| N8 | Decoding guards (max_tokens 96, repetition penalty, label constraint) | Do they remove the repetition loop and invented labels at no accuracy cost? | 🟠 Medium |
| N9 | **Real-infra held-out set** with a "none of these" class | Accuracy on genuinely unseen production logs. Today's gold set was written by the same project that built the training data. | 🔴 High |

---

## 7. Limitations

- **Small eval sets:** gold has 50 rows (1 row = 2 pp), and test has 74 rows but only 44 distinct templates. The ordering of the fine-tuned models isn't statistically settled; the gap from base to fine-tuned is clearer.
- **Test is easy:** it's in-distribution with normalised formatting, and its labels come from the project's own curation rules, not independent annotators.
- **No "none of these" class:** the model always picks one of the 5, even for healthy or irrelevant logs.
- **Gold is hand-written:** realistic, but written by the same project that generated the synthetic training rows. Treat 90% as an **upper bound** on accuracy for real, unseen production logs.
- **Single seed** for every run.

---

## 8. Reproduce

```bash
# train the sweep (~3 h on an M4 16 GB) and promote the val-loss winner
.venv/bin/python scripts/run_sweep.py
# evaluate base + each adapter
.venv/bin/python scripts/eval_benchmark.py --output eval/base_results.json
.venv/bin/python scripts/eval_benchmark.py --adapter-path experiments/run2_r8_lr2e4/best_adapter --output eval/run2_r8_lr2e4_results.json
# compare, write eval/comparison_report.md, log to W&B, promote the benchmark winner
.venv/bin/python scripts/eval_benchmark.py --compare
```

**Artifacts:** `eval/comparison.json` · `eval/comparison_report.md` (every win and regression, with model reasons) · `eval/*_results.json` (per-row outputs) · `experiments/sweep_summary.csv` · `adapters/winner_metadata.json`
