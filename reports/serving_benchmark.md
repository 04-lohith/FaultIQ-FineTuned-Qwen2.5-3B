# FaultIQ Serving Benchmark

_Measured 2026-11-26T15:11:58.778329+00:00 on Apple M4 (16 GB), macOS-26.6.2-arm64-arm-64bit._

**Server:** `scripts/serve.py` (FastAPI + uvicorn, 1 process) · **Model:** `mlx-community/Qwen2.5-3B-Instruct-4bit` + LoRA `run2_r8_lr2e4` (6.57 MB) · **Decoding:** greedy, repetition_penalty 1.1, max_tokens 96 · **Workload:** 24 real logs per level (gold_benchmark + test, fixed shuffle), 3 warmup requests.

## Results: `POST /classify`

| Concurrency | Requests | Error rate | P50 latency | P95 latency | Throughput | Aggregate tok/s | Per-request tok/s | Mean queue wait | Accuracy |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 24 | 0% | 1089 ms | 1332 ms | 0.87 req/s | 35.1 | 52.8 | 2 ms | 95.8% |
| 2 | 24 | 0% | 2288 ms | 2759 ms | 0.84 req/s | 34.0 | 51.5 | 1124 ms | 95.8% |
| 4 | 24 | 0% | 4393 ms | 5130 ms | 0.87 req/s | 35.1 | 53.1 | 3109 ms | 95.8% |
| 8 | 24 | 0% | 8770 ms | 9557 ms | 0.88 req/s | 35.4 | 53.8 | 6585 ms | 95.8% |

**Max sustainable concurrency: 2** (highest level with 0% errors and P95 ≤ 5000.0 ms).

### Interpretation

- **Throughput stays flat at about 0.84–0.88 req/s** regardless of concurrency. All generation runs on one MLX worker (one Metal command stream), so concurrent requests are **serialised, not batched**.
- **Latency grows roughly linearly with concurrency**, and almost all of the increase is queue wait (generation itself stays about 1152 ms per request).
- **Accuracy is the same at every level** (same deterministic outputs), so load doesn't affect quality.
- Little's law: at ~0.88 req/s, a 5 s latency budget allows about 4.4 requests in flight. Measured: c=1 P95 1.33 s, c=2 P95 2.76 s, c=4 P95 5.13 s, c=8 P95 9.56 s, so the SLO holds up to c=2 and c=4 sits right at the edge. Beyond that, the server's `--max-pending` limit answers 503 instead of letting latency grow without bound.
- To scale: batch generation (e.g. `mlx_lm.server` / `BatchGenerator`), run more processes on bigger unified-memory machines, or put a queue in front with a small (2–4) concurrency per instance.

## Memory

| | RSS | Metal active | Metal peak |
|---|---|---|---|
| before load test | 628.8 MB | 1736.2 MB | 1736.2 MB |
| after load test | 349.5 MB | 1742.8 MB | 2151.9 MB |

## Endpoint verification

**`POST /compare`** (A/B, base vs fine-tuned)

| Case | Expected | Base | Fine-tuned | Verdict | Schema valid (base / FT) | Latency (base / FT) |
|---|---|---|---|---|---|---|
| gold_benchmark #1 | Database connection failure | Network timeout | Database connection failure | `finetuned_wins` | True / True | 1113 / 1177 ms |
| gold_benchmark #21 | Configuration error | Authentication failure | Configuration error | `finetuned_wins` | True / True | 1216 / 1121 ms |
| test #2 | Memory exhaustion | Memory exhaustion | Memory exhaustion | `both_correct` | True / True | 1131 / 1069 ms |

**`POST /v1/chat/completions`** (OpenAI-compatible)

| Case | Status | finish_reason | usage (prompt / completion / total) | Content is JSON | Category |
|---|---|---|---|---|---|
| faultiq, user message only | 200 | stop | 195 / 40 / 235 | True | Database connection failure |
| faultiq-base, user message only | 200 | stop | 195 / 41 / 236 | True | Network timeout |
| faultiq, explicit system prompt | 200 | stop | 132 / 39 / 171 | True | Configuration error |

**Validation**: empty log -> 422: 422 ✅ · unknown model -> 404: 404 ✅ · bad expected_category -> 422: 422 ✅

**All endpoint checks passed: ✅ yes** · server shut down cleanly: ✅

_Raw data: `eval/serving_benchmark.json`. Reproduce: `.venv/bin/python scripts/benchmark_serving.py`._
