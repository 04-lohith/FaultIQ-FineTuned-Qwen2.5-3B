"""Phase 4.2 / 4.3: start scripts/serve.py, benchmark /classify under concurrency, verify every endpoint.

    .venv/bin/python scripts/benchmark_serving.py
    .venv/bin/python scripts/benchmark_serving.py --levels 1 2 4 8 --requests 24 --slo-p95-ms 5000

1. Starts the server on 127.0.0.1:<port> (fails fast if the port is taken) and waits for /health.
2. Sends warmup requests, then for each concurrency level sends the SAME --requests real logs
   (gold_benchmark + test, fixed shuffle) through /classify, with exactly `level` requests in flight.
3. Sends 3 /compare and 3 /v1/chat/completions requests and validates their response shape,
   plus 2 negative checks (bad payload -> 422, unknown model -> 404).
4. Shuts the server down (SIGINT, then SIGKILL after a timeout) and confirms the port is released.
Writes eval/serving_benchmark.json and reports/serving_benchmark.md.

"Max sustainable concurrency" = the highest tested level with 0% errors and P95 latency within
--slo-p95-ms. All generation is serialised on one MLX/Metal worker, so extra concurrency adds
queueing delay, not throughput.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import random
import signal
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
CATS = ["Authentication failure", "Database connection failure", "Memory exhaustion",
        "Network timeout", "Configuration error"]


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    f, c = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def port_open(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def load_logs(seed: int = 0) -> list[dict]:
    out = []
    for ds in ("gold_benchmark", "test"):
        for i, line in enumerate((ROOT / "mlx_data" / f"{ds}.jsonl").read_text().splitlines()):
            if line.strip():
                r = json.loads(line)
                out.append({"dataset": ds, "idx": i + 1, "log": r["messages"][1]["content"],
                            "expected": json.loads(r["messages"][2]["content"])["category"]})
    random.Random(seed).shuffle(out)
    return out


def hw_info() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version()}
    try:
        info["chip"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                      text=True).stdout.strip()
        info["memory_gb"] = round(int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                                     text=True).stdout) / 2**30)
    except Exception:  # noqa: BLE001
        pass
    return info


# --------------------------------------------------------------------------------------------
async def run_level(client: httpx.AsyncClient, base: str, logs: list[dict], level: int) -> dict:
    sem = asyncio.Semaphore(level)
    recs = []

    async def one(item):
        async with sem:
            t0 = time.perf_counter()
            try:
                r = await client.post(f"{base}/classify", json={"log": item["log"]})
                lat = (time.perf_counter() - t0) * 1000
                if r.status_code != 200:
                    recs.append({"ok": False, "status": r.status_code, "client_ms": lat})
                    return
                j = r.json()
                recs.append({"ok": True, "status": 200, "client_ms": lat, "server_ms": j["latency_ms"],
                             "tps": j["tokens_per_sec"], "completion_tokens": j["usage"]["completion_tokens"],
                             "correct": j["category"] == item["expected"], "needs_review": j["needs_review"]})
            except Exception as e:  # noqa: BLE001
                recs.append({"ok": False, "status": type(e).__name__, "client_ms": (time.perf_counter() - t0) * 1000})

    t0 = time.perf_counter()
    await asyncio.gather(*(one(x) for x in logs))
    wall = time.perf_counter() - t0
    ok = [r for r in recs if r["ok"]]
    lat = [r["client_ms"] for r in ok]
    return {
        "concurrency": level,
        "requests": len(recs),
        "errors": len(recs) - len(ok),
        "error_rate": (len(recs) - len(ok)) / len(recs),
        "wall_sec": round(wall, 2),
        "throughput_rps": round(len(ok) / wall, 3),
        "aggregate_tokens_per_sec": round(sum(r["completion_tokens"] for r in ok) / wall, 1),
        "per_request_tokens_per_sec": round(statistics.mean(r["tps"] for r in ok), 1) if ok else None,
        "p50_latency_ms": round(pct(lat, 50), 1) if lat else None,
        "p95_latency_ms": round(pct(lat, 95), 1) if lat else None,
        "max_latency_ms": round(max(lat), 1) if lat else None,
        "mean_server_generation_ms": round(statistics.mean(r["server_ms"] for r in ok), 1) if ok else None,
        "mean_queue_wait_ms": round(statistics.mean(r["client_ms"] - r["server_ms"] for r in ok), 1) if ok else None,
        "accuracy": round(sum(r["correct"] for r in ok) / len(ok), 4) if ok else None,
        "needs_review": sum(r["needs_review"] for r in ok),
        "status_codes": sorted({str(r["status"]) for r in recs}),
    }


async def endpoint_checks(client: httpx.AsyncClient, base: str, logs: list[dict]) -> dict:
    checks = {"compare": [], "chat_completions": [], "negative": []}
    by_key = {(x["dataset"], x["idx"]): x for x in logs}
    # 3 real /compare cases: two known base failures (gold #1 DB-vs-Net, gold #21 Config-vs-Auth) + a test row
    for key in (("gold_benchmark", 1), ("gold_benchmark", 21), ("test", 2)):
        item = by_key[key]
        r = await client.post(f"{base}/compare", json={"log": item["log"], "expected_category": item["expected"]})
        j = r.json() if r.status_code == 200 else {}
        shape_ok = r.status_code == 200 and all(k in j for k in ("base", "finetuned", "verdict", "benchmark_summary")) \
            and all(k in j["base"]["scores"] for k in ("schema_valid", "taxonomy_match", "correct", "latency_ms"))
        checks["compare"].append({
            "case": f"{key[0]} #{key[1]}", "status": r.status_code, "shape_ok": shape_ok,
            "expected": item["expected"], "base": j.get("base", {}).get("category"),
            "finetuned": j.get("finetuned", {}).get("category"), "verdict": j.get("verdict"),
            "base_schema_valid": j.get("base", {}).get("scores", {}).get("schema_valid"),
            "finetuned_schema_valid": j.get("finetuned", {}).get("scores", {}).get("schema_valid"),
            "base_ms": j.get("base", {}).get("latency_ms"), "finetuned_ms": j.get("finetuned", {}).get("latency_ms"),
            "benchmark_summary_present": bool(j.get("benchmark_summary", {}).get("available")),
        })
    # 3 OpenAI-compatible requests
    item = by_key[("gold_benchmark", 2)]
    # the canonical training system prompt, taken from the data itself
    SYSTEM_PROMPT = json.loads((ROOT / "mlx_data" / "test.jsonl").read_text().splitlines()[0])["messages"][0]["content"]
    payloads = [
        ("faultiq, user message only", {"model": "faultiq", "messages": [{"role": "user", "content": item["log"]}]}),
        ("faultiq-base, user message only", {"model": "faultiq-base", "messages": [{"role": "user", "content": item["log"]}]}),
        ("faultiq, explicit system prompt", {"model": "faultiq", "temperature": 0, "max_tokens": 96, "messages": [
            {"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": by_key[("test", 1)]["log"]}]}),
    ]
    for label, payload in payloads:
        r = await client.post(f"{base}/v1/chat/completions", json=payload)
        j = r.json() if r.status_code == 200 else {}
        content = (j.get("choices") or [{}])[0].get("message", {}).get("content")
        try:
            parsed = json.loads(content) if content else None
        except json.JSONDecodeError:
            parsed = None
        u = j.get("usage", {})
        shape_ok = (r.status_code == 200 and j.get("object") == "chat.completion" and content is not None
                    and j["choices"][0]["message"]["role"] == "assistant"
                    and u.get("total_tokens") == u.get("prompt_tokens", 0) + u.get("completion_tokens", 0) > 0)
        checks["chat_completions"].append({"case": label, "status": r.status_code, "shape_ok": shape_ok,
                                           "finish_reason": (j.get("choices") or [{}])[0].get("finish_reason"),
                                           "usage": u, "content_is_json": parsed is not None,
                                           "category": (parsed or {}).get("category") if isinstance(parsed, dict) else None,
                                           "content": (content or "")[:200]})
    # negative checks
    r1 = await client.post(f"{base}/classify", json={"log": ""})
    r2 = await client.post(f"{base}/v1/chat/completions", json={"model": "gpt-4", "messages": [{"role": "user", "content": "x"}]})
    r3 = await client.post(f"{base}/compare", json={"log": "x", "expected_category": "Disk full"})
    checks["negative"] = [{"case": "empty log -> 422", "status": r1.status_code, "ok": r1.status_code == 422},
                          {"case": "unknown model -> 404", "status": r2.status_code, "ok": r2.status_code == 404},
                          {"case": "bad expected_category -> 422", "status": r3.status_code, "ok": r3.status_code == 422}]
    return checks


async def bench(args, base: str) -> dict:
    logs = load_logs()
    sample = logs[: args.requests]
    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
        health_before = (await client.get(f"{base}/health")).json()
        for item in logs[-args.warmup:]:
            await client.post(f"{base}/classify", json={"log": item["log"]})
        levels = []
        for lv in args.levels:
            res = await run_level(client, base, sample, lv)
            levels.append(res)
            print(f"  c={lv:<2} {res['requests']} req  err {res['error_rate']:.0%}  "
                  f"P50 {res['p50_latency_ms']:.0f} ms  P95 {res['p95_latency_ms']:.0f} ms  "
                  f"{res['throughput_rps']:.2f} req/s  {res['aggregate_tokens_per_sec']:.1f} tok/s agg  "
                  f"{res['per_request_tokens_per_sec']:.1f} tok/s per req  queue {res['mean_queue_wait_ms']:.0f} ms",
                  flush=True)
        checks = await endpoint_checks(client, base, logs)
        health_after = (await client.get(f"{base}/health")).json()
    return {"levels": levels, "checks": checks, "health_before": health_before, "health_after": health_after}


def write_report(out: dict, path: Path) -> None:
    L = ["# FaultIQ Serving Benchmark", "",
         f"_Measured {out['measured_at']} on {out['hardware'].get('chip', '?')} "
         f"({out['hardware'].get('memory_gb', '?')} GB), {out['hardware']['platform']}._", "",
         f"**Server:** `scripts/serve.py` (FastAPI + uvicorn, 1 process) · **Model:** `{out['model']}` + LoRA "
         f"`{out['adapter'].get('run')}` ({out['adapter'].get('size_mb')} MB) · **Decoding:** greedy, "
         f"repetition_penalty 1.1, max_tokens 96 · **Workload:** {out['config']['requests']} real logs per level "
         f"(gold_benchmark + test, fixed shuffle), {out['config']['warmup']} warmup requests.", "",
         "## Results: `POST /classify`", "",
         "| Concurrency | Requests | Error rate | P50 latency | P95 latency | Throughput | Aggregate tok/s | Per-request tok/s | Mean queue wait | Accuracy |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in out["levels"]:
        L.append(f"| {r['concurrency']} | {r['requests']} | {r['error_rate']:.0%} | {r['p50_latency_ms']:.0f} ms | "
                 f"{r['p95_latency_ms']:.0f} ms | {r['throughput_rps']:.2f} req/s | {r['aggregate_tokens_per_sec']:.1f} | "
                 f"{r['per_request_tokens_per_sec']:.1f} | {r['mean_queue_wait_ms']:.0f} ms | {r['accuracy']:.1%} |")
    s = out["summary"]
    L += ["", f"**Max sustainable concurrency: {s['max_sustainable_concurrency']}** "
              f"(highest level with 0% errors and P95 ≤ {s['slo_p95_ms']} ms).", "",
          "### Interpretation", "",
          f"- **Throughput stays flat at about {s['throughput_rps_range'][0]:.2f}–{s['throughput_rps_range'][1]:.2f} req/s** "
          "regardless of concurrency. All generation runs on one MLX worker (one Metal command stream), "
          "so concurrent requests are **serialised, not batched**.",
          "- **Latency grows roughly linearly with concurrency**, and almost all of the increase is queue wait "
          f"(generation itself stays about {s['mean_generation_ms']:.0f} ms per request).",
          "- **Accuracy is the same at every level** (same deterministic outputs), so load doesn't affect quality.",
          f"- Little's law: at ~{s['throughput_rps_range'][1]:.2f} req/s, a {s['slo_p95_ms'] / 1000:.0f} s latency budget "
          f"allows about {s['throughput_rps_range'][1] * s['slo_p95_ms'] / 1000:.1f} requests in flight. Measured: "
          + ", ".join(f"c={r['concurrency']} P95 {r['p95_latency_ms'] / 1000:.2f} s" for r in out["levels"])
          + f", so the SLO holds up to c={s['max_sustainable_concurrency']} and c=4 sits right at the edge. "
          "Beyond that, the server's `--max-pending` limit answers 503 instead of letting latency grow without bound.",
          "- To scale: batch generation (e.g. `mlx_lm.server` / `BatchGenerator`), run more processes on bigger "
          "unified-memory machines, or put a queue in front with a small (2–4) concurrency per instance.", "",
          "## Memory", "",
          f"| | RSS | Metal active | Metal peak |", "|---|---|---|---|",
          f"| before load test | {out['health_before']['memory'].get('process_rss_mb')} MB | "
          f"{out['health_before']['memory'].get('metal_active_mb')} MB | {out['health_before']['memory'].get('metal_peak_mb')} MB |",
          f"| after load test | {out['health_after']['memory'].get('process_rss_mb')} MB | "
          f"{out['health_after']['memory'].get('metal_active_mb')} MB | {out['health_after']['memory'].get('metal_peak_mb')} MB |",
          "", "## Endpoint verification", "", "**`POST /compare`** (A/B, base vs fine-tuned)", "",
          "| Case | Expected | Base | Fine-tuned | Verdict | Schema valid (base / FT) | Latency (base / FT) |",
          "|---|---|---|---|---|---|---|"]
    for c in out["checks"]["compare"]:
        L.append(f"| {c['case']} | {c['expected']} | {c['base']} | {c['finetuned']} | `{c['verdict']}` | "
                 f"{c['base_schema_valid']} / {c['finetuned_schema_valid']} | {c['base_ms']:.0f} / {c['finetuned_ms']:.0f} ms |")
    L += ["", "**`POST /v1/chat/completions`** (OpenAI-compatible)", "",
          "| Case | Status | finish_reason | usage (prompt / completion / total) | Content is JSON | Category |",
          "|---|---|---|---|---|---|"]
    for c in out["checks"]["chat_completions"]:
        u = c["usage"]
        L.append(f"| {c['case']} | {c['status']} | {c['finish_reason']} | {u.get('prompt_tokens')} / "
                 f"{u.get('completion_tokens')} / {u.get('total_tokens')} | {c['content_is_json']} | {c['category']} |")
    L += ["", "**Validation**: " + " · ".join(f"{c['case']}: {c['status']} {'✅' if c['ok'] else '❌'}"
                                            for c in out["checks"]["negative"]), "",
          f"**All endpoint checks passed: {'✅ yes' if s['endpoint_checks_passed'] else '❌ no'}** · "
          f"server shut down cleanly: {'✅' if out['shutdown']['clean'] else '❌'}", "",
          "_Raw data: `eval/serving_benchmark.json`. Reproduce: `.venv/bin/python scripts/benchmark_serving.py`._"]
    path.write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--requests", type=int, default=24, help="requests per concurrency level")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--slo-p95-ms", type=float, default=5000.0)
    ap.add_argument("--startup-timeout", type=float, default=300.0)
    args = ap.parse_args()

    if port_open(args.port):
        print(f"port {args.port} is already in use; stop that process or pass --port")
        return 2
    base = f"http://127.0.0.1:{args.port}"
    log_path = ROOT / "eval" / "serve_benchmark_server.log"
    max_pending = max(args.levels) * 2 + args.requests
    server = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "serve.py"), "--port", str(args.port),
                               "--max-pending", str(max_pending)],
                              cwd=ROOT, stdout=open(log_path, "w"), stderr=subprocess.STDOUT)
    print(f"server pid {server.pid}, waiting for {base}/health ...", flush=True)
    out: dict = {}
    try:
        t0 = time.time()
        while True:
            if server.poll() is not None:
                print(f"server exited early (rc={server.returncode}); see {log_path.relative_to(ROOT)}")
                return 1
            try:
                if httpx.get(f"{base}/health", timeout=2).json().get("status") == "ok":
                    break
            except Exception:  # noqa: BLE001
                pass
            if time.time() - t0 > args.startup_timeout:
                print("server did not become healthy in time")
                return 1
            time.sleep(1)
        startup = time.time() - t0
        print(f"server healthy after {startup:.1f}s; benchmarking /classify", flush=True)
        res = asyncio.run(bench(args, base))
    finally:
        server.send_signal(signal.SIGINT)
        try:
            rc = server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            rc = server.wait()
        released = not port_open(args.port)
        out["shutdown"] = {"returncode": rc, "port_released": released, "clean": released and rc in (0, -2)}
        print(f"server stopped (rc={rc}), port {args.port} released: {released}")

    levels = res["levels"]
    ok_levels = [r["concurrency"] for r in levels if r["error_rate"] == 0 and r["p95_latency_ms"] <= args.slo_p95_ms]
    checks = res["checks"]
    endpoint_ok = (all(c["shape_ok"] for c in checks["compare"]) and all(c["shape_ok"] for c in checks["chat_completions"])
                   and all(c["ok"] for c in checks["negative"]))
    out.update({
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "hardware": hw_info(),
        "model": res["health_before"]["model"],
        "adapter": res["health_before"]["adapter"],
        "config": {"levels": args.levels, "requests": args.requests, "warmup": args.warmup,
                   "slo_p95_ms": args.slo_p95_ms, "max_pending": max_pending, "startup_sec": round(startup, 1)},
        "levels": levels,
        "summary": {
            "max_sustainable_concurrency": max(ok_levels) if ok_levels else 0,
            "slo_p95_ms": args.slo_p95_ms,
            "throughput_rps_range": [min(r["throughput_rps"] for r in levels), max(r["throughput_rps"] for r in levels)],
            "mean_generation_ms": statistics.mean(r["mean_server_generation_ms"] for r in levels),
            "endpoint_checks_passed": endpoint_ok,
        },
        "checks": checks,
        "health_before": res["health_before"],
        "health_after": res["health_after"],
    })
    (ROOT / "eval" / "serving_benchmark.json").write_text(json.dumps(out, indent=2, default=str))
    (ROOT / "reports").mkdir(exist_ok=True)
    write_report(out, ROOT / "reports" / "serving_benchmark.md")

    print("\n=== /classify serving benchmark ===")
    print(f"{'conc':>4} {'err':>5} {'P50 ms':>8} {'P95 ms':>8} {'req/s':>7} {'agg tok/s':>10} {'tok/s/req':>10} {'queue ms':>9} {'acc':>6}")
    for r in levels:
        print(f"{r['concurrency']:>4} {r['error_rate']:>5.0%} {r['p50_latency_ms']:>8.0f} {r['p95_latency_ms']:>8.0f} "
              f"{r['throughput_rps']:>7.2f} {r['aggregate_tokens_per_sec']:>10.1f} {r['per_request_tokens_per_sec']:>10.1f} "
              f"{r['mean_queue_wait_ms']:>9.0f} {r['accuracy']:>6.1%}")
    print(f"max sustainable concurrency (0% errors, P95 <= {args.slo_p95_ms:.0f} ms): "
          f"{out['summary']['max_sustainable_concurrency']}")
    print("\n/compare:")
    for c in checks["compare"]:
        print(f"  {c['case']:<18} expected={c['expected']:<28} base={c['base']:<28} ft={c['finetuned']:<28} "
              f"{c['verdict']}  shape_ok={c['shape_ok']}")
    print("/v1/chat/completions:")
    for c in checks["chat_completions"]:
        print(f"  {c['case']:<34} {c['status']} finish={c['finish_reason']} usage={c['usage']} "
              f"json={c['content_is_json']} category={c['category']} shape_ok={c['shape_ok']}")
    print("negative: " + ", ".join(f"{c['case']}={c['status']}" for c in checks["negative"]))
    print(f"\nendpoint checks passed: {endpoint_ok} | wrote eval/serving_benchmark.json, reports/serving_benchmark.md")
    return 0 if endpoint_ok and out["shutdown"]["clean"] else 1


if __name__ == "__main__":
    sys.exit(main())
