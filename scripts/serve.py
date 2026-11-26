"""FaultIQ serving API (Phase 4.2 / 4.3).

    .venv/bin/python scripts/serve.py                 # http://127.0.0.1:8000  (docs at /docs)
    .venv/bin/python scripts/serve.py --port 9000 --max-pending 32

Endpoints
    GET  /health                 status, model, adapter metadata, process + Metal memory, queue stats
    POST /classify               {"log": "...", "mode": "finetuned"|"base"} -> classification + quality
    POST /compare                {"log": "...", "expected_category": "..."?} -> base vs finetuned A/B
    POST /v1/chat/completions    OpenAI-compatible (non-streaming)
    GET  /v1/models              OpenAI-compatible model list

Concurrency model
    mlx-lm generates on a thread-local Metal stream, and one Metal GPU runs one generation at a time
    anyway. All MLX work (model load + every generation) therefore runs on ONE dedicated worker
    thread. Concurrent HTTP requests queue in front of it; the event loop stays responsive (/health
    never blocks). When more than --max-pending requests are queued, the server answers 503 instead
    of letting latency grow without bound.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import psutil  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402

from src.inference import CATEGORIES, DEFAULT_ADAPTER, DEFAULT_MODEL, FaultIQEngine, GenerationConfig  # noqa: E402

SERVED_MODELS = {  # OpenAI "model" name -> engine mode
    "faultiq": "finetuned", "faultiq-finetuned": "finetuned", "faultiq-run2_r8_lr2e4": "finetuned",
    "faultiq-base": "base", DEFAULT_MODEL: "base",
}
MAX_LOG_CHARS = 8000          # ~2k tokens; training max_seq_length was 768 tokens
MAX_COMPLETION_TOKENS = 512


class State:
    engine: FaultIQEngine | None = None
    executor: ThreadPoolExecutor | None = None
    adapter_meta: dict = {}
    benchmark: dict = {}
    started: float = 0.0
    pending: int = 0
    served: int = 0
    rejected: int = 0
    max_pending: int = 16


S = State()


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
async def run_on_mlx(fn, *args):
    """Run fn on the single MLX worker thread, with backpressure."""
    if S.engine is None:
        raise HTTPException(503, "model is still loading")
    if S.pending >= S.max_pending:
        S.rejected += 1
        raise HTTPException(503, f"server busy: {S.pending} requests queued (max {S.max_pending})")
    S.pending += 1
    try:
        return await asyncio.get_running_loop().run_in_executor(S.executor, fn, *args)
    finally:
        S.pending -= 1
        S.served += 1


def load_adapter_meta() -> dict:
    d = Path(DEFAULT_ADAPTER)
    meta = json.loads((d / "winner_metadata.json").read_text()) if (d / "winner_metadata.json").exists() else {}
    cfg = json.loads((d / "adapter_config.json").read_text()) if (d / "adapter_config.json").exists() else {}
    w = d / "adapters.safetensors"
    lp = cfg.get("lora_parameters", {})
    return {
        "run": meta.get("winning_run"),
        "path": str(d.relative_to(ROOT)),
        "size_bytes": w.stat().st_size if w.exists() else None,
        "size_mb": round(w.stat().st_size / 1e6, 2) if w.exists() else None,
        "sha256": meta.get("adapters_sha256"),
        "rank": lp.get("rank"),
        "alpha": (lp.get("rank") or 0) * lp.get("scale", 0) or None,
        "num_layers": cfg.get("num_layers"),
        "best_step": meta.get("best_step"),
        "best_val_loss": meta.get("best_val_loss"),
        "generation": (meta.get("deployment") or {}).get("generation"),
    }


def load_benchmark_summary() -> dict:
    p = ROOT / "eval" / "comparison.json"
    if not p.exists():
        return {"available": False}
    c = json.loads(p.read_text())
    models = {m["name"]: m for m in c["models"]}
    winner = c["selection"]["winner"]

    def brief(m):
        return {"pooled_heldout": {k: round(v, 4) if isinstance(v, float) else v for k, v in m["pooled_heldout"].items()},
                **{ds: {k: round(m["datasets"][ds][k], 4) for k in ("accuracy", "macro_f1", "schema_validity")}
                   for ds in m["datasets"]}}

    return {"available": True, "source": "eval/comparison.json", "generated_at": c["generated_at"],
            "base": brief(models["base"]), "finetuned": {"name": winner, **brief(models[winner])},
            "selection_reason": c["selection"]["reason"]}


def result_payload(r) -> dict:
    return {
        "category": r.category, "reason": r.reason, "confidence": r.confidence,
        "mode": r.mode, "needs_review": r.needs_review,
        "quality": {
            "schema_valid": r.quality.schema_valid, "taxonomy_valid": r.quality.taxonomy_valid,
            "confidence_valid": r.quality.confidence_valid, "strict_json": r.quality.strict_json,
            "truncated": r.quality.truncated, "salvaged": r.quality.salvaged,
            "needs_review": r.needs_review,
        },
        "latency_ms": r.quality.latency_ms, "tokens_per_sec": r.quality.tokens_per_sec,
        "usage": {"prompt_tokens": r.quality.prompt_tokens, "completion_tokens": r.quality.generation_tokens},
        "raw_output": r.raw_output,
    }


# --------------------------------------------------------------------------------------------
# app
# --------------------------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    S.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
    S.started = time.time()
    t0 = time.perf_counter()
    S.engine = await asyncio.get_running_loop().run_in_executor(S.executor, FaultIQEngine)
    S.adapter_meta = load_adapter_meta()
    S.benchmark = load_benchmark_summary()
    print(f"[serve] FaultIQEngine ready in {time.perf_counter() - t0:.1f}s "
          f"({S.engine.num_lora_layers} LoRA layers, adapter {S.adapter_meta.get('run')})", flush=True)
    yield
    S.executor.shutdown(wait=True, cancel_futures=True)
    S.engine = None


app = FastAPI(title="FaultIQ", version="1.0", lifespan=lifespan,
              description="Cloud log triage classifier: Qwen2.5-3B-Instruct-4bit + LoRA (MLX).")


class ClassifyRequest(BaseModel):
    log: str = Field(..., min_length=1, max_length=MAX_LOG_CHARS)
    mode: Literal["finetuned", "base"] = "finetuned"


class CompareRequest(BaseModel):
    log: str = Field(..., min_length=1, max_length=MAX_LOG_CHARS)
    expected_category: str | None = None

    @field_validator("expected_category")
    @classmethod
    def _canonical(cls, v):
        if v is None:
            return v
        canon = {c.lower(): c for c in CATEGORIES}.get(v.strip().lower())
        if canon is None:
            raise ValueError(f"expected_category must be one of {CATEGORIES}")
        return canon


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model: str = "faultiq"
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float | None = 0.0
    max_tokens: int | None = None
    repetition_penalty: float | None = None
    stream: bool = False


@app.get("/health")
async def health():
    proc = psutil.Process(os.getpid())
    mem = {"process_rss_mb": round(proc.memory_info().rss / 1e6, 1)}
    try:
        import mlx.core as mx
        mem.update(metal_active_mb=round(mx.get_active_memory() / 1e6, 1),
                   metal_peak_mb=round(mx.get_peak_memory() / 1e6, 1),
                   metal_cache_mb=round(mx.get_cache_memory() / 1e6, 1))
    except Exception:  # noqa: BLE001
        pass
    return {
        "status": "ok" if S.engine else "loading",
        "model": DEFAULT_MODEL,
        "adapter": S.adapter_meta,
        "lora_layers": S.engine.num_lora_layers if S.engine else None,
        "default_mode": "finetuned",
        "generation_defaults": S.engine and vars(S.engine.config),
        "memory": mem,
        "queue": {"pending": S.pending, "max_pending": S.max_pending, "served": S.served, "rejected": S.rejected},
        "uptime_sec": round(time.time() - S.started, 1),
    }


@app.post("/classify")
async def classify(req: ClassifyRequest):
    r = await run_on_mlx(S.engine.classify, req.log, req.mode)
    return result_payload(r)


@app.post("/compare")
async def compare(req: CompareRequest):
    def both(log):
        return S.engine.classify(log, "base"), S.engine.classify(log, "finetuned")

    base, ft = await run_on_mlx(both, req.log)
    out = {}
    for name, r in (("base", base), ("finetuned", ft)):
        p = result_payload(r)
        p["scores"] = {
            "schema_valid": r.quality.schema_valid,
            "taxonomy_match": r.quality.taxonomy_valid,
            "confidence_valid": r.quality.confidence_valid,
            "correct": (r.category == req.expected_category) if req.expected_category else None,
            "latency_ms": r.quality.latency_ms,
        }
        out[name] = p
    return {
        "log": req.log,
        "expected_category": req.expected_category,
        "base": out["base"],
        "finetuned": out["finetuned"],
        "agreement": base.category == ft.category,
        "verdict": (None if not req.expected_category else
                    "both_correct" if base.category == ft.category == req.expected_category else
                    "finetuned_wins" if ft.category == req.expected_category else
                    "base_wins" if base.category == req.expected_category else "both_wrong"),
        "benchmark_summary": S.benchmark,
    }


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": m, "object": "model", "owned_by": "faultiq",
                                        "faultiq_mode": mode} for m, mode in SERVED_MODELS.items()]}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    if req.stream:
        raise HTTPException(400, "stream=true is not supported; send stream=false")
    mode = SERVED_MODELS.get(req.model)
    if mode is None:
        raise HTTPException(404, f"unknown model {req.model!r}; available: {list(SERVED_MODELS)}")
    base_cfg = S.engine.config
    cfg = GenerationConfig(
        temp=req.temperature or 0.0,
        repetition_penalty=req.repetition_penalty if req.repetition_penalty is not None else base_cfg.repetition_penalty,
        repetition_context_size=base_cfg.repetition_context_size,
        max_tokens=min(req.max_tokens or base_cfg.max_tokens, MAX_COMPLETION_TOKENS),
    )
    msgs = [m.model_dump() for m in req.messages]
    text, last, latency_ms = await run_on_mlx(S.engine.complete, msgs, mode, cfg)
    pt, ct = getattr(last, "prompt_tokens", 0), getattr(last, "generation_tokens", 0)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": "length" if getattr(last, "finish_reason", None) == "length" else "stop"}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
        "faultiq": {"mode": mode, "latency_ms": round(latency_ms, 1),
                    "tokens_per_sec": round(getattr(last, "generation_tps", 0.0), 1)},
    }


def main() -> int:
    import uvicorn

    ap = argparse.ArgumentParser(description="FaultIQ serving API")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-pending", type=int, default=16, help="queued requests before answering 503")
    args = ap.parse_args()
    S.max_pending = args.max_pending
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
