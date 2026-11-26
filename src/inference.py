"""FaultIQ inference engine: one base model in memory, LoRA hot-swap, Phase 3 guardrails.

    from src.inference import FaultIQEngine
    engine = FaultIQEngine()                       # loads base + ./adapters once
    r = engine.classify(log_line)                  # mode="finetuned" (LoRA active)
    r = engine.classify(log_line, mode="base")     # same weights in memory, LoRA scale -> 0.0

    .venv/bin/python src/inference.py "Nov 21 08:52:45 ... Out of Memory: Killed process 4242 (mrtg)."
    echo "<log>" | .venv/bin/python src/inference.py --mode base -

Hot-swap: mlx-lm's LoRALinear computes  y = W·x + scale·(B·A·x).  The engine keeps a handle to
every LoRA layer and sets `scale` to 0.0 for mode="base". The adapter term then adds exactly zero,
so the output equals the base model's, and nothing is reloaded from disk. mode="finetuned" restores
each layer's trained scale (2.0 here, i.e. alpha = 2·rank).

Guardrails (defaults, from the Phase 3 evaluation):
    greedy decoding (temp=0.0) · repetition_penalty=1.1 over the last 20 tokens · max_tokens=96
    (training targets are <= 57 tokens) · JSON parsing · 5-class taxonomy check · confidence in [0, 1]
Every result carries a `quality` block (schema / taxonomy / confidence validity, truncation,
latency_ms, tokens_per_sec) and `needs_review`. A prediction that fails validation is never
returned as a confident label.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
DEFAULT_ADAPTER = ROOT / "adapters"

CATEGORIES = ["Authentication failure", "Database connection failure", "Memory exhaustion",
              "Network timeout", "Configuration error"]
# Must match the training system prompt byte-for-byte (scripts/build_mlx_splits.py: SYSTEM).
SYSTEM_PROMPT = ("You are FaultIQ, a cloud infrastructure log triage classifier. Classify the input log into "
                 "exactly one category from: " + json.dumps(CATEGORIES) + ". Respond with valid JSON containing "
                 "keys: \"category\", \"reason\", and \"confidence\".")
_CANON = {c.lower(): c for c in CATEGORIES}
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S | re.I)
_CATEGORY_PREFIX = re.compile(r'^\s*\{\s*"category"\s*:\s*"([^"]+)"')

Mode = Literal["finetuned", "base"]


@dataclass(frozen=True)
class GenerationConfig:
    temp: float = 0.0
    repetition_penalty: float | None = 1.1
    repetition_context_size: int = 20
    max_tokens: int = 96

    @classmethod
    def raw(cls, max_tokens: int = 256) -> "GenerationConfig":
        """No guardrails: the exact decoding used by scripts/eval_benchmark.py (for parity tests)."""
        return cls(temp=0.0, repetition_penalty=None, max_tokens=max_tokens)


@dataclass
class Quality:
    strict_json: bool = False        # whole output is one JSON object
    schema_valid: bool = False       # category + reason (str) + confidence (number) present
    taxonomy_valid: bool = False     # category is one of the 5 canonical classes
    confidence_valid: bool = False   # 0 <= confidence <= 1
    truncated: bool = False          # stopped by max_tokens instead of end-of-turn
    salvaged: bool = False           # category recovered from a broken/truncated output
    latency_ms: float = 0.0
    tokens_per_sec: float = 0.0
    prompt_tokens: int = 0
    generation_tokens: int = 0


@dataclass
class Classification:
    category: str | None
    reason: str | None
    confidence: float | None
    mode: str
    needs_review: bool
    raw_output: str
    quality: Quality = field(default_factory=Quality)

    def to_dict(self) -> dict:
        return asdict(self)


def parse_and_score(raw: str, finish_reason: str | None) -> tuple[dict | None, Quality, str | None]:
    """Parse model output; return (parsed_obj, quality, canonical_category_or_None)."""
    q = Quality(truncated=finish_reason == "length")
    text = raw.strip()
    obj = None
    try:
        cand = json.loads(text)
        if isinstance(cand, dict):
            obj, q.strict_json = cand, True
    except json.JSONDecodeError:
        m = _FENCE.match(text)
        body = m.group(1) if m else text
        dec = json.JSONDecoder()
        for i, ch in enumerate(body):
            if ch == "{":
                try:
                    cand, _ = dec.raw_decode(body[i:])
                except json.JSONDecodeError:
                    continue
                if isinstance(cand, dict):
                    obj = cand
                    break

    category = None
    if obj is not None:
        cat, conf = obj.get("category"), obj.get("confidence")
        q.schema_valid = (isinstance(cat, str) and isinstance(obj.get("reason"), str)
                          and isinstance(conf, (int, float)) and not isinstance(conf, bool))
        category = _CANON.get(cat.strip().lower()) if isinstance(cat, str) else None
        q.taxonomy_valid = category is not None
        q.confidence_valid = q.schema_valid and 0.0 <= float(conf) <= 1.0
    else:
        # Broken/truncated JSON (e.g. a repetition loop): the category is emitted first, so it can
        # often still be recovered. Flagged as salvaged -> always needs_review.
        m = _CATEGORY_PREFIX.match(text)
        if m and m.group(1).strip().lower() in _CANON:
            category, q.salvaged, q.taxonomy_valid = _CANON[m.group(1).strip().lower()], True, True
    return obj, q, category


class FaultIQEngine:
    def __init__(self, model: str = DEFAULT_MODEL, adapter_path: str | Path | None = DEFAULT_ADAPTER,
                 config: GenerationConfig | None = None):
        from mlx_lm import load

        self.model_id = model
        self.adapter_path = str(adapter_path) if adapter_path else None
        self.config = config or GenerationConfig()
        self._lock = threading.Lock()
        t0 = time.perf_counter()
        self.model, self.tokenizer = load(model, adapter_path=self.adapter_path)
        self.load_seconds = time.perf_counter() - t0
        self.load_count = 1  # the base weights are read from disk exactly once per engine

        from mlx_lm.tuner.lora import LoRALinear
        try:
            from mlx_lm.tuner.dora import DoRALinear
            lora_types: tuple = (LoRALinear, DoRALinear)
        except ImportError:
            lora_types = (LoRALinear,)
        self._lora = [m for _, m in self.model.named_modules() if isinstance(m, lora_types)]
        self._trained_scale = [m.scale for m in self._lora]
        if self.adapter_path and not self._lora:
            raise RuntimeError(f"no LoRA layers found after loading {self.adapter_path}")
        self._mode: Mode = "finetuned" if self._lora else "base"

    # -- mode switching ------------------------------------------------------------------------
    @property
    def mode(self) -> Mode:
        return self._mode

    @property
    def num_lora_layers(self) -> int:
        return len(self._lora)

    def set_mode(self, mode: Mode) -> None:
        if mode not in ("finetuned", "base"):
            raise ValueError(f"mode must be 'finetuned' or 'base', got {mode!r}")
        if mode == "finetuned" and not self._lora:
            raise RuntimeError("engine was created without an adapter; only mode='base' is available")
        for layer, s in zip(self._lora, self._trained_scale):
            layer.scale = s if mode == "finetuned" else 0.0
        self._mode = mode

    # -- inference -----------------------------------------------------------------------------
    def build_prompt(self, log: str) -> str:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": log}]
        return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def generate(self, prompt: str, config: GenerationConfig) -> tuple[str, object, float]:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        processors = (make_logits_processors(repetition_penalty=config.repetition_penalty,
                                             repetition_context_size=config.repetition_context_size)
                      if config.repetition_penalty else None)
        t0 = time.perf_counter()
        text, last = "", None
        for resp in stream_generate(self.model, self.tokenizer, prompt, max_tokens=config.max_tokens,
                                    sampler=make_sampler(temp=config.temp), logits_processors=processors):
            text += resp.text
            last = resp
        return text, last, (time.perf_counter() - t0) * 1000

    def complete(self, messages: list[dict], mode: Mode = "finetuned",
                 config: GenerationConfig | None = None) -> tuple[str, object, float]:
        """Generic chat completion with the FaultIQ system prompt injected when none is given
        (the adapter was trained only with it). Returns (text, last GenerationResponse, latency_ms)."""
        cfg = config or self.config
        if not messages or messages[0].get("role") != "system":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, *messages]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        with self._lock:  # mode is global model state: switch + generate atomically
            self.set_mode(mode)
            return self.generate(prompt, cfg)

    def classify(self, log: str, mode: Mode = "finetuned", config: GenerationConfig | None = None) -> Classification:
        raw, last, latency_ms = self.complete([{"role": "user", "content": log}], mode=mode, config=config)
        obj, q, category = parse_and_score(raw, getattr(last, "finish_reason", None))
        q.latency_ms = round(latency_ms, 1)
        q.tokens_per_sec = round(getattr(last, "generation_tps", 0.0), 1)
        q.prompt_tokens = getattr(last, "prompt_tokens", 0)
        q.generation_tokens = getattr(last, "generation_tokens", 0)

        ok = q.schema_valid and q.taxonomy_valid and q.confidence_valid and not q.truncated
        conf = float(obj["confidence"]) if ok else None
        return Classification(
            category=category,
            reason=obj.get("reason") if ok else None,
            confidence=conf,
            mode=mode,
            needs_review=not ok,
            raw_output=raw,
            quality=q,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Classify a log line with FaultIQ.")
    ap.add_argument("log", help="log text, or '-' to read from stdin")
    ap.add_argument("--mode", choices=["finetuned", "base"], default="finetuned")
    ap.add_argument("--adapter-path", default=str(DEFAULT_ADAPTER))
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    args = ap.parse_args()
    log = sys.stdin.read() if args.log == "-" else args.log
    engine = FaultIQEngine(adapter_path=args.adapter_path,
                           config=GenerationConfig(max_tokens=args.max_tokens,
                                                   repetition_penalty=args.repetition_penalty or None))
    print(json.dumps(engine.classify(log.strip(), mode=args.mode).to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
