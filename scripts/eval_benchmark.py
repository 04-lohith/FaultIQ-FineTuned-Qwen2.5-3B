"""Step 3.1 / 3.2: evaluate a model (base or base + LoRA adapter) on the FaultIQ benchmarks.

    # base-model baseline (Step 3.1)
    .venv/bin/python scripts/eval_benchmark.py --output eval/base_results.json
    # fine-tuned adapter (Step 3.2)
    .venv/bin/python scripts/eval_benchmark.py --adapter-path adapters --output eval/winner_results.json
    # quick smoke test
    .venv/bin/python scripts/eval_benchmark.py --limit 5 --output eval/smoke.json

For every row of each dataset the prompt is built exactly as in training:
tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True), i.e.
system + user turns followed by the assistant header. Decoding is greedy (make_sampler(temp=0.0)).
We call mlx_lm.stream_generate, the generator behind mlx_lm.generate (same sampler and stopping),
because its final response also reports token counts and tokens/sec.

Output JSON (one file per model):
    meta                       model, adapter, decoding settings, timestamps
    datasets.<name>.summary    JSON validity (strict + lenient + schema), accuracy, macro/weighted F1,
                               per-class P/R/F1, confusion matrix, latency, tokens/sec,
                               confidence calibration, and (gold) accuracy per trap_type
    datasets.<name>.examples   per-row raw output, parsed JSON, predicted/true class, correctness, timing
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "mlx_data"
LABELS = ["Authentication failure", "Database connection failure", "Memory exhaustion",
          "Network timeout", "Configuration error"]
INVALID = "INVALID"
REQUIRED_KEYS = ("category", "reason", "confidence")
DEFAULT_DATASETS = ["test", "gold_benchmark"]
META_SIDECARS = {"gold_benchmark": "gold_benchmark_meta.jsonl"}  # line-aligned extra fields


# --------------------------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------------------------
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S | re.I)
_LABEL_LOOKUP = {l.lower(): l for l in LABELS}


def _first_json_object(text: str):
    """Return the first decodable top-level JSON object in text, or None."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text[i:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def parse_output(raw: str) -> dict:
    """strict  = whole output is one JSON object;
    lenient    = a JSON object can be recovered (code fences / surrounding prose stripped);
    schema_ok  = recovered object has category/reason/confidence with confidence in [0, 1]."""
    text = raw.strip()
    strict, parsed = False, None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            strict, parsed = True, obj
    except json.JSONDecodeError:
        pass
    if parsed is None:
        m = _FENCE.match(text)
        parsed = _first_json_object(m.group(1) if m else text)

    category = INVALID
    schema_ok = False
    confidence = None
    if parsed is not None:
        cat = parsed.get("category")
        if isinstance(cat, str):
            category = _LABEL_LOOKUP.get(cat.strip().lower(), INVALID)
        conf = parsed.get("confidence")
        if isinstance(conf, (int, float)) and not isinstance(conf, bool):
            confidence = float(conf)
        schema_ok = (all(k in parsed for k in REQUIRED_KEYS) and isinstance(parsed.get("reason"), str)
                     and confidence is not None and 0.0 <= confidence <= 1.0)
    return {"strict_json": strict, "lenient_json": parsed is not None, "schema_ok": schema_ok,
            "parsed": parsed, "pred": category, "confidence": confidence}


# --------------------------------------------------------------------------------------------
# metrics (no sklearn dependency)
# --------------------------------------------------------------------------------------------
def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    n = len(y_true)
    cols = LABELS + [INVALID]
    cm = {t: {p: 0 for p in cols} for t in LABELS}
    for t, p in zip(y_true, y_pred):
        cm[t][p if p in cols else INVALID] += 1

    per_class = {}
    for c in LABELS:
        tp = cm[c][c]
        fp = sum(cm[t][c] for t in LABELS if t != c)
        fn = sum(cm[c][p] for p in cols if p != c)
        support = tp + fn
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / support if support else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[c] = {"precision": prec, "recall": rec, "f1": f1, "support": support,
                        "tp": tp, "fp": fp, "fn": fn}
    supports = [per_class[c]["support"] for c in LABELS]
    macro_f1 = sum(per_class[c]["f1"] for c in LABELS) / len(LABELS)
    weighted_f1 = (sum(per_class[c]["f1"] * per_class[c]["support"] for c in LABELS) / sum(supports)
                   if sum(supports) else 0.0)
    return {
        "n": n,
        "accuracy": sum(t == p for t, p in zip(y_true, y_pred)) / n if n else 0.0,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": sum(per_class[c]["precision"] for c in LABELS) / len(LABELS),
        "macro_recall": sum(per_class[c]["recall"] for c in LABELS) / len(LABELS),
        "per_class": per_class,
        "confusion_matrix": {"rows_true": LABELS, "cols_pred": cols,
                             "matrix": [[cm[t][p] for p in cols] for t in LABELS]},
        "predicted_distribution": dict(Counter(y_pred)),
    }


def calibration(examples: list[dict], n_bins: int = 5) -> dict:
    """Expected calibration error over rows that produced a numeric confidence in [0, 1]."""
    rows = [e for e in examples if e["confidence"] is not None and 0 <= e["confidence"] <= 1]
    if not rows:
        return {"n_with_confidence": 0}
    bins = defaultdict(list)
    for e in rows:
        bins[min(int(e["confidence"] * n_bins), n_bins - 1)].append(e)
    ece = sum(len(b) / len(rows) * abs(sum(x["correct"] for x in b) / len(b)
                                        - sum(x["confidence"] for x in b) / len(b)) for b in bins.values())
    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    return {
        "n_with_confidence": len(rows),
        "ece": ece,
        "mean_confidence": mean([e["confidence"] for e in rows]),
        "mean_confidence_correct": mean([e["confidence"] for e in rows if e["correct"]]),
        "mean_confidence_incorrect": mean([e["confidence"] for e in rows if not e["correct"]]),
    }


def summarize(examples: list[dict]) -> dict:
    n = len(examples)
    rate = lambda k: sum(e[k] for e in examples) / n if n else 0.0  # noqa: E731
    summary = {
        "n": n,
        "json_validity_strict": rate("strict_json"),
        "json_validity_lenient": rate("lenient_json"),
        "schema_validity": rate("schema_ok"),
        "invalid_category_rate": sum(e["pred"] == INVALID for e in examples) / n if n else 0.0,
        **classification_metrics([e["true"] for e in examples], [e["pred"] for e in examples]),
        "avg_latency_sec": sum(e["latency_sec"] for e in examples) / n if n else 0.0,
        "avg_generation_tps": sum(e["generation_tps"] for e in examples) / n if n else 0.0,
        "avg_prompt_tps": sum(e["prompt_tps"] for e in examples) / n if n else 0.0,
        "avg_generation_tokens": sum(e["generation_tokens"] for e in examples) / n if n else 0.0,
        "hit_max_tokens": sum(e["finish_reason"] == "length" for e in examples),
        "calibration": calibration(examples),
    }
    groups = defaultdict(list)
    for e in examples:
        if "trap_type" in e.get("meta", {}):
            groups[e["meta"]["trap_type"]].append(e["correct"])
    if groups:
        summary["accuracy_by_trap_type"] = {k: {"n": len(v), "accuracy": sum(v) / len(v)}
                                            for k, v in sorted(groups.items())}
    return summary


# --------------------------------------------------------------------------------------------
# generation
# --------------------------------------------------------------------------------------------
def load_rows(name: str, limit: int | None) -> list[dict]:
    rows = [json.loads(l) for l in (DATA / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    side = META_SIDECARS.get(name)
    if side and (DATA / side).exists():
        metas = [json.loads(l) for l in (DATA / side).read_text().splitlines() if l.strip()]
        assert len(metas) == len(rows), f"{side} has {len(metas)} rows, {name} has {len(rows)}"
        for r, m in zip(rows, metas):
            r["_meta"] = m
    return rows[:limit] if limit else rows


def evaluate_dataset(model, tokenizer, name: str, rows: list[dict], sampler, max_tokens: int) -> list[dict]:
    from mlx_lm import stream_generate

    out = []
    for i, row in enumerate(rows):
        msgs = row["messages"]
        assert msgs[-1]["role"] == "assistant", f"{name} row {i + 1}: last turn is not the assistant"
        truth = json.loads(msgs[-1]["content"])["category"]
        prompt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)

        t0 = time.perf_counter()
        text, last = "", None
        for resp in stream_generate(model, tokenizer, prompt, max_tokens=max_tokens, sampler=sampler):
            text += resp.text
            last = resp
        latency = time.perf_counter() - t0

        p = parse_output(text)
        meta = row.get("_meta", {})
        if "category" in meta and meta["category"] != truth:
            raise ValueError(f"{name} row {i + 1}: meta category {meta['category']!r} != target {truth!r}")
        rec = {
            "idx": i + 1,
            "input": msgs[-2]["content"],
            "raw_output": text,
            "parsed": p["parsed"],
            "strict_json": p["strict_json"],
            "lenient_json": p["lenient_json"],
            "schema_ok": p["schema_ok"],
            "pred": p["pred"],
            "true": truth,
            "correct": p["pred"] == truth,
            "confidence": p["confidence"],
            "latency_sec": latency,
            "prompt_tokens": last.prompt_tokens if last else 0,
            "generation_tokens": last.generation_tokens if last else 0,
            "prompt_tps": last.prompt_tps if last else 0.0,
            "generation_tps": last.generation_tps if last else 0.0,
            "finish_reason": last.finish_reason if last else None,
            "meta": {k: v for k, v in meta.items() if k not in ("line", "category")},
        }
        out.append(rec)
        mark = "✓" if rec["correct"] else "✗"
        print(f"  [{name} {i + 1:>3}/{len(rows)}] {mark} pred={rec['pred']:<28} true={truth:<28} "
              f"{rec['generation_tokens']:>3} tok {rec['generation_tps']:5.1f} tok/s"
              + ("" if rec["strict_json"] else "  (non-strict JSON)"), flush=True)
    return out


# --------------------------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------------------------
def print_report(results: dict) -> None:
    ds = results["datasets"]
    label = results["meta"]["label"]
    print(f"\n=== {label} ===")
    hdr = (f"{'dataset':<16}{'n':>4}{'strict':>8}{'lenient':>9}{'schema':>8}{'acc':>7}{'macroF1':>9}"
           f"{'wF1':>7}{'ECE':>7}{'tok/s':>7}{'lat s':>7}")
    print(hdr + "\n" + "-" * len(hdr))
    for name, d in ds.items():
        s = d["summary"]
        ece = s["calibration"].get("ece")
        print(f"{name:<16}{s['n']:>4}{s['json_validity_strict']:>8.1%}{s['json_validity_lenient']:>9.1%}"
              f"{s['schema_validity']:>8.1%}{s['accuracy']:>7.1%}{s['macro_f1']:>9.3f}{s['weighted_f1']:>7.3f}"
              f"{(f'{ece:.3f}' if ece is not None else '-'):>7}{s['avg_generation_tps']:>7.1f}{s['avg_latency_sec']:>7.2f}")

    for name, d in ds.items():
        s = d["summary"]
        print(f"\n{name}: per-class (P / R / F1, support)")
        for c in LABELS:
            pc = s["per_class"][c]
            print(f"  {c:<30}{pc['precision']:>6.2f}{pc['recall']:>6.2f}{pc['f1']:>6.2f}{pc['support']:>5}")
        cm = s["confusion_matrix"]
        short = ["Auth", "DB", "Mem", "Net", "Conf", "INV"]
        print(f"  confusion (rows=true, cols=pred): {'':<6}" + "".join(f"{h:>6}" for h in short))
        for lab, row in zip(short, cm["matrix"]):
            print(f"  {'':<34}{lab:<6}" + "".join(f"{v:>6}" for v in row))
        if "accuracy_by_trap_type" in s:
            print("  accuracy by trap type: " + ", ".join(
                f"{k} {v['accuracy']:.0%} (n={v['n']})" for k, v in s["accuracy_by_trap_type"].items()))
        if s["hit_max_tokens"]:
            print(f"  note: {s['hit_max_tokens']} generations hit --max-tokens")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    ap.add_argument("--adapter-path", default=None, help="LoRA adapter dir (default: none = base model)")
    ap.add_argument("--output", default="eval/base_results.json", type=Path)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS,
                    help="mlx_data/<name>.jsonl files to evaluate (default: test gold_benchmark)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows per dataset (smoke test)")
    ap.add_argument("--label", default=None, help="display name in reports (default: derived)")
    cmp = ap.add_argument_group("compare mode (Step 3.2)")
    cmp.add_argument("--compare", action="store_true",
                     help="compare --base against --candidates result files instead of generating")
    cmp.add_argument("--base", type=Path, default=Path("eval/base_results.json"))
    cmp.add_argument("--candidates", nargs="+", type=Path, default=[
        Path("eval/run1_r16_lr1e4_results.json"), Path("eval/run2_r8_lr2e4_results.json"),
        Path("eval/run3_r32_lr5e5_results.json")])
    cmp.add_argument("--tie-margin", type=float, default=0.005,
                     help="macro-F1 margin within which a smaller-rank adapter is preferred (default 0.005)")
    cmp.add_argument("--no-promote", action="store_true", help="report only; never touch ./adapters/")
    cmp.add_argument("--no-wandb", action="store_true", help="skip logging the comparison to W&B")
    cmp.add_argument("--out-dir", type=Path, default=Path("eval"),
                     help="where comparison.json / comparison_report.md are written (default: eval)")
    args = ap.parse_args()
    if args.compare:
        from compare_results import run_compare
        return run_compare(args)

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.sample_utils import make_sampler

    adapter = args.adapter_path
    if adapter and not (ROOT / adapter / "adapters.safetensors").exists() and not Path(adapter, "adapters.safetensors").exists():
        print(f"adapter not found: {adapter}/adapters.safetensors")
        return 2
    label = args.label or (f"{args.model} + {adapter}" if adapter else f"{args.model} (base, no adapter)")
    print(f"loading {label}")
    model, tokenizer = load(args.model, adapter_path=adapter)
    sampler = make_sampler(temp=0.0)

    results = {"meta": {
        "label": label, "model": args.model, "adapter_path": adapter, "max_tokens": args.max_tokens,
        "decoding": "greedy (make_sampler(temp=0.0))", "limit": args.limit,
        "prompt": "apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)",
        "labels": LABELS, "started_at": datetime.now(timezone.utc).isoformat(),
    }, "datasets": {}}
    if adapter:
        wm = Path(adapter) / "winner_metadata.json"
        wm = wm if wm.is_absolute() else ROOT / wm
        if wm.exists():
            results["meta"]["adapter_metadata"] = json.loads(wm.read_text())

    t_all = time.perf_counter()
    for name in args.datasets:
        rows = load_rows(name, args.limit)
        print(f"\n{name}: {len(rows)} rows")
        examples = evaluate_dataset(model, tokenizer, name, rows, sampler, args.max_tokens)
        results["datasets"][name] = {"summary": summarize(examples), "examples": examples}
    results["meta"].update(finished_at=datetime.now(timezone.utc).isoformat(),
                           wall_clock_sec=round(time.perf_counter() - t_all, 1),
                           peak_memory_gb=round(mx.get_peak_memory() / 1e9, 3))

    out = args.output if args.output.is_absolute() else ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str))
    print_report(results)
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"\nsaved {shown}  (wall clock {results['meta']['wall_clock_sec']:.0f}s, "
          f"peak memory {results['meta']['peak_memory_gb']} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
