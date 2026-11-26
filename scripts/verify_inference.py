"""Step 4.1 verification for src/inference.py (one model load, LoRA hot-swap, guardrails).

    .venv/bin/python scripts/verify_inference.py            # full (~10 min, 124 rows x 3 passes)
    .venv/bin/python scripts/verify_inference.py --quick    # parity on the first 10 rows per dataset

Checks
  0. SYSTEM_PROMPT in src/inference.py matches the training data byte-for-byte.
  a. mode="base" (LoRA scale 0.0) with eval decoding reproduces eval/base_results.json raw outputs
     exactly. The base weights are loaded once (load count and model identity are asserted).
  a2. mode="finetuned" with eval decoding reproduces eval/run2_r8_lr2e4_results.json exactly,
     proving the adapter in ./adapters is the evaluated run2 adapter. Switching back to base reproduces
     base outputs again.
  b. mode="finetuned" with guardrails fixes gold #7 (the run2 repetition loop): valid schema,
     correct class, ends on its own well under max_tokens=96.
  c. Guardrails on the full benchmark: accuracy / validity vs unguarded (does repetition_penalty
     1.1 cost anything?).
Writes eval/inference_verification.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx_lm  # noqa: E402

LOADS = {"n": 0}
_real_load = mlx_lm.load


def _counting_load(*a, **k):
    LOADS["n"] += 1
    return _real_load(*a, **k)


mlx_lm.load = _counting_load  # FaultIQEngine imports `load` from mlx_lm at construction time

from src.inference import SYSTEM_PROMPT, FaultIQEngine, GenerationConfig  # noqa: E402


def rows(name):
    return [json.loads(l) for l in (ROOT / "mlx_data" / f"{name}.jsonl").read_text().splitlines() if l.strip()]


def results(path):
    return json.loads((ROOT / path).read_text())["datasets"]


def parity(engine, mode, ref, datasets, limit, label):
    cfg = GenerationConfig.raw(max_tokens=256)
    mism, n = [], 0
    for ds in datasets:
        data = rows(ds)[:limit] if limit else rows(ds)
        for i, r in enumerate(data):
            out = engine.classify(r["messages"][1]["content"], mode=mode, config=cfg)
            n += 1
            if out.raw_output != ref[ds]["examples"][i]["raw_output"]:
                mism.append({"dataset": ds, "idx": i + 1, "got": out.raw_output[:200],
                             "expected": ref[ds]["examples"][i]["raw_output"][:200]})
    print(f"  [{'ok' if not mism else 'FAIL'}] {label}: {n - len(mism)}/{n} raw outputs identical", flush=True)
    return {"checked": n, "identical": n - len(mism), "mismatches": mism[:10]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--output", type=Path, default=None,
                    help="report path (default: eval/inference_verification[_quick].json)")
    args = ap.parse_args()
    limit = 10 if args.quick else None
    datasets = ["test", "gold_benchmark"]
    report, ok = {}, True

    # 0. system prompt
    prompts = {r["messages"][0]["content"] for ds in datasets + ["train"] for r in rows(ds)}
    good = prompts == {SYSTEM_PROMPT}
    ok &= good
    print(f"[{'ok' if good else 'FAIL'}] 0. SYSTEM_PROMPT matches training data ({len(prompts)} distinct in data)")

    engine = FaultIQEngine()
    model_id = id(engine.model)
    print(f"engine: loaded once in {engine.load_seconds:.1f}s, {engine.num_lora_layers} LoRA layers, "
          f"trained scale {engine._trained_scale[0]}")

    # a / a2. parity
    print("a. base-mode parity vs eval/base_results.json (LoRA scale 0.0, eval decoding)")
    report["a_base_parity"] = parity(engine, "base", results("eval/base_results.json"), datasets, limit, "base")
    print("a2. finetuned-mode parity vs eval/run2_r8_lr2e4_results.json")
    report["a2_finetuned_parity"] = parity(engine, "finetuned", results("eval/run2_r8_lr2e4_results.json"),
                                           datasets, limit, "finetuned")
    print("a3. switch back to base: reproduce base outputs again")
    report["a3_base_after_switch"] = parity(engine, "base", results("eval/base_results.json"),
                                            ["gold_benchmark"], 5, "base again")
    same_model = id(engine.model) == model_id and LOADS["n"] == 1
    print(f"  [{'ok' if same_model else 'FAIL'}] mlx_lm.load called {LOADS['n']}x; same model object throughout")
    for k in ("a_base_parity", "a2_finetuned_parity", "a3_base_after_switch"):
        ok &= report[k]["identical"] == report[k]["checked"]
    ok &= same_model
    report["load_count"] = LOADS["n"]

    # b. gold #7
    g7 = rows("gold_benchmark")[6]
    truth = json.loads(g7["messages"][2]["content"])["category"]
    raw = engine.classify(g7["messages"][1]["content"], mode="finetuned", config=GenerationConfig.raw(256))
    guarded = engine.classify(g7["messages"][1]["content"], mode="finetuned")
    q = guarded.quality
    good = (guarded.category == truth and not guarded.needs_review and q.schema_valid
            and not q.truncated and q.generation_tokens < 96)
    ok &= good
    print(f"b. gold #7 (true: {truth})")
    print(f"   unguarded: {raw.quality.generation_tokens} tokens, truncated={raw.quality.truncated}, "
          f"category={raw.category}, salvaged={raw.quality.salvaged}")
    print(f"   guarded  : {q.generation_tokens} tokens, truncated={q.truncated}, category={guarded.category}, "
          f"schema={q.schema_valid}, needs_review={guarded.needs_review}")
    print(f"   output   : {guarded.raw_output}")
    print(f"  [{'ok' if good else 'FAIL'}] guardrails fix gold #7")
    report["b_gold7"] = {"truth": truth, "unguarded": raw.to_dict(), "guarded": guarded.to_dict(), "pass": good}

    # c. guardrails on the whole benchmark
    print("c. guarded finetuned on the full benchmark")
    ref = results("eval/run2_r8_lr2e4_results.json")
    summary = {}
    for ds in datasets:
        data = rows(ds)[:limit] if limit else rows(ds)
        res = [engine.classify(r["messages"][1]["content"], mode="finetuned") for r in data]
        truths = [json.loads(r["messages"][2]["content"])["category"] for r in data]
        n = len(res)
        changed = [i + 1 for i, r in enumerate(res) if r.raw_output != ref[ds]["examples"][i]["raw_output"]]
        s = {
            "n": n,
            "accuracy": sum(r.category == t for r, t in zip(res, truths)) / n,
            "accuracy_unguarded_eval": sum(e["correct"] for e in ref[ds]["examples"][:n]) / n,
            "schema_valid": sum(r.quality.schema_valid for r in res) / n,
            "needs_review": sum(r.needs_review for r in res),
            "truncated": sum(r.quality.truncated for r in res),
            "max_generation_tokens": max(r.quality.generation_tokens for r in res),
            "avg_latency_ms": sum(r.quality.latency_ms for r in res) / n,
            "avg_tokens_per_sec": sum(r.quality.tokens_per_sec for r in res) / n,
            "outputs_changed_vs_unguarded": changed,
            "wrong": [{"idx": i + 1, "true": t, "pred": r.category, "needs_review": r.needs_review}
                      for i, (r, t) in enumerate(zip(res, truths)) if r.category != t],
        }
        summary[ds] = s
        print(f"   {ds:<15} acc {s['accuracy']:.1%} (unguarded {s['accuracy_unguarded_eval']:.1%})  "
              f"schema {s['schema_valid']:.1%}  needs_review {s['needs_review']}  truncated {s['truncated']}  "
              f"max tokens {s['max_generation_tokens']}  {s['avg_latency_ms']:.0f} ms  {s['avg_tokens_per_sec']:.1f} tok/s  "
              f"changed outputs {len(changed)}")
    report["c_guarded_benchmark"] = summary

    report["pass"] = ok
    out = args.output or Path("eval") / ("inference_verification_quick.json" if args.quick else "inference_verification.json")
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nVERIFICATION {'PASSED' if ok else 'FAILED'} -> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
