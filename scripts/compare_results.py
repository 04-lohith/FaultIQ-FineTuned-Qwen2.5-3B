"""Step 3.2 comparison logic, invoked via `scripts/eval_benchmark.py --compare`.

    .venv/bin/python scripts/eval_benchmark.py --compare
    .venv/bin/python scripts/eval_benchmark.py --compare --no-promote --no-wandb

Reads the base result file and the fine-tuned result files written by eval_benchmark.py (same
prompts, greedy decoding, scoring), then writes eval/comparison.json and eval/comparison_report.md,
logs a summary table to W&B (job_type="eval") and, if the benchmark picks a different adapter than
the val-loss winner, promotes it into ./adapters/.

Selection rule (held-out = test + gold_benchmark pooled, 124 rows):
  1. highest pooled macro F1, ties broken by pooled accuracy;
  2. if a smaller-LoRA-rank adapter is within --tie-margin (0.5 pp) macro F1 of the leader,
     prefer the smallest such adapter (fewer params, same quality).
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from eval_benchmark import INVALID, LABELS, ROOT, classification_metrics

SHORT = {"Authentication failure": "Auth", "Database connection failure": "DB",
         "Memory exhaustion": "Mem", "Network timeout": "Net", "Configuration error": "Conf", INVALID: "INV"}
HEADLINE = [("accuracy", "Accuracy"), ("macro_f1", "Macro F1"), ("weighted_f1", "Weighted F1"),
            ("schema_validity", "Schema valid"), ("avg_generation_tps", "Tokens/s")]


def _abs(p: Path) -> Path:
    return p if p.is_absolute() else ROOT / p


def _load(path: Path) -> dict:
    r = json.loads(_abs(path).read_text())
    r["_path"] = str(path)
    return r


def _model_info(r: dict, fallback: str) -> dict:
    adapter = r["meta"].get("adapter_path")
    info = {"name": fallback, "adapter_path": adapter, "rank": None, "run_name": None}
    if adapter:
        ap = _abs(Path(adapter))
        run = ap.parent.name if ap.name == "best_adapter" else None
        info["run_name"] = run
        info["name"] = run or fallback
        cfg = ap / "adapter_config.json"
        if cfg.exists():
            info["rank"] = json.loads(cfg.read_text()).get("lora_parameters", {}).get("rank")
        if run and (ROOT / "experiments" / run / "metrics.json").exists():
            m = json.loads((ROOT / "experiments" / run / "metrics.json").read_text())
            info.update(best_val_loss=m.get("best_val_loss"), best_step=m.get("best_iter"),
                        config_path=m.get("config_path"))
    return info


def _pooled(r: dict) -> dict:
    ex = [e for d in r["datasets"].values() for e in d["examples"]]
    m = classification_metrics([e["true"] for e in ex], [e["pred"] for e in ex])
    return {"n": len(ex), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
            "schema_validity": sum(e["schema_ok"] for e in ex) / len(ex)}


def _check_aligned(base: dict, cand: dict) -> None:
    for ds, d in base["datasets"].items():
        if ds not in cand["datasets"]:
            raise SystemExit(f"{cand['_path']} is missing dataset {ds}")
        a, b = d["examples"], cand["datasets"][ds]["examples"]
        if len(a) != len(b) or any(x["input"] != y["input"] for x, y in zip(a, b)):
            raise SystemExit(f"{cand['_path']}: {ds} examples are not aligned with {base['_path']}")
    if base["meta"].get("limit") or cand["meta"].get("limit"):
        raise SystemExit("refusing to compare --limit (smoke-test) result files")


def select_winner(cands: list[dict], margin: float) -> tuple[dict, str]:
    ranked = sorted(cands, key=lambda c: (-c["pooled"]["macro_f1"], -c["pooled"]["accuracy"]))
    leader = ranked[0]
    close = [c for c in ranked if leader["pooled"]["macro_f1"] - c["pooled"]["macro_f1"] <= margin
             and c["info"]["rank"] is not None]
    pick = min(close, key=lambda c: (c["info"]["rank"], -c["pooled"]["macro_f1"])) if close else leader
    if pick is leader:
        why = (f"{leader['info']['name']} has the highest pooled held-out macro F1 "
               f"({leader['pooled']['macro_f1']:.4f}, accuracy {leader['pooled']['accuracy']:.1%}).")
    else:
        why = (f"{pick['info']['name']} (rank {pick['info']['rank']}) is within {margin * 100:.1f} pp macro F1 of "
               f"the leader {leader['info']['name']} (rank {leader['info']['rank']}; "
               f"{pick['pooled']['macro_f1']:.4f} vs {leader['pooled']['macro_f1']:.4f}), so the smaller adapter wins the tie.")
    return pick, why


def wins_and_regressions(base: dict, top: dict) -> dict:
    out = {}
    for ds, d in base["datasets"].items():
        wins, regs = [], []
        for b, t in zip(d["examples"], top["datasets"][ds]["examples"]):
            row = {"idx": b["idx"], "input": b["input"], "true": b["true"], "base_pred": b["pred"],
                   "ft_pred": t["pred"], "ft_reason": (t.get("parsed") or {}).get("reason"),
                   "ft_confidence": t.get("confidence"), "base_raw": b["raw_output"],
                   **({"trap_type": b["meta"]["trap_type"]} if b.get("meta", {}).get("trap_type") else {})}
            if not b["correct"] and t["correct"]:
                wins.append(row)
            elif b["correct"] and not t["correct"]:
                regs.append(row)
        out[ds] = {"wins": wins, "regressions": regs}
    return out


# --------------------------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------------------------
def _fmt(key: str, v: float) -> str:
    return f"{v:.1f}" if key == "avg_generation_tps" else (f"{v:.3f}" if "f1" in key else f"{v:.1%}")


def _lift(key: str, v: float, b: float) -> str:
    if key == "avg_generation_tps":
        return f"{v - b:+.1f}"
    return f"{(v - b) * 100:+.1f}pp"


def render_markdown(models: list[dict], cmp: dict) -> str:
    base = models[0]
    L = [f"# FaultIQ: base vs fine-tuned comparison", "",
         f"_Generated {cmp['generated_at']}. Same prompts (chat template, system + user), greedy decoding "
         f"(temp 0), identical scoring for every model._", "",
         "## Selection", "", f"**Benchmark winner: `{cmp['selection']['winner']}`.** {cmp['selection']['reason']}", ""]
    if cmp["selection"].get("overturns_val_loss"):
        L += [f"> This overturns the validation-loss winner `{cmp['selection']['val_loss_winner']}`. "
              f"{cmp['selection']['overturn_note']}", ""]
    L += ["### Pooled held-out (test + gold, 124 rows)", "",
          "| model | rank | best val loss | accuracy | macro F1 | weighted F1 | schema valid |",
          "|---|---|---|---|---|---|---|"]
    for m in models:
        p, i = m["pooled"], m["info"]
        bvl = f"{i['best_val_loss']:.4f}" if i.get("best_val_loss") is not None else "–"
        L.append(f"| {i['name']} | {i['rank'] or '–'} | {bvl} | {p['accuracy']:.1%} | {p['macro_f1']:.3f} | "
                 f"{p['weighted_f1']:.3f} | {p['schema_validity']:.1%} |")
    for ds in cmp["datasets"]:
        L += ["", f"## {ds}", "", "| model | " + " | ".join(h for _, h in HEADLINE) + " |",
              "|---|" + "---|" * len(HEADLINE)]
        for m in models:
            s = m["result"]["datasets"][ds]["summary"]
            bs = base["result"]["datasets"][ds]["summary"]
            cells = []
            for k, _ in HEADLINE:
                cell = _fmt(k, s[k])
                if m is not base:
                    cell += f" ({_lift(k, s[k], bs[k])})"
                cells.append(cell)
            L.append(f"| {m['info']['name']} | " + " | ".join(cells) + " |")
        L += ["", "**Per-class F1** (P / R in parentheses)", "",
              "| class | " + " | ".join(m["info"]["name"] for m in models) + " |",
              "|---|" + "---|" * len(models)]
        for c in LABELS:
            row = []
            for m in models:
                pc = m["result"]["datasets"][ds]["summary"]["per_class"][c]
                row.append(f"{pc['f1']:.2f} ({pc['precision']:.2f}/{pc['recall']:.2f})")
            L.append(f"| {c} | " + " | ".join(row) + " |")
        if "accuracy_by_trap_type" in base["result"]["datasets"][ds]["summary"]:
            traps = list(base["result"]["datasets"][ds]["summary"]["accuracy_by_trap_type"])
            L += ["", "**Accuracy by trap type**", "", "| trap type | " + " | ".join(m["info"]["name"] for m in models) + " |",
                  "|---|" + "---|" * len(models)]
            for t in traps:
                L.append(f"| {t} | " + " | ".join(
                    f"{m['result']['datasets'][ds]['summary']['accuracy_by_trap_type'][t]['accuracy']:.0%}" for m in models) + " |")
        L += ["", "**Confusion matrices** (rows = true, cols = predicted)", ""]
        for m in models:
            cm = m["result"]["datasets"][ds]["summary"]["confusion_matrix"]
            L += [f"_{m['info']['name']}_", "", "| true \\ pred | " + " | ".join(SHORT[c] for c in cm["cols_pred"]) + " |",
                  "|---|" + "---|" * len(cm["cols_pred"])]
            for lab, row in zip(cm["rows_true"], cm["matrix"]):
                L.append(f"| **{SHORT[lab]}** | " + " | ".join(str(v) if v else "·" for v in row) + " |")
            L.append("")
        wr = cmp["wins_regressions"][ds]
        L += [f"**Wins / regressions: `{cmp['selection']['winner']}` vs base**: "
              f"{len(wr['wins'])} wins, {len(wr['regressions'])} regressions", ""]
        for title, items in (("Wins (base wrong → fine-tuned right)", wr["wins"]),
                             ("Regressions (base right → fine-tuned wrong)", wr["regressions"])):
            if not items:
                continue
            L += [f"<details><summary>{title}: {len(items)}</summary>", ""]
            for it in items:
                trap = f" · {it['trap_type']}" if it.get("trap_type") else ""
                log = it["input"].replace("|", "\\|")
                L += [f"- **#{it['idx']}**{trap}: true **{it['true']}**, base → {it['base_pred']}, "
                      f"fine-tuned → {it['ft_pred']}", f"  - log: `{log[:220]}{'…' if len(log) > 220 else ''}`"]
                if it.get("ft_reason"):
                    L.append(f"  - fine-tuned reason: {it['ft_reason']}")
            L += ["", "</details>", ""]
    return "\n".join(L) + "\n"


def print_console(models: list[dict], cmp: dict) -> None:
    base = models[0]
    for ds in cmp["datasets"]:
        print(f"\n=== {ds}: base vs fine-tuned (lift vs base) ===")
        hdr = f"{'model':<18}{'rank':>5}" + "".join(f"{h:>18}" for _, h in HEADLINE)
        print(hdr + "\n" + "-" * len(hdr))
        bs = base["result"]["datasets"][ds]["summary"]
        for m in models:
            s = m["result"]["datasets"][ds]["summary"]
            cells = "".join(f"{(_fmt(k, s[k]) + ('' if m is base else ' ' + _lift(k, s[k], bs[k]))):>18}" for k, _ in HEADLINE)
            print(f"{m['info']['name']:<18}{str(m['info']['rank'] or '-'):>5}{cells}")
        print(f"\n  per-class F1     " + "".join(f"{m['info']['name'][:12]:>13}" for m in models))
        for c in LABELS:
            print(f"  {c:<28}" + "".join(f"{m['result']['datasets'][ds]['summary']['per_class'][c]['f1']:>13.2f}" for m in models))
        if "accuracy_by_trap_type" in bs:
            for t in bs["accuracy_by_trap_type"]:
                print(f"  {'trap: ' + t:<28}" + "".join(
                    f"{m['result']['datasets'][ds]['summary']['accuracy_by_trap_type'][t]['accuracy']:>13.0%}" for m in models))
        wr = cmp["wins_regressions"][ds]
        print(f"\n  {cmp['selection']['winner']} vs base: {len(wr['wins'])} wins, {len(wr['regressions'])} regressions")
        for it in wr["wins"]:
            print(f"    WIN  #{it['idx']:<3} true={SHORT[it['true']]:<5} base={SHORT.get(it['base_pred'], it['base_pred']):<5} ft={SHORT[it['ft_pred']]:<5} {it['input'][:70]}")
        for it in wr["regressions"]:
            print(f"    REG  #{it['idx']:<3} true={SHORT[it['true']]:<5} base={SHORT[it['base_pred']]:<5} ft={SHORT.get(it['ft_pred'], it['ft_pred']):<5} {it['input'][:70]}")
    print("\n=== pooled held-out (test + gold, 124 rows) ===")
    for m in models:
        p = m["pooled"]
        print(f"  {m['info']['name']:<18} acc {p['accuracy']:.1%}  macroF1 {p['macro_f1']:.4f}  "
              f"wF1 {p['weighted_f1']:.4f}  schema {p['schema_validity']:.1%}")


# --------------------------------------------------------------------------------------------
# side effects: W&B + promotion
# --------------------------------------------------------------------------------------------
def log_wandb(models: list[dict], cmp: dict, project: str = "faultiq") -> str | None:
    from train_lora import load_dotenv, wandb_preflight
    import wandb

    load_dotenv()
    mode, _ = wandb_preflight()
    cols = ["model", "rank", "dataset", "accuracy", "macro_f1", "weighted_f1", "schema_validity",
            "tokens_per_sec", "acc_lift_pp", "macro_f1_lift_pp"]
    rows = []
    for ds in cmp["datasets"]:
        bs = models[0]["result"]["datasets"][ds]["summary"]
        for m in models:
            s = m["result"]["datasets"][ds]["summary"]
            rows.append([m["info"]["name"], m["info"]["rank"], ds, s["accuracy"], s["macro_f1"], s["weighted_f1"],
                         s["schema_validity"], s["avg_generation_tps"], (s["accuracy"] - bs["accuracy"]) * 100,
                         (s["macro_f1"] - bs["macro_f1"]) * 100])
    run = wandb.init(project=project, name="eval_comparison", job_type="eval", mode=mode,
                     dir=str(ROOT / "eval"), tags=["M4-16GB", "Qwen2.5-3B-4bit", "QLoRA", "eval"],
                     config={"selection_rule": "pooled macro F1, smaller rank within tie margin",
                             "models": [m["info"]["name"] for m in models]}, reinit="finish_previous")
    run.log({"comparison": wandb.Table(columns=cols, data=rows)})
    run.summary.update({"benchmark_winner": cmp["selection"]["winner"],
                        **{f"pooled_macro_f1/{m['info']['name']}": m["pooled"]["macro_f1"] for m in models}})
    url = getattr(run, "url", None)
    run.finish()
    return url


def promote_if_needed(pick: dict, cmp: dict) -> str:
    adapters = ROOT / "adapters"
    meta_path = adapters / "winner_metadata.json"
    current = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    sel = cmp["selection"]
    benchmark_block = {
        "selected_by": "held-out benchmark (eval_benchmark.py --compare)",
        "rule": sel["rule"], "reason": sel["reason"], "pooled_heldout": pick["pooled"],
        "per_dataset": {ds: {k: pick["result"]["datasets"][ds]["summary"][k]
                             for k in ("accuracy", "macro_f1", "weighted_f1", "schema_validity")}
                        for ds in cmp["datasets"]},
        "comparison_report": "eval/comparison_report.md", "decided_at": cmp["generated_at"],
    }
    if current.get("winning_run") == pick["info"]["run_name"]:
        current["benchmark_selection"] = benchmark_block
        meta_path.write_text(json.dumps(current, indent=2))
        return f"kept {pick['info']['run_name']} in adapters/ (benchmark agrees with val loss); metadata updated"

    src = ROOT / "experiments" / pick["info"]["run_name"] / "best_adapter"
    for f in ("adapters.safetensors", "adapter_config.json"):
        if not (src / f).is_file():
            return f"NOT promoted: {src / f} missing"
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_sweep import promote

    promote({"run_name": pick["info"]["run_name"], "_config_path": pick["info"].get("config_path"),
             "best_step": pick["info"].get("best_step"), "best_val_loss": pick["info"].get("best_val_loss"),
             "learning_rate": None, "status": "benchmark_selected", "_wandb_url": None})
    meta = json.loads(meta_path.read_text())
    meta["benchmark_selection"] = benchmark_block
    meta["previous_winner"] = {k: current.get(k) for k in ("winning_run", "best_val_loss", "best_step")}
    meta["note"] = sel["overturn_note"]
    meta_path.write_text(json.dumps(meta, indent=2))
    return f"promoted {pick['info']['run_name']} into adapters/ (replacing {current.get('winning_run')})"


# --------------------------------------------------------------------------------------------
def run_compare(args) -> int:
    base_r = _load(args.base)
    models = [{"result": base_r, "info": _model_info(base_r, "base"), "pooled": _pooled(base_r)}]
    for c in args.candidates:
        if not _abs(c).exists():
            print(f"missing candidate result file: {c}")
            return 2
        r = _load(c)
        _check_aligned(base_r, r)
        models.append({"result": r, "info": _model_info(r, Path(c).stem.replace("_results", "")), "pooled": _pooled(r)})
    cands = models[1:]

    pick, reason = select_winner(cands, args.tie_margin)
    val_winner = min((c for c in cands if c["info"].get("best_val_loss") is not None),
                     key=lambda c: c["info"]["best_val_loss"], default=None)
    promoted_meta = ROOT / "adapters" / "winner_metadata.json"
    current_name = json.loads(promoted_meta.read_text()).get("winning_run") if promoted_meta.exists() else None
    val_name = val_winner["info"]["name"] if val_winner else current_name
    vw = next((c for c in cands if c["info"]["name"] == val_name), None)
    # Only claim an overturn when the val-loss winner was actually benchmarked here.
    overturns = vw is not None and pick is not vw
    note = None
    if overturns:
        note = (f"Validation loss ranked {val_name} first ({vw['info']['best_val_loss']:.4f} vs "
                f"{pick['info']['best_val_loss']:.4f}), but the gap is within noise on 48 validation rows and val loss "
                f"measures token-level likelihood of the whole JSON (category + free-text reason + confidence), "
                f"not whether the category is right. On the 124 held-out rows the benchmark task metric is "
                f"pooled macro F1 {pick['pooled']['macro_f1']:.4f} for {pick['info']['name']} vs "
                f"{vw['pooled']['macro_f1']:.4f} for {val_name}. {reason}")

    cmp = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "datasets": list(base_r["datasets"]),
        "models": [{"name": m["info"]["name"], "rank": m["info"]["rank"], "result_file": m["result"]["_path"],
                    "adapter_path": m["info"]["adapter_path"], "best_val_loss": m["info"].get("best_val_loss"),
                    "pooled_heldout": m["pooled"],
                    "datasets": {ds: {k: v for k, v in m["result"]["datasets"][ds]["summary"].items()}
                                 for ds in base_r["datasets"]}} for m in models],
        "selection": {"rule": f"max pooled (test+gold) macro F1, tiebreak accuracy; prefer smaller rank within "
                              f"{args.tie_margin * 100:.1f} pp", "winner": pick["info"]["name"], "reason": reason,
                      "val_loss_winner": val_name, "overturns_val_loss": overturns, "overturn_note": note},
        "wins_regressions": wins_and_regressions(base_r, pick["result"]),
    }

    out_dir = _abs(getattr(args, "out_dir", None) or Path("eval"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_promote:
        cmp["promotion"] = promote_if_needed(pick, cmp)
    if not args.no_wandb:
        try:
            cmp["wandb_url"] = log_wandb(models, cmp)
        except Exception as e:  # noqa: BLE001 - files are the source of truth
            cmp["wandb_error"] = str(e)
    (out_dir / "comparison.json").write_text(json.dumps(cmp, indent=2, default=str))
    (out_dir / "comparison_report.md").write_text(render_markdown(models, cmp))

    print_console(models, cmp)
    print(f"\nbenchmark winner: {pick['info']['name']}: {reason}")
    if overturns:
        print(f"overturns val-loss winner {val_name}")
    if "promotion" in cmp:
        print(f"adapters/: {cmp['promotion']}")
    if cmp.get("wandb_url"):
        print(f"W&B: {cmp['wandb_url']}")
    elif cmp.get("wandb_error"):
        print(f"W&B logging failed: {cmp['wandb_error']}")
    shown = out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir
    print(f"wrote {shown}/comparison.json, {shown}/comparison_report.md")
    return 0
