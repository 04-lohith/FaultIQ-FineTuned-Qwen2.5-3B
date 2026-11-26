"""Step 2.4: run the LoRA sweep sequentially, summarise it, and promote the winning adapter.

    .venv/bin/python scripts/run_sweep.py --dry-run          # plan + checks, no training
    .venv/bin/python scripts/run_sweep.py                    # full sweep (~3.5 h on a 16 GB M4)
    .venv/bin/python scripts/run_sweep.py --skip-completed   # resume: reuse finished runs

* Runs execute one at a time through scripts/train_lora.py, each in its own process, so the
  peak unified memory is that of a single run (~10.7 GB worst batch on a 16 GB M4). Each run
  frees its memory when its process exits.
* A failed run is recorded and the sweep continues with the remaining configs.
* Results come from experiments/<run_name>/metrics.json (written by train_lora.py) and go to
  experiments/sweep_summary.csv (+ sweep_summary.json with errors and the winner), plus a
  wandb.Table in a "sweep_summary" run.
* The winner is the lowest best_val_loss among runs that finished (completed / early_stopped)
  and have a valid best_adapter/. Its adapter is copied into ./adapters/ so it loads with
  `--adapter-path adapters`. Only top-level files in ./adapters/ are replaced; the per-run
  checkpoint directories adapters/<run_name>/ are left untouched.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TRAIN = SCRIPTS / "train_lora.py"
EXP = ROOT / "experiments"
ADAPTERS = ROOT / "adapters"
DEFAULT_CONFIGS = ["configs/run1_r16_lr1e4.yaml", "configs/run2_r8_lr2e4.yaml", "configs/run3_r32_lr5e5.yaml"]
FINISHED = {"completed", "early_stopped"}
ADAPTER_FILES = ("adapters.safetensors", "adapter_config.json")
CSV_COLUMNS = ["rank_order", "run_name", "lora_rank", "lora_scale", "learning_rate", "max_seq_length",
               "best_step", "best_val_loss", "final_train_loss", "peak_memory_gb", "wall_clock_min", "status"]
# Measured in Step 2.2's smoke run (rank 16, M4 16 GB): ~0.22 it/s and ~30 s per full validation.
EST_IT_PER_SEC, EST_VAL_SEC = 0.22, 30.0

sys.path.insert(0, str(SCRIPTS))
from train_lora import load_dotenv, load_yaml, wandb_preflight  # noqa: E402
from validate_configs import Report, check_schema  # noqa: E402


def say(msg: str = "") -> None:
    print(f"[run_sweep] {msg}" if msg else "", flush=True)


def rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def read_metrics(run_name: str) -> dict | None:
    p = EXP / run_name / "metrics.json"
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def valid_best_adapter(run_name: str) -> bool:
    d = EXP / run_name / "best_adapter"
    return all((d / f).is_file() and (d / f).stat().st_size > 0 for f in ADAPTER_FILES)


def is_reusable(run_name: str) -> bool:
    m = read_metrics(run_name)
    return bool(m and m.get("status") in FINISHED and valid_best_adapter(run_name))


def estimate_minutes(cfg: dict) -> float:
    iters, every = int(cfg["iters"]), int(cfg["steps_per_eval"])
    n_evals = len({1, iters, *range(every, iters + 1, every)})
    return (iters / EST_IT_PER_SEC + n_evals * EST_VAL_SEC) / 60


def train_cmd(cfg_path: Path, args) -> list[str]:
    return [sys.executable, str(TRAIN), "--config", rel(cfg_path), "--project", args.project,
            "--patience", str(args.patience), "--min-delta", str(args.min_delta)]


def fmt_cmd(cmd: list[str]) -> str:
    return " ".join(f'"{c}"' if " " in c else c for c in cmd)


# --------------------------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------------------------
def build_rows(plan: list[dict], outcomes: dict) -> list[dict]:
    rows = []
    for item in plan:
        name, cfg = item["run_name"], item["cfg"]
        m = read_metrics(name) or {}
        lp = cfg.get("lora_parameters", {})
        th = m.get("train_history") or []
        status = outcomes.get(name, {}).get("status") or m.get("status") or "not_run"
        bvl = m.get("best_val_loss") if status in FINISHED else None
        rows.append({
            "run_name": name,
            "lora_rank": lp.get("rank"),
            "lora_scale": lp.get("scale"),
            "learning_rate": cfg.get("learning_rate"),
            "max_seq_length": cfg.get("max_seq_length"),
            "best_step": m.get("best_iter") if bvl is not None else None,
            "best_val_loss": round(bvl, 6) if bvl is not None else None,
            "final_train_loss": round(th[-1]["train_loss"], 6) if th else None,
            "peak_memory_gb": m.get("peak_memory_gb"),
            "wall_clock_min": round(m["wall_clock_sec"] / 60, 1) if m.get("wall_clock_sec") else None,
            "status": status,
            "_adapter_ok": valid_best_adapter(name),
            "_config_path": item["config_path"],
            "_error": outcomes.get(name, {}).get("error"),
            "_wandb_url": (m.get("wandb") or {}).get("url"),
        })
    rows.sort(key=lambda r: (r["best_val_loss"] is None, r["best_val_loss"] or math.inf))
    for i, r in enumerate(rows, 1):
        r["rank_order"] = i if r["best_val_loss"] is not None else None
    return rows


def write_summary(rows: list[dict], winner: dict | None, sweep_meta: dict) -> Path:
    EXP.mkdir(exist_ok=True)
    csv_path = EXP / "sweep_summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r[k]) for k in CSV_COLUMNS})
    (EXP / "sweep_summary.json").write_text(json.dumps(
        {**sweep_meta, "winner": winner["run_name"] if winner else None,
         "runs": [{k.lstrip("_"): v for k, v in r.items()} for r in rows]}, indent=2, default=str))
    return csv_path


def log_wandb_table(rows: list[dict], winner: dict | None, args, mode: str) -> str | None:
    import wandb

    kwargs = dict(project=args.project, name="sweep_summary", job_type="sweep-summary",
                  dir=str(EXP), tags=["M4-16GB", "Qwen2.5-3B-4bit", "QLoRA", "sweep"],
                  config={"configs": [r["_config_path"] for r in rows], "patience": args.patience,
                          "min_delta": args.min_delta}, reinit="finish_previous")
    try:
        run = wandb.init(mode=mode, **kwargs)
    except Exception as e:  # noqa: BLE001
        if mode != "online":
            raise
        say(f"W&B online init failed ({e}); logging the summary offline")
        mode = "offline"
        run = wandb.init(mode=mode, **kwargs)
    table = wandb.Table(columns=CSV_COLUMNS,
                        data=[[r.get(c) for c in CSV_COLUMNS] for r in rows])
    run.log({"sweep_summary": table})
    if winner:
        run.summary.update({"winner": winner["run_name"], "winner_best_val_loss": winner["best_val_loss"],
                            "winner_best_step": winner["best_step"]})
    url = getattr(run, "url", None)
    run.finish()
    if mode == "offline":
        say(f"W&B summary logged offline; sync later with: .venv/bin/wandb sync {rel(EXP)}/wandb/offline-run-*")
    return url


def promote(winner: dict) -> Path:
    src = EXP / winner["run_name"] / "best_adapter"
    ADAPTERS.mkdir(exist_ok=True)
    staging = ADAPTERS / ".promote_tmp"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    for f in ADAPTER_FILES:
        shutil.copy2(src / f, staging / f)

    removed = []
    for p in ADAPTERS.iterdir():  # stale top-level files only; adapters/<run_name>/ dirs are kept
        if p.is_file() or p.is_symlink():
            p.unlink()
            removed.append(p.name)
    for f in ADAPTER_FILES:
        (staging / f).replace(ADAPTERS / f)
    staging.rmdir()

    m = read_metrics(winner["run_name"]) or {}
    meta = {
        "winning_run": winner["run_name"],
        "config_path": winner["_config_path"],
        "config_snapshot": rel(EXP / winner["run_name"] / "config_used.yaml"),
        "best_step": winner["best_step"],
        "best_val_loss": winner["best_val_loss"],
        "source_checkpoint": m.get("best_checkpoint"),
        "source_dir": rel(src),
        "lora_parameters": (m.get("config") or {}).get("lora_parameters"),
        "learning_rate": winner["learning_rate"],
        "status": winner["status"],
        "wandb_url": winner["_wandb_url"],
        "adapters_sha256": hashlib.sha256((ADAPTERS / "adapters.safetensors").read_bytes()).hexdigest(),
        "replaced_files": removed,
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "usage": "mlx_lm.generate --model mlx-community/Qwen2.5-3B-Instruct-4bit --adapter-path adapters",
    }
    (ADAPTERS / "winner_metadata.json").write_text(json.dumps(meta, indent=2))
    return ADAPTERS / "winner_metadata.json"


# --------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", type=Path, default=[Path(c) for c in DEFAULT_CONFIGS])
    ap.add_argument("--project", default="faultiq")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--min-delta", type=float, default=1e-4)
    ap.add_argument("--skip-completed", action="store_true",
                    help="reuse runs whose metrics.json is completed/early_stopped with a valid best_adapter/")
    ap.add_argument("--dry-run", action="store_true", help="validate and print the plan; no training")
    args = ap.parse_args()

    # ---- plan + validation -----------------------------------------------------------------
    ok, plan, names = True, [], set()
    for c in args.configs:
        cfg_path = (ROOT / c).resolve() if not c.is_absolute() else c
        if not cfg_path.is_file():
            say(f"FAIL  config not found: {c}")
            ok = False
            continue
        cfg = load_yaml(cfg_path)
        rep = Report()
        check_schema(cfg_path.stem, cfg, rep, sweep_common=False)
        for e in rep.errors:
            say(f"FAIL  {e}")
        ok &= not rep.errors
        name = cfg_path.stem
        if name in names:
            say(f"FAIL  duplicate run name {name}")
            ok = False
        names.add(name)
        plan.append({"run_name": name, "cfg_path": cfg_path, "config_path": rel(cfg_path), "cfg": cfg,
                     "skip": args.skip_completed and is_reusable(name)})
    if not ok:
        say("config validation failed; nothing was run")
        return 2

    dotenv_keys = load_dotenv()
    wb_mode, wb_why = wandb_preflight()
    env_file = ROOT / ".env"
    say(f".env         {'found' if env_file.is_file() else 'not found'}"
        + (f", loaded {', '.join(dotenv_keys)} (values not printed)" if dotenv_keys else ""))
    say(f"W&B          project={args.project} mode={wb_mode} ({wb_why})")
    say(f"early stop   patience={args.patience}, min_delta={args.min_delta}")
    say(f"execution    sequential, one train_lora.py process per run (peak memory = one run, ~10.7 GB max)")
    say()

    total = 0.0
    say(f"{'#':<3}{'run_name':<18}{'rank':>5}{'lr':>9}{'iters':>7}{'est.':>8}  action")
    for i, item in enumerate(plan, 1):
        cfg = item["cfg"]
        est = 0.0 if item["skip"] else estimate_minutes(cfg)
        total += est
        if item["skip"]:
            m = read_metrics(item["run_name"]) or {}
            action = f"SKIP (reuse {m.get('status')}, best_val_loss={m.get('best_val_loss'):.4f})"
        else:
            prev = read_metrics(item["run_name"])
            action = "RUN" + (f" (overwrites previous {prev.get('status')} result)" if prev else "")
        say(f"{i:<3}{item['run_name']:<18}{cfg['lora_parameters']['rank']:>5}{cfg['learning_rate']:>9.0e}"
            f"{cfg['iters']:>7}{est:>6.0f}m  {action}")
    say(f"estimated total: {total / 60:.1f} h  (early stopping can shorten runs)")

    if args.dry_run:
        return dry_run(plan, args)

    # ---- execute sequentially ----------------------------------------------------------------
    sweep_start = time.time()
    outcomes: dict[str, dict] = {}
    interrupted = False
    for i, item in enumerate(plan, 1):
        name = item["run_name"]
        if item["skip"]:
            outcomes[name] = {"status": read_metrics(name)["status"], "reused": True}
            continue
        cmd = train_cmd(item["cfg_path"], args)
        say()
        say(f"=== [{i}/{len(plan)}] {name} ===")
        say(fmt_cmd(cmd))
        launched = time.time()
        try:
            rc = subprocess.run(cmd, cwd=ROOT).returncode
        except KeyboardInterrupt:
            rc = 130
            interrupted = True
        mpath = EXP / name / "metrics.json"
        fresh = mpath.exists() and mpath.stat().st_mtime >= launched - 1
        m = read_metrics(name) if fresh else None
        status = (m or {}).get("status") if m else None
        if interrupted:
            status = "interrupted"
        if rc != 0 or status not in FINISHED:
            err = (f"train_lora.py exited rc={rc}, status={status or 'no metrics.json written'}"
                   + (f"; log tail: {m['log_tail'][-3:]}" if m and m.get("log_tail") else ""))
            outcomes[name] = {"status": status or "failed", "error": err}
            say(f"run {name} did not finish: {err}")
        else:
            outcomes[name] = {"status": status}
        if interrupted:
            say("sweep interrupted (Ctrl-C); skipping remaining runs")
            break

    # ---- summarise + promote -----------------------------------------------------------------
    rows = build_rows(plan, outcomes)
    eligible = [r for r in rows if r["status"] in FINISHED and r["best_val_loss"] is not None and r["_adapter_ok"]]
    winner = eligible[0] if eligible and not interrupted else None
    meta = {"finished_at": datetime.now(timezone.utc).isoformat(), "interrupted": interrupted,
            "sweep_wall_clock_min": round((time.time() - sweep_start) / 60, 1),
            "patience": args.patience, "min_delta": args.min_delta,
            "errors": {k: v["error"] for k, v in outcomes.items() if v.get("error")}}
    csv_path = write_summary(rows, winner, meta)

    say()
    say(f"sweep summary -> {rel(csv_path)}")
    say(f"{'rank':<6}{'run_name':<18}{'r':>4}{'lr':>9}{'best_step':>10}{'best_val':>10}{'train':>8}{'peak GB':>9}{'min':>7}  status")
    for r in rows:
        f = lambda v, spec: format(v, spec) if v is not None else "-"  # noqa: E731
        say(f"{f(r['rank_order'], ''):<6}{r['run_name']:<18}{f(r['lora_rank'], ''):>4}{f(r['learning_rate'], '.0e'):>9}"
            f"{f(r['best_step'], ''):>10}{f(r['best_val_loss'], '.4f'):>10}{f(r['final_train_loss'], '.3f'):>8}"
            f"{f(r['peak_memory_gb'], '.2f'):>9}{f(r['wall_clock_min'], '.1f'):>7}  {r['status']}")
    for k, v in meta["errors"].items():
        say(f"error  {k}: {v}")

    try:
        url = log_wandb_table(rows, winner, args, wb_mode)
        say(f"W&B table 'sweep_summary' logged" + (f": {url}" if url else ""))
    except Exception as e:  # noqa: BLE001 - the CSV is the source of truth; W&B is best effort
        say(f"W&B summary logging failed ({e}); CSV/JSON summary is still complete")

    if winner:
        meta_path = promote(winner)
        say(f"winner       {winner['run_name']} (best_val_loss {winner['best_val_loss']:.4f} @ step {winner['best_step']})")
        say(f"promoted     {rel(EXP / winner['run_name'] / 'best_adapter')}/ -> adapters/  ({rel(meta_path)})")
    elif interrupted:
        say("no adapter promoted: sweep was interrupted (rerun with --skip-completed to resume)")
    else:
        say("no adapter promoted: no run finished with a valid best_adapter/")
    return 0 if winner and not meta["errors"] else 1


def dry_run(plan: list[dict], args) -> int:
    say()
    say("dry run: per-config train_lora.py --dry-run (CLI, shim, data, snapshot, W&B offline)")
    ok = True
    for item in plan:
        if item["skip"]:
            say(f"  [skip] {item['run_name']}: reusable result, not re-validated")
            continue
        cmd = train_cmd(item["cfg_path"], args) + ["--dry-run"]
        pr = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
        passed = pr.returncode == 0 and "DRY RUN PASSED" in pr.stdout
        ok &= passed
        fails = [l for l in pr.stdout.splitlines() if "FAIL" in l]
        say(f"  [{'ok' if passed else 'FAIL'}] {item['run_name']}"
            + ("" if passed else f": rc={pr.returncode} {fails[-3:] or pr.stderr[-400:]}"))

    say()
    say("summary schema check: building wandb.Table with the sweep_summary columns (no run created)")
    try:
        import wandb
        wandb.Table(columns=CSV_COLUMNS, data=[[None] * len(CSV_COLUMNS)])
        say(f"  [ok] columns: {', '.join(CSV_COLUMNS)}")
    except Exception as e:  # noqa: BLE001
        ok = False
        say(f"  [FAIL] wandb.Table: {e}")

    stale = sorted(p.name for p in ADAPTERS.iterdir() if p.is_file()) if ADAPTERS.exists() else []
    say()
    say("planned outputs:")
    say(f"  experiments/<run_name>/metrics.json, best_adapter/   (one per run)")
    say(f"  experiments/sweep_summary.csv  (+ sweep_summary.json)  sorted by best_val_loss")
    say(f"  W&B run 'sweep_summary' (job_type=sweep-summary) with wandb.Table 'sweep_summary'")
    say(f"  adapters/adapters.safetensors + adapter_config.json + winner_metadata.json  (winner)")
    say(f"  stale top-level files in adapters/ that promotion would replace: {stale or 'none'}")
    say()
    say("command for the full sweep:")
    print("  .venv/bin/python scripts/run_sweep.py" + (" --skip-completed" if args.skip_completed else ""), flush=True)
    say(f"DRY RUN {'PASSED' if ok else 'FAILED'}: no training was started")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
