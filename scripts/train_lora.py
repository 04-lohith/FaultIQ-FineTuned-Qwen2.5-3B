"""Step 2.2: run one mlx-lm LoRA sweep config with W&B tracking, early stopping and a local JSON log.

    .venv/bin/python scripts/train_lora.py --config configs/run1_r16_lr1e4.yaml
    .venv/bin/python scripts/train_lora.py --config configs/run1_r16_lr1e4.yaml --dry-run
    .venv/bin/python scripts/train_lora.py --config configs/run2_r8_lr2e4.yaml --run-name r8_retry --patience 0

What a run produces (run_name = YAML stem unless --run-name is given):
    experiments/<run_name>/config_used.yaml   byte-exact copy of the input YAML, made before launch
    experiments/<run_name>/metrics.json       config, train/val history, peak memory, wall clock, status
    experiments/<run_name>/train.log          full console output of the child process
    experiments/<run_name>/best_adapter/      adapters.safetensors + adapter_config.json for the best
                                              val-loss checkpoint (load with --adapter-path)
    experiments/<run_name>/wandb/             W&B run files (an offline run when not logged in)
    adapters/<run_name>/                      mlx-lm adapter output and NNNNNNN_ checkpoints

Design notes
------------
* Logging. mlx-lm 0.32.2 can report to W&B natively (`--report-to wandb`), but that callback
  can't set tags or a run name (it uses the adapter dir name) and has no early stopping. Its
  console output also no longer prints learning rate, it/s or peak memory. So the child runs
  scripts/mlx_lora_shim.py, which is the unchanged `mlx_lm.lora.main()` with the
  reporting-callback factory swapped for one that writes every callback payload to stdout as a
  `@@FAULTIQ {json}` line. This script owns the single W&B run; native reporting is disabled
  by construction, so there are never duplicate runs.
* Early stopping. After `--patience` consecutive validations without val loss improving by
  more than --min-delta, the child is terminated. Validations happen every steps_per_eval
  (= save_every), so a checkpoint exists for every candidate best step.
* Step alignment. mlx-lm validates at the top of iteration N, before that iteration's update,
  and prints "N". Val metrics are logged at step N, matching the console and the
  N-numbered checkpoint. The checkpoint holds one more update than the weights that were
  validated, a 1-step difference that doesn't matter at 344 steps/epoch.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SHIM = SCRIPTS / "mlx_lora_shim.py"
VENV_BIN = ROOT / ".venv" / "bin"
TAG = "@@FAULTIQ "
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
WANDB_TAGS = ["M4-16GB", "Qwen2.5-3B-4bit", "QLoRA"]
REQUIRED_CLI_FLAGS = ("--config", "--adapter-path", "--report-to", "--project-name")

sys.path.insert(0, str(SCRIPTS))


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def say(msg: str = "") -> None:
    print(f"[train_lora] {msg}" if msg else "", flush=True)


def rel(p: Path) -> str:
    """Project-relative path when possible (configs may also live outside the repo)."""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    tmp.replace(path)


def load_yaml(path: Path) -> dict:
    import mlx_lm.lora as mlx_lora
    import yaml

    with open(path) as f:  # mlx-lm's loader parses `1e-4` as float, like the real CLI
        return yaml.load(f, mlx_lora.yaml_loader) or {}


def load_dotenv(path: Path = ROOT / ".env") -> list[str]:
    """Minimal .env loader (KEY=VALUE lines, # comments). Never overrides variables already set."""
    loaded = []
    if not path.is_file():
        return loaded
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.removeprefix("export ").split("=", 1)
        key, val = key.strip(), val.strip().strip("'\"")
        if key and val and key not in os.environ:
            os.environ[key] = val
            loaded.append(key)
    return loaded


def wandb_preflight() -> tuple[str, str]:
    """Return (mode, explanation). Never prompts."""
    try:
        import wandb
    except ImportError:
        return "disabled", "wandb not installed in .venv (.venv/bin/pip install -q wandb)"
    preset = os.environ.get("WANDB_MODE")
    if preset in ("offline", "disabled"):
        return preset, f"WANDB_MODE={preset} set in the environment"
    if os.environ.get("WANDB_API_KEY"):
        return "online", "authenticated via WANDB_API_KEY (environment or .env)"
    try:
        if wandb.login(prompt=False, verify=False):
            return "online", "authenticated via stored wandb credentials (~/.netrc)"
    except Exception as e:  # noqa: BLE001 - any auth/config failure means offline
        return "offline", f"wandb login check failed ({e}); logging offline"
    return "offline", "no W&B credentials found (WANDB_API_KEY / `wandb login`); logging offline"


def init_wandb(mode: str, project: str, run_name: str, config: dict, exp_dir: Path, job_type: str):
    import wandb

    kwargs = dict(project=project, name=run_name, config=config, tags=WANDB_TAGS,
                  dir=str(exp_dir), job_type=job_type, reinit="finish_previous")
    try:
        return wandb.init(mode=mode, **kwargs), mode
    except Exception as e:  # noqa: BLE001
        if mode != "online":
            raise
        say(f"W&B online init failed ({e}); retrying offline")
        return wandb.init(mode="offline", **kwargs), "offline"


def cli_help_check() -> dict:
    exe = VENV_BIN / "mlx_lm.lora"
    out = subprocess.run([str(exe), "--help"], capture_output=True, text=True, timeout=120)
    text = out.stdout + out.stderr
    flags = set(re.findall(r"--[a-z][a-z0-9-]*", text))
    return {
        "executable": str(exe),
        "returncode": out.returncode,
        "missing_flags": [f for f in REQUIRED_CLI_FLAGS if f not in flags],
        "native_report_to": "--report-to" in flags and "wandb" in text,
    }


def resolve_best_checkpoint(adapter_dir: Path, best_iter, iters: int, save_every: int, status: str):
    if best_iter is None:
        return None
    if best_iter == iters and status == "completed":
        p = adapter_dir / "adapters.safetensors"
    elif best_iter % save_every == 0:
        p = adapter_dir / f"{best_iter:07d}_adapters.safetensors"
    else:
        return None  # e.g. the iteration-1 baseline: no checkpoint exists
    return p if p.exists() else None


# --------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path, help="mlx-lm LoRA YAML (e.g. configs/run1_r16_lr1e4.yaml)")
    ap.add_argument("--project", default="faultiq", help="W&B project (default: faultiq)")
    ap.add_argument("--run-name", default=None, help="override run name (default: YAML filename stem)")
    ap.add_argument("--patience", type=int, default=3,
                    help="stop after N validations without improvement; 0 disables (default: 3)")
    ap.add_argument("--min-delta", type=float, default=1e-4,
                    help="minimum val-loss decrease that counts as an improvement (default: 1e-4)")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate config, CLI, W&B and snapshotting, print the command, don't train")
    args = ap.parse_args()

    cfg_path = args.config.resolve()
    if not cfg_path.is_file():
        say(f"config not found: {args.config}")
        return 2
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        say(f"warning: not running inside the project venv ({sys.executable}); "
            "use .venv/bin/python scripts/train_lora.py")

    # ---- config + schema -------------------------------------------------------------------
    from validate_configs import Report, check_schema

    cfg = load_yaml(cfg_path)
    run_name = args.run_name or cfg_path.stem
    rep = Report()
    check_schema(cfg_path.stem, cfg, rep, sweep_common=False)
    for k in ("iters", "save_every", "steps_per_eval", "data", "model"):
        if k not in cfg:
            rep.err(f"{cfg_path.stem}: '{k}' must be set explicitly in the YAML")
    for w in rep.warnings:
        say(f"WARN  {w}")
    for e in rep.errors:
        say(f"FAIL  {e}")
    if rep.errors:
        say("config failed schema validation; aborting")
        return 2
    if cfg.get("report_to"):
        say(f"note: ignoring report_to={cfg['report_to']!r} in YAML; train_lora.py owns W&B logging")

    adapter_dir = ROOT / "adapters" / run_name
    exp_dir = ROOT / "experiments" / run_name
    # A dry run writes only into experiments/<run>/dry_run/, so it can never overwrite a real
    # run's config_used.yaml / metrics.json (run_sweep.py --skip-completed relies on those).
    work_dir = exp_dir / "dry_run" if args.dry_run else exp_dir
    work_dir.mkdir(parents=True, exist_ok=True)

    # ---- reproducibility snapshot (before anything is launched) ----------------------------
    snapshot = work_dir / "config_used.yaml"
    shutil.copy2(cfg_path, snapshot)
    assert snapshot.read_bytes() == cfg_path.read_bytes()

    # CLI flags override YAML in mlx-lm; adapter-path follows run_name so a --run-name
    # override never writes into another run's adapter directory.
    overrides = {"adapter_path": str(adapter_dir.relative_to(ROOT))}
    cmd = [sys.executable, "-u", str(SHIM), "--config", str(cfg_path),
           "--adapter-path", overrides["adapter_path"]]
    plain_cmd = [str(VENV_BIN / "mlx_lm.lora"), "--config", str(cfg_path),
                 "--adapter-path", overrides["adapter_path"]]

    dotenv_keys = load_dotenv()
    if dotenv_keys:
        say(f".env         loaded {', '.join(dotenv_keys)} (values not printed)")
    wb_mode, wb_why = wandb_preflight()
    if args.dry_run and wb_mode == "online":
        wb_mode_used, wb_why = "offline", wb_why + "; --dry-run always inits offline (no cloud run created)"
    else:
        wb_mode_used = wb_mode

    wandb_config = {**cfg, "faultiq": {
        "run_name": run_name, "config_path": str(rel(cfg_path)),
        "overrides": overrides, "patience": args.patience, "min_delta": args.min_delta,
        "mlx_lm_version": __import__("mlx_lm").__version__,
    }}
    metrics = {
        "run_name": run_name,
        "status": "starting",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(rel(cfg_path)),
        "config": cfg,
        "overrides": overrides,
        "early_stopping": {"patience": args.patience, "min_delta": args.min_delta},
        "command": cmd,
        "wandb": {"project": args.project, "mode": wb_mode_used, "note": wb_why},
        "train_history": [],
        "val_history": [],
        "best_val_loss": None,
        "best_iter": None,
        "best_checkpoint": None,
        "peak_memory_gb": None,
        "wall_clock_sec": None,
        "warnings": [],
    }
    metrics_path = work_dir / ("dry_run.json" if args.dry_run else "metrics.json")

    say(f"run_name     {run_name}")
    say(f"config       {rel(cfg_path)}  ->  {snapshot.relative_to(ROOT)}")
    say(f"adapters     {overrides['adapter_path']}/")
    say(f"W&B          project={args.project} mode={wb_mode_used} ({wb_why})")
    say(f"early stop   " + (f"patience={args.patience} evals, min_delta={args.min_delta}" if args.patience else "disabled"))

    if args.dry_run:
        return dry_run(args, cfg, cmd, plain_cmd, run_name, work_dir, snapshot, metrics, metrics_path,
                       wandb_config, wb_mode_used)

    # ---- real training ---------------------------------------------------------------------
    stale = exp_dir / "best_adapter"
    if stale.exists():  # never let a previous run's adapter survive into this run's results
        shutil.rmtree(stale)
    run, wb_mode_used = init_wandb(wb_mode_used, args.project, run_name, wandb_config, exp_dir, "train")
    metrics["wandb"].update(mode=wb_mode_used, run_id=getattr(run, "id", None), url=getattr(run, "url", None))
    write_json(metrics_path, metrics)

    say("launching: " + " ".join(cmd))
    t0 = time.time()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "true"}
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    best, bad, stop_reason = math.inf, 0, None
    peak = 0.0
    status = "running"
    log_tail: list[str] = []
    metrics["status"] = status

    try:
        with open(exp_dir / "train.log", "w") as log:
            for line in proc.stdout:
                if not line.startswith(TAG):
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    plain = ANSI_RE.sub("", line)
                    log.write(plain)
                    log_tail = (log_tail + [plain.rstrip()])[-60:]
                    if "[WARNING]" in line:
                        metrics["warnings"].append(line.strip())
                    continue
                ev = json.loads(line[len(TAG):])
                kind = ev.get("event")

                if kind == "train":
                    it = int(ev["iteration"])
                    peak = max(peak, float(ev["peak_memory"]))
                    rec = {
                        "iter": it,
                        "train_loss": ev["train_loss"],
                        "learning_rate": ev["learning_rate"],
                        "iters_per_sec": ev["iterations_per_second"],
                        "tokens_per_sec": ev["tokens_per_second"],
                        "trained_tokens": ev["trained_tokens"],
                        "peak_memory_gb": ev["peak_memory"],
                        "elapsed_sec": round(ev["t"] - t0, 2),
                    }
                    metrics["train_history"].append(rec)
                    run.log({
                        "train/loss": rec["train_loss"],
                        "train/learning_rate": rec["learning_rate"],
                        "perf/iters_per_sec": rec["iters_per_sec"],
                        "perf/tokens_per_sec": rec["tokens_per_sec"],
                        "perf/trained_tokens": rec["trained_tokens"],
                        "system/peak_memory_gb": rec["peak_memory_gb"],
                    }, step=it)

                elif kind == "val":
                    it = int(ev["console_iter"])
                    loss = float(ev["val_loss"])
                    peak = max(peak, float(ev["peak_memory"]))
                    improved = loss < best - args.min_delta
                    if improved:
                        best, bad = loss, 0
                        metrics["best_val_loss"], metrics["best_iter"] = loss, it
                    else:
                        bad += 1
                    rec = {"iter": it, "updates_done": ev["iteration"], "val_loss": loss,
                           "duration_sec": ev["val_time"], "peak_memory_gb": ev["peak_memory"],
                           "improved": improved, "elapsed_sec": round(ev["t"] - t0, 2)}
                    metrics["val_history"].append(rec)
                    run.log({"eval/loss": loss, "eval/duration_sec": rec["duration_sec"],
                             "eval/best_loss": best, "system/peak_memory_gb": rec["peak_memory_gb"]},
                            step=it)
                    metrics["peak_memory_gb"] = round(peak, 3)
                    write_json(metrics_path, metrics)
                    flag = "best" if improved else f"no improvement {bad}/{args.patience or '∞'}"
                    say(f"val @ {it}: {loss:.4f} ({flag}; best {best:.4f} @ {metrics['best_iter']})")
                    if args.patience and bad >= args.patience:
                        stop_reason = (f"val loss did not improve for {bad} consecutive evals "
                                       f"(best {best:.4f} @ iter {metrics['best_iter']})")
                        say(f"early stopping: {stop_reason}")
                        proc.terminate()
                        break
        try:
            rc = proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait()
        if stop_reason:
            status = "early_stopped"
        elif rc == 0:
            status = "completed"
        else:
            status = "failed"
    except KeyboardInterrupt:
        say("interrupted: stopping mlx_lm.lora")
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        rc, status = 130, "interrupted"
    finally:
        if proc.poll() is None:
            proc.kill()

    # ---- finalize --------------------------------------------------------------------------
    wall = time.time() - t0
    best_ckpt = resolve_best_checkpoint(adapter_dir, metrics["best_iter"], int(cfg["iters"]),
                                        int(cfg["save_every"]), status)
    if best_ckpt is not None:
        out = exp_dir / "best_adapter"
        out.mkdir(exist_ok=True)
        shutil.copy2(best_ckpt, out / "adapters.safetensors")
        if (adapter_dir / "adapter_config.json").exists():
            shutil.copy2(adapter_dir / "adapter_config.json", out / "adapter_config.json")
        metrics["best_checkpoint"] = str(best_ckpt.relative_to(ROOT))
        metrics["best_adapter_dir"] = str(out.relative_to(ROOT))

    metrics.update(status=status, returncode=rc, stop_reason=stop_reason, wall_clock_sec=round(wall, 1),
                   peak_memory_gb=round(peak, 3) if peak else None,
                   finished_at=datetime.now(timezone.utc).isoformat())
    if status == "failed":
        metrics["log_tail"] = log_tail
    write_json(metrics_path, metrics)

    run.summary.update({"status": status, "best_val_loss": metrics["best_val_loss"],
                        "best_iter": metrics["best_iter"], "peak_memory_gb": metrics["peak_memory_gb"],
                        "wall_clock_sec": metrics["wall_clock_sec"], "stop_reason": stop_reason})
    run.finish(exit_code=0 if status in ("completed", "early_stopped") else 1)

    say()
    say(f"status       {status}" + (f" ({stop_reason})" if stop_reason else "") + f", rc={rc}")
    if metrics["best_checkpoint"]:
        say(f"best val     {metrics['best_val_loss']:.4f} @ iter {metrics['best_iter']} -> "
            f"{metrics['best_adapter_dir']}/ (from {metrics['best_checkpoint']})")
    elif metrics["best_iter"] == 1:
        say(f"best val     {metrics['best_val_loss']:.4f} @ iter 1 = the untrained baseline; "
            "fine-tuning never improved on it, so no adapter was exported")
    else:
        say(f"best val     {metrics['best_val_loss']} @ iter {metrics['best_iter']} (no checkpoint found)")
    say(f"peak memory  {metrics['peak_memory_gb']} GB, wall clock {wall / 60:.1f} min")
    say(f"metrics      {metrics_path.relative_to(ROOT)}")
    if wb_mode_used == "offline":
        say(f"W&B offline: sync later with  .venv/bin/wandb sync {exp_dir.relative_to(ROOT)}/wandb/offline-run-*")
    return 0 if status in ("completed", "early_stopped") else 1


def dry_run(args, cfg, cmd, plain_cmd, run_name, exp_dir, snapshot, metrics, metrics_path,
            wandb_config, wb_mode) -> int:
    ok = True
    say()
    say("dry run: checks")

    # 1. mlx_lm.lora CLI surface
    help_info = cli_help_check()
    good = help_info["returncode"] == 0 and not help_info["missing_flags"]
    ok &= good
    say(f"  [{'ok' if good else 'FAIL'}] mlx_lm.lora --help: flags {', '.join(REQUIRED_CLI_FLAGS)} "
        + ("present" if good else f"missing {help_info['missing_flags']}"))
    say(f"  [ok] native --report-to wandb supported: {help_info['native_report_to']} -> not used; "
        "shim replaces mlx-lm's reporting callbacks, so train_lora.py owns the only W&B run")

    # 2. shim probe: parse + merge args in a real subprocess exactly like mlx_lm.lora.main()
    env = {**os.environ, "FAULTIQ_SHIM_PROBE": "1"}
    pr = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
    probe = next((json.loads(l[len(TAG):]) for l in pr.stdout.splitlines() if l.startswith(TAG)), None)
    eff = (probe or {}).get("effective_args", {})
    mism = {k: (v, eff.get(k)) for k, v in cfg.items()
            if k != "adapter_path" and eff.get(k) != v}
    if eff.get("adapter_path") != metrics["overrides"]["adapter_path"]:
        mism["adapter_path"] = (metrics["overrides"]["adapter_path"], eff.get("adapter_path"))
    good = pr.returncode == 0 and probe is not None and not mism
    ok &= good
    say(f"  [{'ok' if good else 'FAIL'}] shim probe (subprocess argparse + YAML merge): "
        + ("every YAML key resolves unchanged" if good else f"rc={pr.returncode} mismatches={mism} {pr.stderr[-500:]}"))
    import mlx_lm.lora as mlx_lora
    good = callable(getattr(mlx_lora, "get_reporting_callbacks", None)) and callable(getattr(mlx_lora, "main", None))
    ok &= good
    say(f"  [{'ok' if good else 'FAIL'}] patch point mlx_lm.lora.get_reporting_callbacks present")

    # 3. data files
    data_dir = (ROOT / cfg["data"]).resolve()
    missing = [s for s in ("train", "valid") if not (data_dir / f"{s}.jsonl").exists()]
    ok &= not missing
    say(f"  [{'ok' if not missing else 'FAIL'}] data: {cfg['data']}/{{train,valid}}.jsonl "
        + ("found" if not missing else f"missing {missing}"))

    # 4. snapshot
    same = snapshot.read_bytes() == (ROOT / metrics["config_path"]).read_bytes()
    ok &= same
    say(f"  [{'ok' if same else 'FAIL'}] config snapshot byte-identical: {snapshot.relative_to(ROOT)}")

    # 5. W&B init / log / finish (offline, so no cloud run is created by a dry run)
    try:
        run, mode_used = init_wandb(wb_mode, args.project, f"{run_name}-dryrun",
                                    {**wandb_config, "dry_run": True}, exp_dir, "dry-run")
        run.log({"dry_run/ok": 1}, step=0)
        wb_dir = Path(run.dir).parent
        run.finish()
        say(f"  [ok] wandb.init/log/finish ({mode_used}, tags={WANDB_TAGS}) -> {wb_dir.relative_to(ROOT)}")
        metrics["wandb"]["dry_run_dir"] = str(wb_dir.relative_to(ROOT))
    except Exception as e:  # noqa: BLE001
        ok = False
        say(f"  [FAIL] wandb init: {e}")

    metrics.update(status="dry_run" if ok else "dry_run_failed", cli=help_info,
                   finished_at=datetime.now(timezone.utc).isoformat())
    write_json(metrics_path, metrics)

    iters, every = int(cfg["iters"]), int(cfg["steps_per_eval"])
    n_evals = len({1, iters, *range(every, iters + 1, every)})
    say()
    say("exact training command (what train_lora.py launches):")
    print("  " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    say("equivalent stock CLI (same training, minus the JSON metric lines):")
    print("  " + " ".join(f'"{c}"' if " " in c else c for c in plain_cmd))
    say()
    say("created:")
    for p in sorted(exp_dir.iterdir()):
        say(f"  {p.relative_to(ROOT)}{'/' if p.is_dir() else ''}")
    say(f"plan: {iters} iters, eval every {every} ({n_evals} evals incl. iter 1 and final), "
        f"checkpoints every {cfg['save_every']}")
    say(f"DRY RUN {'PASSED' if ok else 'FAILED'}: no training was started")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
