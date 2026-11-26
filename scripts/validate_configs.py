"""Step 2.1 dry-run validator for the FaultIQ LoRA sweep configs (zero training steps).

Checks, for every configs/*.yaml:
  * every key exists in the installed mlx_lm.lora.CONFIG_DEFAULTS (mlx-lm silently accepts
    unknown keys, so a typo or a deprecated key such as `alpha` / `lora_layers` would be ignored),
  * value types match the defaults and the shared Step 2.1 fields are identical across runs,
  * lora_parameters only uses {rank, scale, dropout, keys} and every key names a real
    Linear module inside the model's transformer blocks,
  * the data directory has train/valid/test splits and gold_benchmark.jsonl exists.

Then tokenizes every split with the model's own tokenizer through mlx_lm's ChatDataset
(the exact code path training uses, with mask_prompt) and reports token-length stats,
truncation against max_seq_length, iterations per epoch and LoRA trainable-parameter counts.

    .venv/bin/python scripts/validate_configs.py                 # schema + data checks
    .venv/bin/python scripts/validate_configs.py --memory-probe  # + one fwd/bwd pass per config
                                                                 #   (downloads ~1.7 GB weights)

Exit code is non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import mlx_lm
import mlx_lm.lora as mlx_lora
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
SPLITS = ("train", "valid", "test")
GOLD = "gold_benchmark"

DEPRECATED_KEYS = {
    "alpha": "use lora_parameters.scale (mlx scale == PEFT alpha / rank)",
    "lora_alpha": "use lora_parameters.scale",
    "lora_layers": "renamed to num_layers",
    "lora_rank": "use lora_parameters.rank",
    "lora_dropout": "use lora_parameters.dropout",
    "use_dora": "use fine_tune_type: dora",
    "epochs": "mlx-lm trains by iters, not epochs",
}
LORA_PARAM_KEYS = {"rank", "scale", "dropout", "keys"}

# Shared Step 2.1 values that must be identical in every sweep config.
COMMON = {
    "model": "mlx-community/Qwen2.5-3B-Instruct-4bit",
    "data": "./mlx_data",
    "train": True,
    "seed": 42,
    "batch_size": 4,
    "num_layers": 16,
    "max_seq_length": 768,
    "mask_prompt": True,
    "steps_per_report": 25,
    "steps_per_eval": 50,
    "save_every": 50,
    "val_batches": -1,
    "grad_checkpoint": False,
}
COMMON_LORA = {
    "scale": 2.0,
    "dropout": 0.05,
    "keys": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"],
}


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def load_yaml(path: Path) -> dict:
    # Use mlx_lm's own loader: it registers a float resolver so `1e-4` parses as a float
    # (stock PyYAML would read it as the string "1e-4").
    with open(path) as f:
        return yaml.load(f, mlx_lora.yaml_loader) or {}


def check_schema(name: str, cfg: dict, rep: Report, sweep_common: bool = True) -> None:
    """Schema/type checks; with sweep_common, also enforce the shared Step 2.1 sweep values."""
    defaults = mlx_lora.CONFIG_DEFAULTS
    for k, v in cfg.items():
        if k in DEPRECATED_KEYS:
            rep.err(f"{name}: deprecated key '{k}' ({DEPRECATED_KEYS[k]})")
        elif k not in defaults:
            rep.err(f"{name}: unknown key '{k}' (not in mlx_lm {mlx_lm.__version__} CONFIG_DEFAULTS)")
            continue
        d = defaults.get(k)
        if d is None or v is None:
            continue
        if isinstance(d, bool) != isinstance(v, bool):
            rep.err(f"{name}: '{k}' should be bool, got {type(v).__name__}")
        elif isinstance(d, float) and not isinstance(v, (int, float)):
            rep.err(f"{name}: '{k}' should be a number, got {v!r} ({type(v).__name__})")
        elif isinstance(d, int) and not isinstance(d, bool) and not isinstance(v, int):
            rep.err(f"{name}: '{k}' should be int, got {v!r} ({type(v).__name__})")
        elif isinstance(d, (str, dict)) and not isinstance(v, type(d)):
            rep.err(f"{name}: '{k}' should be {type(d).__name__}, got {type(v).__name__}")

    lp = cfg.get("lora_parameters") or {}
    for k in lp:
        if k not in LORA_PARAM_KEYS:
            rep.err(f"{name}: unknown lora_parameters key '{k}' (allowed: {sorted(LORA_PARAM_KEYS)})")
    for k in ("rank", "scale", "dropout"):
        if k not in lp:
            rep.err(f"{name}: lora_parameters.{k} missing (would fall back to mlx default)")
    if not isinstance(lp.get("rank", 0), int) or lp.get("rank", 0) <= 0:
        rep.err(f"{name}: lora_parameters.rank must be a positive int")
    if not 0.0 <= float(lp.get("dropout", 0.0)) < 1.0:
        rep.err(f"{name}: lora_parameters.dropout must be in [0, 1)")

    for k, want in (COMMON if sweep_common else {}).items():
        if cfg.get(k) != want:
            rep.err(f"{name}: {k}={cfg.get(k)!r}, expected shared value {want!r}")
    for k, want in (COMMON_LORA if sweep_common else {}).items():
        if lp.get(k) != want:
            rep.err(f"{name}: lora_parameters.{k}={lp.get(k)!r}, expected shared value {want!r}")

    lr = cfg.get("learning_rate")
    if isinstance(lr, (int, float)) and not 1e-6 <= lr <= 1e-3:
        rep.warn(f"{name}: learning_rate={lr} is outside the usual LoRA range [1e-6, 1e-3]")
    # iters need not be a multiple of steps_per_eval / save_every: mlx-lm always evaluates at
    # it == iters and writes adapters.safetensors after the loop.


def model_shape(model_id: str):
    """Build the model skeleton lazily (no weights loaded) to read its module names and shapes."""
    from huggingface_hub import snapshot_download
    from mlx_lm.utils import _get_classes

    path = Path(snapshot_download(model_id, allow_patterns=["*.json", "*.txt", "tokenizer*"]))
    config = json.loads((path / "config.json").read_text())
    model_cls, args_cls = _get_classes(config)
    model = model_cls(args_cls.from_dict(config))
    return path, config, model


def lora_param_count(model, num_layers: int, keys: list[str], rank: int, rep: Report, name: str):
    import mlx.nn as nn

    layers = model.layers[-num_layers:]
    mods = dict(layers[0].named_modules())
    total = 0
    for k in keys:
        m = mods.get(k)
        if m is None or not isinstance(m, (nn.Linear, nn.QuantizedLinear)):
            rep.err(f"{name}: lora key '{k}' is not a Linear module in {type(layers[0]).__name__}")
            continue
        out_dims, in_dims = m.weight.shape
        total += rank * (in_dims + out_dims)
    return total * len(layers)


def token_stats(tok_path: Path, data_dir: Path, rep: Report) -> dict:
    from mlx_lm.tuner.datasets import ChatDataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tok_path)
    stats = {}
    for split in (*SPLITS, GOLD):
        f = data_dir / f"{split}.jsonl"
        if not f.exists():
            if split == GOLD:
                rep.warn(f"{f.relative_to(ROOT)} missing: Step 1.4 gold benchmark still needs to be generated")
            else:
                rep.err(f"{f.relative_to(ROOT)} missing")
            continue
        rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        ds = ChatDataset(rows, tokenizer, mask_prompt=True)
        totals, completions = [], []
        for i, r in enumerate(rows):
            toks, offset = ds.process(r)
            totals.append(len(toks))
            completions.append(len(toks) - offset)
            if len(toks) - offset <= 0:
                rep.err(f"{split}.jsonl row {i + 1}: no completion tokens after prompt masking")
        totals_sorted = sorted(totals)
        stats[split] = {
            "rows": len(rows),
            "max": max(totals),
            "mean": statistics.mean(totals),
            "p95": totals_sorted[int(0.95 * (len(totals) - 1))],
            "max_completion": max(completions),
            "mean_completion": statistics.mean(completions),
            "lengths": totals,
        }
    return stats


def memory_probe(cfg: dict, stats: dict) -> tuple[float, float]:
    """Load weights, attach LoRA, run ONE forward+backward on the longest training batch.

    No optimizer update is applied, so this is a zero-training-step memory check.
    Returns (model-loaded GB, peak GB).
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load
    from mlx_lm.tuner.trainer import default_loss
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.tuner.datasets import ChatDataset

    mx.reset_peak_memory()
    model, tokenizer = load(cfg["model"])
    model.freeze()
    linear_to_lora_layers(model, cfg["num_layers"], cfg["lora_parameters"])
    model.train()
    mx.eval(model.parameters())
    loaded = mx.get_active_memory() / 1e9

    rows = [json.loads(l) for l in (ROOT / cfg["data"] / "train.jsonl").read_text().splitlines() if l.strip()]
    ds = ChatDataset(rows, tokenizer, mask_prompt=True)
    longest = sorted(range(len(rows)), key=lambda i: stats["train"]["lengths"][i])[-cfg["batch_size"]:]
    seqs = [ds.process(rows[i]) for i in longest]
    width = max(len(t) for t, _ in seqs)
    batch = mx.array([t + [0] * (width - len(t)) for t, _ in seqs], dtype=mx.int32)
    lengths = mx.array([[off, len(t)] for t, off in seqs], dtype=mx.int32)

    loss_and_grad = nn.value_and_grad(model, default_loss)
    (loss, _), grads = loss_and_grad(model, batch, lengths)
    mx.eval(loss, grads)
    peak = mx.get_peak_memory() / 1e9
    del model, grads
    mx.clear_cache()
    return loaded, peak


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="*", type=Path, default=sorted(CONFIG_DIR.glob("*.yaml")))
    ap.add_argument("--memory-probe", action="store_true",
                    help="load weights and run one fwd/bwd pass per config (no optimizer step)")
    args = ap.parse_args()

    rep = Report()
    if not args.configs:
        print(f"No YAML files found in {CONFIG_DIR}")
        return 1
    cfgs = {p.stem: load_yaml(p) for p in args.configs}
    for name, cfg in cfgs.items():
        check_schema(name, cfg, rep)

    models = {c.get("model") for c in cfgs.values()}
    data_dirs = {c.get("data") for c in cfgs.values()}
    if len(models) != 1 or len(data_dirs) != 1:
        rep.err(f"configs disagree on model/data: {models} / {data_dirs}")
    model_id, data_dir = next(iter(models)), ROOT / next(iter(data_dirs))

    tok_path, mconf, skeleton = model_shape(model_id)
    n_blocks = len(skeleton.layers)
    stats = token_stats(tok_path, data_dir, rep)

    # ---- token-length table -------------------------------------------------------------
    max_seq = max(c.get("max_seq_length", 0) for c in cfgs.values())
    print(f"\nmlx-lm {mlx_lm.__version__} | model {model_id} "
          f"({n_blocks} blocks, hidden {mconf['hidden_size']}, "
          f"{mconf.get('quantization', {}).get('bits', 16)}-bit)")
    print(f"\nToken lengths (Qwen chat template, mask_prompt=true) vs max_seq_length={max_seq}")
    hdr = f"{'split':<15}{'rows':>6}{'max':>6}{'p95':>6}{'mean':>8}{'max_out':>9}{'mean_out':>10}{'> max_seq':>11}"
    print(hdr + "\n" + "-" * len(hdr))
    for split, s in stats.items():
        over = sum(l > max_seq for l in s["lengths"])
        if over and split in SPLITS:
            rep.err(f"{split}: {over} rows exceed max_seq_length={max_seq} and would be truncated")
        print(f"{split:<15}{s['rows']:>6}{s['max']:>6}{s['p95']:>6}{s['mean']:>8.1f}"
              f"{s['max_completion']:>9}{s['mean_completion']:>10.1f}{over:>11}")
    if stats:
        overall = max(s["max"] for s in stats.values())
        print(f"Longest row across all files: {overall} tokens "
              f"({overall / max_seq:.0%} of {max_seq}); truncation-free: {overall <= max_seq}")

    # ---- config table -------------------------------------------------------------------
    n_train = stats.get("train", {}).get("rows", 0)
    n_valid = stats.get("valid", {}).get("rows", 0)
    print(f"\nSweep configs (train={n_train} rows, valid={n_valid} rows)")
    hdr = (f"{'config':<18}{'rank':>5}{'scale':>6}{'α=s·r':>7}{'lr':>9}{'iters':>7}"
           f"{'it/ep':>7}{'epochs':>8}{'val_b':>7}{'LoRA params':>13}{'% of 3.09B':>11}")
    print(hdr + "\n" + "-" * len(hdr))
    for name, c in cfgs.items():
        lp = c.get("lora_parameters", {})
        bs = c.get("batch_size", 4)
        it_ep = n_train // bs
        epochs = c.get("iters", 0) / it_ep if it_ep else 0
        val_b = n_valid // bs if c.get("val_batches") == -1 else min(n_valid // bs, c.get("val_batches"))
        nparams = lora_param_count(skeleton, c.get("num_layers", 16), lp.get("keys", []),
                                   lp.get("rank", 0), rep, name)
        if c.get("num_layers", 0) > n_blocks:
            rep.err(f"{name}: num_layers={c['num_layers']} > model blocks {n_blocks}")
        if abs(epochs - round(epochs)) > 1e-9:
            rep.warn(f"{name}: iters={c.get('iters')} is {epochs:.3f} epochs (not a whole number)")
        print(f"{name:<18}{lp.get('rank', '?'):>5}{lp.get('scale', '?'):>6}"
              f"{lp.get('scale', 0) * lp.get('rank', 0):>7g}{c.get('learning_rate', 0):>9.0e}"
              f"{c.get('iters', '?'):>7}{it_ep:>7}{epochs:>8.2f}{val_b:>7}"
              f"{nparams:>13,}{nparams / 3.09e9:>10.3%}")
    if n_valid % 4:
        print(f"Note: iterate_batches drops the last {n_valid % 4} valid row(s) "
              f"and {n_train % 4} train row(s) per pass (len // batch_size).")

    # ---- gold benchmark -----------------------------------------------------------------
    gold = data_dir / f"{GOLD}.jsonl"
    print(f"\nGold benchmark: {gold.relative_to(ROOT)} "
          + (f"present ({stats[GOLD]['rows']} rows)" if GOLD in stats else "MISSING: run Step 1.4"))

    # ---- optional memory probe ----------------------------------------------------------
    if args.memory_probe and not rep.errors:
        print("\nMemory probe (weights + LoRA + 1 fwd/bwd on the 4 longest train rows, no update)")
        for name, c in cfgs.items():
            loaded, peak = memory_probe(c, stats)
            print(f"  {name:<18} model+LoRA {loaded:5.2f} GB | peak fwd/bwd {peak:5.2f} GB")
        print("  Adam adds 2x the LoRA params in fp32 (<0.1 GB here); budget on 16 GB unified ≈ 10-11 GB.")

    # ---- verdict ------------------------------------------------------------------------
    print()
    for w in rep.warnings:
        print(f"WARN  {w}")
    for e in rep.errors:
        print(f"FAIL  {e}")
    print("RESULT:", "FAIL" if rep.errors else f"PASS ({len(cfgs)} configs, 0 errors, {len(rep.warnings)} warnings)")
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
