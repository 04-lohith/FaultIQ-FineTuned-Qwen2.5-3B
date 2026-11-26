"""Child-process entry point used by scripts/train_lora.py. Runs the stock `mlx_lm.lora` CLI.

    python scripts/mlx_lora_shim.py --config configs/run1.yaml [any mlx_lm.lora flag ...]

This behaves exactly like `mlx_lm.lora --config ...` (same argparse parser, same YAML merge,
same CONFIG_DEFAULTS, same training loop), with one difference. mlx-lm 0.32.2's console UI
only prints iter / train_loss / tok/s / tokens, while its TrainingCallback receives the full
metrics dict (learning rate, it/s, peak memory, ...). So this shim swaps mlx-lm's
reporting-callback factory for one that writes each callback payload to stdout as a single
tagged JSON line:

    @@FAULTIQ {"event": "train", "iteration": 25, "train_loss": 1.23, ...}

The parent parses these lines and passes everything else through as normal console output.
Because the factory is replaced, mlx-lm's own --report-to wandb/swanlab can never also start
a run, so duplicate W&B runs are impossible.

FAULTIQ_SHIM_PROBE=1 parses and merges the arguments exactly like mlx_lm.lora.main(),
prints the effective config as one `@@FAULTIQ {"event": "probe", ...}` line and exits
without loading the model. train_lora.py --dry-run uses it for its CLI-compatibility check.
"""

from __future__ import annotations

import json
import os
import sys
import time

import mlx.core as mx
import mlx_lm.lora as mlx_lora
from mlx_lm.tuner.callbacks import TrainingCallback

TAG = "@@FAULTIQ "


def emit(event: str, **payload) -> None:
    payload = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in payload.items()}
    sys.stdout.write(TAG + json.dumps({"event": event, "t": time.time(), **payload}) + "\n")
    sys.stdout.flush()


class JsonLineCallback(TrainingCallback):
    def on_train_loss_report(self, train_info: dict):
        emit("train", **train_info)

    def on_val_loss_report(self, val_info: dict):
        # mlx-lm runs validation at the top of loop iteration `it`, before that iteration's
        # update, and passes iteration=it-1 (updates completed). The console prints `it`.
        # We forward both values; the parent logs at console_iter so W&B lines up with the
        # console and the NNNNNNN_adapters.safetensors checkpoint names.
        emit(
            "val",
            console_iter=val_info["iteration"] + 1,
            peak_memory=mx.get_peak_memory() / 1e9,
            **val_info,
        )


def probe() -> int:
    """Replicates mlx_lm.lora.main()'s argument resolution without running anything."""
    import yaml

    args = vars(mlx_lora.build_parser().parse_args())
    if args.get("config"):
        with open(args["config"]) as f:
            cfg = yaml.load(f, mlx_lora.yaml_loader) or {}
        for k, v in cfg.items():
            if args.get(k) is None:
                args[k] = v
    for k, v in mlx_lora.CONFIG_DEFAULTS.items():
        if args.get(k) is None:
            args[k] = v
    emit("probe", effective_args=args)
    return 0


def main() -> int:
    if os.environ.get("FAULTIQ_SHIM_PROBE") == "1":
        return probe()
    mlx_lora.get_reporting_callbacks = lambda *a, **k: JsonLineCallback()
    emit("start", pid=os.getpid(), argv=sys.argv[1:])
    mlx_lora.main()
    emit("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
