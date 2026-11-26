"""Render train/val loss curves for the sweep as a dependency-free SVG.

    .venv/bin/python scripts/plot_training_curves.py   # -> reports/assets/loss_curves.svg

Reads experiments/<run>/metrics.json (train_history every 25 iters, val_history every 50 iters).
Log-scale y axis; the best validation checkpoint of each run is marked with a ring.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = [("run1_r16_lr1e4", "#2a78d6", "run1 · r16 · lr 1e-4"),
        ("run2_r8_lr2e4", "#d6452a", "run2 · r8 · lr 2e-4 (deployed)"),
        ("run3_r32_lr5e5", "#1e9e5a", "run3 · r32 · lr 5e-5")]
W, H = 1000, 400
PANEL_W, PANEL_H, TOP, LEFT, GAP = 400, 270, 60, 70, 110
Y_MIN, Y_MAX = 0.05, 4.0
X_MAX = 750


def sx(x, x0):
    return x0 + x / X_MAX * PANEL_W


def sy(y):
    t = (math.log10(max(y, Y_MIN)) - math.log10(Y_MIN)) / (math.log10(Y_MAX) - math.log10(Y_MIN))
    return TOP + PANEL_H - t * PANEL_H


def panel(x0, title, series_key, value_key, data):
    out = [f'<text x="{x0 + PANEL_W / 2}" y="{TOP - 18}" class="t" text-anchor="middle">{title}</text>',
           f'<rect x="{x0}" y="{TOP}" width="{PANEL_W}" height="{PANEL_H}" class="frame"/>']
    for v in (0.05, 0.1, 0.2, 0.5, 1, 2, 4):
        y = sy(v)
        out.append(f'<line x1="{x0}" x2="{x0 + PANEL_W}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{x0 - 8}" y="{y + 4:.1f}" class="a" text-anchor="end">{v:g}</text>')
    for v in range(0, X_MAX + 1, 150):
        out.append(f'<text x="{sx(v, x0):.1f}" y="{TOP + PANEL_H + 18}" class="a" text-anchor="middle">{v}</text>')
    out.append(f'<text x="{x0 + PANEL_W / 2}" y="{TOP + PANEL_H + 40}" class="a" text-anchor="middle">iteration</text>')
    for run, color, _ in RUNS:
        pts = [(p["iter"], p[value_key]) for p in data[run][series_key]]
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x, x0):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        if series_key == "val_history":
            b = data[run]["best_iter"]
            by = next(y for x, y in pts if x == b)
            out.append(f'<circle cx="{sx(b, x0):.1f}" cy="{sy(by):.1f}" r="6" fill="none" stroke="{color}" stroke-width="2"/>')
    return out


def main() -> None:
    data = {r: json.loads((ROOT / "experiments" / r / "metrics.json").read_text()) for r, _, _ in RUNS}
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif">',
           '<style>.t{font-size:15px;font-weight:600;fill:#222}.a{font-size:11px;fill:#555}'
           '.frame{fill:none;stroke:#bbb}.grid{stroke:#e6e6e6}.l{font-size:12px;fill:#222}</style>',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    svg += panel(LEFT, "Training loss (log scale)", "train_history", "train_loss", data)
    svg += panel(LEFT + PANEL_W + GAP, "Validation loss (log scale, ○ = best checkpoint)", "val_history", "val_loss", data)
    lx = LEFT
    for _, color, label in RUNS:
        svg.append(f'<line x1="{lx}" x2="{lx + 22}" y1="{H - 14}" y2="{H - 14}" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<text x="{lx + 28}" y="{H - 10}" class="l">{label}</text>')
        lx += 290
    svg.append("</svg>")
    out = ROOT / "reports" / "assets" / "loss_curves.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(svg) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
