#!/usr/bin/env python3
"""Print row count, unique source_template count and shortfall for every curated bin."""
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = 300


def main():
    files = sorted((ROOT / "curated_bins").glob("*.csv"))
    print(f"{'file':<38} {'rows':>5} {'templates':>10} {'shortfall':>10}  sources")
    print("-" * 100)
    total = 0
    for f in files:
        with open(f, newline="") as fh:
            rows = list(csv.DictReader(fh))
        srcs = Counter(r["log_text"].split("[", 1)[1].split("]", 1)[0] for r in rows if "[" in r["log_text"])
        src_txt = ", ".join(f"{s}={n}" for s, n in sorted(srcs.items()))
        n_tpl = len({r["source_template"] for r in rows})
        total += len(rows)
        print(f"{f.name:<38} {len(rows):>5} {n_tpl:>10} {max(TARGET - len(rows), 0):>10}  {src_txt}")
    print("-" * 100)
    print(f"{'TOTAL':<38} {total:>5} {'':>10} {max(TARGET * len(files) - total, 0):>10}")


if __name__ == "__main__":
    sys.exit(main())
