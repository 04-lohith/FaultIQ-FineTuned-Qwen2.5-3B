#!/usr/bin/env python3
"""Build mlx-lm chat-format splits (train/valid/test.jsonl) from curated_bins/.

Leakage rules:
  * synthetic rows (curated_bins/provenance/synthetic_rows.csv) go to train only;
  * real rows are split by whole (category, source_template) groups, so no template spans splits;
  * valid/test are real-only. Deterministic: seed 42.
"""
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINS = ROOT / "curated_bins"
PROVENANCE = BINS / "provenance" / "synthetic_rows.csv"
OUT = ROOT / "mlx_data"
SEED = 42
TEST_PER_CAT, VALID_PER_CAT = 15, 10
CATEGORIES = ["Authentication failure", "Database connection failure", "Memory exhaustion",
              "Network timeout", "Configuration error"]
SYSTEM = ("You are FaultIQ, a cloud infrastructure log triage classifier. Classify the input log into "
          "exactly one category from: " + json.dumps(CATEGORIES) + ". Respond with valid JSON containing "
          "keys: \"category\", \"reason\", and \"confidence\".")
KEYS = {"category", "reason", "confidence"}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def take_groups(groups, target):
    """Greedily take whole groups (in their shuffled order) up to `target` rows without overshooting.

    If nothing fits exactly, fall back to the smallest remaining group so the split is never empty.
    """
    taken, n = [], 0
    for g in groups:
        if n + len(g[1]) <= target:
            taken.append(g)
            n += len(g[1])
        if n == target:
            break
    if not taken and groups:
        taken.append(min(groups, key=lambda g: len(g[1])))
    return taken


def record(r):
    answer = {"category": r["category"], "reason": r["reason"], "confidence": float(r["confidence"])}
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": r["log_text"]},
        {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
    ]}


def main():
    synthetic = {r["log_text"] for r in read_csv(PROVENANCE)}
    rows = [r for f in sorted(BINS.glob("*.csv")) for r in read_csv(f)]
    assert len(rows) == len({r["log_text"] for r in rows}), "duplicate log_text in curated_bins"
    assert {r["category"] for r in rows} == set(CATEGORIES), "unexpected category labels"
    real = [r for r in rows if r["log_text"] not in synthetic]
    synth = [r for r in rows if r["log_text"] in synthetic]
    assert len(synth) == len(synthetic), "provenance lists rows that are missing from curated_bins"

    rng = random.Random(SEED)
    splits = {"train": list(synth), "valid": [], "test": []}
    for cat in CATEGORIES:
        by_tpl = defaultdict(list)
        for r in real:
            if r["category"] == cat:
                by_tpl[r["source_template"]].append(r)
        groups = sorted(by_tpl.items())          # sort first so the shuffle is reproducible
        rng.shuffle(groups)
        test = take_groups(groups, TEST_PER_CAT)
        rest = [g for g in groups if g not in test]
        valid = take_groups(rest, VALID_PER_CAT)
        train = [g for g in rest if g not in valid]
        for name, gs in (("test", test), ("valid", valid), ("train", train)):
            splits[name] += [r for _, grp in gs for r in grp]

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rs in splits.items():
        random.Random(f"{SEED}-{name}").shuffle(rs)
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(record(r), ensure_ascii=False) + "\n")

    # ------------------------------------------------ verification (re-read files from disk)
    parsed = {}
    for name in splits:
        recs = []
        with open(OUT / f"{name}.jsonl", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                obj = json.loads(line)                                   # raises on bad JSON
                msgs = obj["messages"]
                assert [m["role"] for m in msgs] == ["system", "user", "assistant"], f"{name}:{i} roles"
                ans = json.loads(msgs[2]["content"])
                assert set(ans) == KEYS, f"{name}:{i} assistant keys {set(ans)}"
                assert ans["category"] in CATEGORIES and isinstance(ans["confidence"], float)
                recs.append((msgs[1]["content"], ans))
        parsed[name] = recs
        assert len(recs) == len(splits[name])
    tpl_of = {r["log_text"]: (r["category"], r["source_template"]) for r in rows}
    texts = {n: {t for t, _ in recs} for n, recs in parsed.items()}
    groups = {n: {tpl_of[t] for t in ts} for n, ts in texts.items()}
    for held in ("valid", "test"):
        assert not texts[held] & synthetic, f"synthetic rows leaked into {held}"
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        assert not texts[a] & texts[b], f"log_text overlap {a}/{b}"
        assert not groups[a] & groups[b], f"(category, source_template) overlap {a}/{b}"
    assert sum(len(v) for v in parsed.values()) == len(rows)

    # ------------------------------------------------ summary
    counts = {n: Counter(a["category"] for _, a in recs) for n, recs in parsed.items()}
    syn_train = Counter(r["category"] for r in synth)
    print("All checks passed: valid JSON lines + assistant JSON with exact keys, 0 synthetic rows in "
          "valid/test, 0 log_text and 0 (category, source_template) overlap across splits.\n")
    print(f"{'category':<30} {'train':>6} {'(synth)':>8} {'valid':>6} {'test':>6} {'total':>6}")
    print("-" * 66)
    for c in CATEGORIES:
        t, v, s = counts["train"][c], counts["valid"][c], counts["test"][c]
        print(f"{c:<30} {t:>6} {syn_train[c]:>8} {v:>6} {s:>6} {t + v + s:>6}")
    print("-" * 66)
    tot = {n: len(r) for n, r in parsed.items()}
    print(f"{'TOTAL':<30} {tot['train']:>6} {len(synth):>8} {tot['valid']:>6} {tot['test']:>6} {sum(tot.values()):>6}")
    print(f"\nHeld-out templates: valid={len(groups['valid'])}, test={len(groups['test'])}")
    print("\nSample test records:")
    with open(OUT / "test.jsonl", encoding="utf-8") as f:
        lines = f.readlines()
    for line in (lines[0], lines[len(lines) // 2]):
        print(json.dumps(json.loads(line), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
