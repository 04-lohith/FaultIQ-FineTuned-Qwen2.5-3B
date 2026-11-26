"""Shared helpers for the curated-bin top-up scripts (masking, templating, sampling, appending).

The top-up is idempotent: rows whose log_text already exists in the CSV are never re-added, and
the per-template cap counts rows already in the file, so re-running adds nothing new.
"""
import csv
import glob
import hashlib
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["log_text", "category", "reason", "confidence", "source_template"]

RE_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
RE_LONGHEX = re.compile(r"\b[0-9a-f]{16,}\b", re.I)           # trace/span ids
RE_IP = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
RE_K8S_HASH = re.compile(r"\b([a-z][a-z0-9-]*?)-[a-z0-9]{8,10}-[a-z0-9]{5}\b")
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
LEVEL_TOKEN = re.compile(r"\b(ERROR|FATAL|SEVERE|CRITICAL|WARN(?:ING)?|INFO|DEBUG)\b")


def mask(msg):
    msg = " ".join(str(msg).split())
    msg = RE_UUID.sub("<UUID>", msg)
    msg = RE_EMAIL.sub("<EMAIL>", msg)
    msg = RE_IP.sub("<IP>", msg)
    msg = RE_K8S_HASH.sub(r"\1-<POD_ID>", msg)
    msg = RE_LONGHEX.sub("<UUID>", msg)
    return msg


def template_of(msg):
    t = re.sub(r"0x[0-9a-f]+", "<HEX>", msg, flags=re.I)
    t = re.sub(r"\d+", "<N>", t)
    return t


def slug(service, template, max_len=80):
    words = re.sub(r"<[A-Z_]+>", " ", template)
    words = re.sub(r"\[[^\]]*\]", " ", words)                  # [thread] / [trace,ids]
    words = re.sub(r"[^a-z0-9]+", "_", f"{service} {words}".lower()).strip("_").split("_")
    out = []
    for w in (w for w in words if w):
        if len("_".join(out + [w])) > max_len:
            break
        out.append(w)
    return "_".join(out)


def confidence(key, explicit, explicit_band, indirect_band):
    h = int(hashlib.sha1(str(key).encode()).hexdigest(), 16)
    lo, hi = explicit_band if explicit else indirect_band
    return f"{lo + (h % 1000) / 999 * (hi - lo):.2f}"


def epoch_iso(ts):
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def level_of(line, default="ERROR"):
    m = LEVEL_TOKEN.search(line[:120])
    if not m:
        return default
    lv = m.group(1).upper()
    return {"WARNING": "WARN", "SEVERE": "ERROR", "CRITICAL": "ERROR", "FATAL": "ERROR"}.get(lv, lv)


def strip_app_prefix(line):
    """Drop Spring-style '2024-01-18 19:48:38.640  WARN [svc,trace,span,false] 7 --- [thread] logger :'."""
    m = re.match(r"^\d{4}-\d\d-\d\d[ T][\d:.]+Z?\s+(?:ERROR|WARN|INFO|DEBUG)\s+(?:\[[^\]]*\]\s+)?\d+\s+---\s+\[[^\]]*\]\s+(\S+)\s*:\s*(.*)$", line)
    return f"{m.group(1)} : {m.group(2)}" if m else line


def iter_rcaeval(case_glob, prefilter, post_only=True, stats=None):
    """Yield (case, bench, ts, service, first_line) for parquet log rows matching `prefilter`."""
    for case in sorted(glob.glob(str(ROOT / "raw_data/rcaeval" / case_glob))):
        case = Path(case)
        if not (case / "logs.parquet").exists():
            continue
        inject = int((case / "inject_time.txt").read_text().strip())
        df = pd.read_parquet(case / "logs.parquet")
        if stats is not None:
            stats["rcaeval_lines"] += len(df)
        if post_only:
            df = df[df["timestamp"] >= inject]
        first = df["message"].fillna("").astype(str).str.split("\n").str[0]
        sel = first.str.contains(prefilter.pattern, flags=prefilter.flags, regex=True)
        for ts, svc, line in zip(df["timestamp"][sel], df["container_name"][sel], first[sel]):
            yield case.name, case.name[:5], int(ts), str(svc), line


def spread_pick(items, k):
    seen, distinct, rest = set(), [], []
    for r in items:
        (rest if r["row"]["log_text"] in seen else distinct).append(r)
        seen.add(r["row"]["log_text"])

    def spaced(lst, n):
        if n >= len(lst):
            return list(lst)
        return [lst[round(i * (len(lst) - 1) / max(n - 1, 1))] for i in range(n)]
    picked = spaced(distinct, k)
    if len(picked) < k:
        picked += spaced(rest, k - len(picked))
    return picked


def read_rows(path):
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def append_topup(path, candidates, target=300, cap=5, bench_caps=None):
    """Append candidates (dicts with keys bench, group, ts, row) round-robin until `target` rows.

    group = (source, service, template). The cap counts rows already present per source_template.
    Within each round the least-represented bench goes first, then the largest group.
    """
    existing = read_rows(path)
    have_text = {r["log_text"] for r in existing}
    have_slug = Counter(r["source_template"] for r in existing)
    groups = defaultdict(list)
    for c in candidates:
        if c["row"]["log_text"] in have_text:   # already in file, or identical same-second event
            continue
        have_text.add(c["row"]["log_text"])
        groups[c["group"]].append(c)
    keys = sorted(groups)
    queues = {}
    for k in keys:
        items = sorted(groups[k], key=lambda c: c["ts"])
        room = cap - have_slug[items[0]["row"]["source_template"]]
        queues[k] = spread_pick(items, room) if room > 0 else []
    added, per_bench, per_slug = [], Counter(), Counter()
    bench_caps = bench_caps or {}
    for rnd in range(cap):
        order = sorted((k for k in keys if rnd < len(queues[k])),
                       key=lambda k: (per_bench[groups[k][0]["bench"]], -len(groups[k]), k))
        for k in order:
            if len(existing) + len(added) >= target:
                break
            c = queues[k][rnd]
            b = c["bench"]
            if b in bench_caps and per_bench[b] >= bench_caps[b]:
                continue
            if have_slug[c["row"]["source_template"]] + per_slug[c["row"]["source_template"]] >= cap:
                continue
            added.append(c)
            per_bench[b] += 1
            per_slug[c["row"]["source_template"]] += 1
    added.sort(key=lambda c: (c["bench"], c["ts"]))
    write_rows(path, existing + [c["row"] for c in added])
    return {
        "existing": len(existing), "added": len(added), "total": len(existing) + len(added),
        "candidate_lines": len(candidates), "candidate_groups": len(keys),
        "added_by_bench": dict(sorted(per_bench.items())),
        "samples": [c["row"] for c in added[:: max(len(added) // 5, 1)][:5]],
    }


def audit(path, target=300):
    rows = read_rows(path)
    return len(rows), len({r["source_template"] for r in rows}), max(target - len(rows), 0)
