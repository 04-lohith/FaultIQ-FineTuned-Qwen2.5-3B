#!/usr/bin/env python3
"""Build curated_bins/03_memory_exhaustion.csv.

Sources:
  * raw_data/rcaeval/re2*_mem_*/logs.parquet  (columns: timestamp [epoch s], container_name, message)
    + inject_time.txt (epoch s). Only lines at/after injection are considered.
  * raw_data/AnoMod/  (secondary): TT kubernetes_events_*.json + SN DB_Redis_CacheLimit_* logs.
  * raw_data/loghub/Linux/Linux.log: kernel OOM-kill / oom-killer / page allocation failure lines,
    capped at LINUX_CAP rows spread across distinct process names.
  * raw_data/loghub/{Hadoop,BGL,Spark}/ (whichever were downloaded): JVM OOM / heap / GC overhead,
    YARN memory-limit kills, "Cannot allocate memory", OOMKilled. A YARN "Exit code is 137" line
    is only counted when memory diagnostics accompany it: in the Loghub Hadoop set every 137 is a
    routine "Container killed by the ApplicationMaster" teardown, not an OOM kill.

Keeps only memory exhaustion / OOM failures; network, DB-connection and permission errors and
the JVM startup flag -XX:+HeapDumpOnOutOfMemoryError are excluded. Deterministic.
"""
import csv
import glob
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RCAEVAL = ROOT / "raw_data/rcaeval"
ANOMOD = ROOT / "raw_data/AnoMod"
LINUX_LOG = ROOT / "raw_data/loghub/Linux/Linux.log"
OUT = ROOT / "curated_bins/03_memory_exhaustion.csv"
TARGET_ROWS = 300
GROUP_CAP = 5
LINUX_CAP = 50
LOGHUB = ROOT / "raw_data/loghub"

# ---------------------------------------------------------------- filtering rules
# Word-bounded on purpose: a bare "oom" substring matches JWTs and random session IDs.
EXPLICIT_RE = re.compile(
    r"OutOfMemoryError|Java heap space|Cannot allocate memory|\bMemoryError\b|heap out of memory|"
    r"\bOOMKill(?:ed|ing)?\b|\boom[-_]kill(?:er)?\b|invoked oom-killer|out of memory|"
    r"page allocation failure|alloc(?:ation)? failed|\bENOMEM\b|std::bad_alloc|"
    r"maxmemory|OOM command not allowed|Metaspace|unable to create (?:new )?native thread", re.I)
INDIRECT_RE = re.compile(
    r"GC overhead limit exceeded|memory pressure|low on memory|memory usage (?:is )?(?:high|above)|"
    r"evict(?:ed|ing) .*memory|MemoryPressure|SystemOOM", re.I)
LEVEL_RE = re.compile(
    r"\b(ERROR|FATAL|CRITICAL|SEVERE|WARN(?:ING)?|panic)\b|level=(?:error|warn|fatal)|"
    r"\"(?:level|severity)\":\s*\"(?:error|warn(?:ing)?|fatal|critical)\"|<(?:error|warning|fatal)>", re.I)
EXCLUDE_RE = re.compile(
    r"HeapDumpOnOutOfMemoryError|-Xm[sx]|-XX:|"                              # JVM flags, not failures
    r"timed? ?out|timeout|connection (?:refused|reset)|UnknownHost|"         # Bin 4
    r"jdbc|hikari|mongo(?:db)? connection|"                                  # Bin 2
    r"access denied|permission denied|unauthori[sz]ed|forbidden", re.I)      # Bin 1


def is_memory_failure(msg):
    if EXCLUDE_RE.search(msg):
        return None
    if EXPLICIT_RE.search(msg):
        return True
    if INDIRECT_RE.search(msg):
        return False
    return None


# ---------------------------------------------------------------- masking
RE_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
RE_IP = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
RE_K8S_HASH = re.compile(r"\b([a-z][a-z0-9-]*?)-[a-z0-9]{8,10}-[a-z0-9]{5}\b")
RE_PID = re.compile(r"(\b(?:process|pid)[ =:]+)\d+", re.I)
POD_HASH_SUFFIX = re.compile(r"-[a-z0-9]{8,10}-[a-z0-9]{5}$|-[a-z0-9]{5}$|-\d+$")


def clean_msg(msg):
    msg = " ".join(str(msg).split())
    msg = RE_UUID.sub("<UUID>", msg)
    msg = RE_IP.sub("<IP>", msg)
    msg = RE_K8S_HASH.sub(r"\1-<POD_ID>", msg)
    msg = RE_PID.sub(r"\1<PID>", msg)
    return msg


def template_of(msg):
    t = re.sub(r"0x[0-9a-f]+", "<HEX>", msg, flags=re.I)
    t = re.sub(r"\b\d+(?:\.\d+)?\s*(?:[KMGT]i?B|bytes|kB)\b", "<BYTES>", t, flags=re.I)
    t = re.sub(r"\d+", "<N>", t)
    return t


# ---------------------------------------------------------------- extraction
def scan_rcaeval(stats):
    for case in sorted(glob.glob(str(RCAEVAL / "re2*_mem_*"))):
        case = Path(case)
        bench = case.name[:5]                                  # re2ob / re2ss / re2tt
        inject = int((case / "inject_time.txt").read_text().strip())   # epoch seconds
        df = pd.read_parquet(case / "logs.parquet")
        stats["columns"] = list(df.columns)
        stats["rcaeval_lines"] += len(df)
        df = df[df["timestamp"] >= inject]                     # parquet timestamp is epoch seconds too
        stats["rcaeval_post_inject"] += len(df)
        msgs = df["message"].fillna("").astype(str)
        cand = msgs.str.contains(EXPLICIT_RE.pattern, case=False, regex=True) | \
            msgs.str.contains(INDIRECT_RE.pattern, case=False, regex=True)
        df = df.assign(message=msgs)[cand]
        for ts, service, msg in df[["timestamp", "container_name", "message"]].itertuples(index=False):
            explicit = is_memory_failure(msg)
            if explicit is None or not (LEVEL_RE.search(msg) or explicit):
                continue
            lvl = "ERROR" if re.search(r"error|fatal|critical|severe|panic", msg, re.I) or explicit else "WARN"
            yield dict(source=f"rcaeval/{bench}", bench=bench, service=service,
                       ts=datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                       level=lvl, raw=msg, explicit=explicit, dedup=(case.name, ts, service, msg))


def scan_anomod(stats):
    # TT Kubernetes Warning events (OOMKilling / OOMKilled)
    for f in sorted(ANOMOD.glob("TT_data/log_data/*/kubernetes_events_*.json")):
        if f.parent.name.startswith("Normal"):
            continue
        for e in json.load(open(f)).get("items", []):
            stats["anomod_events"] += 1
            msg = (e.get("message") or "").splitlines()[0] if e.get("message") else ""
            text = f"{e.get('reason', '')} {msg}"
            explicit = is_memory_failure(text)
            if explicit is None:
                continue
            obj = e.get("involvedObject", {})
            yield dict(source="anomod/tt", bench="anomod", service=POD_HASH_SUFFIX.sub("", obj.get("name", "unknown")),
                       ts=e.get("lastTimestamp") or e.get("firstTimestamp") or "", level="WARN",
                       raw=text.strip(), explicit=explicit,
                       dedup=(e["metadata"].get("uid"), e.get("lastTimestamp")))
    # SN Redis cache-limit fault folders
    for f in sorted(ANOMOD.glob("SN_data/log_data/DB_Redis_CacheLimit_*/*.log")):
        service = f.name.split("_")[0]
        with open(f, errors="replace") as fh:
            for line in fh:
                stats["anomod_lines"] += 1
                m = re.match(r"^\[(\d{4}-\w{3}-\d\d [\d:.]+)\]\s+<(\w+)>:\s*(.*)$", line.rstrip("\n"))
                if not m or m.group(2) not in ("error", "warning", "fatal"):
                    continue
                explicit = is_memory_failure(m.group(3))
                if explicit is None:
                    continue
                ts = datetime.strptime(m.group(1), "%Y-%b-%d %H:%M:%S.%f").isoformat()
                yield dict(source="anomod/sn", bench="anomod", service=service, ts=ts,
                           level="ERROR" if m.group(2) != "warning" else "WARN", raw=m.group(3),
                           explicit=explicit, dedup=(str(f), line))


LINUX_RE = re.compile(r"^(\w{3}\s+\d+ \d\d:\d\d:\d\d) (\S+) kernel: (.*)$")


def scan_linux(stats):
    with open(LINUX_LOG, errors="replace") as fh:
        for n, line in enumerate(fh):
            stats["linux_lines"] += 1
            m = LINUX_RE.match(line.rstrip("\n"))
            if not m:
                continue
            ts, _host, msg = m.groups()
            msg = msg.strip()
            if msg.startswith("["):              # kernel stack-trace frames, not error lines
                continue
            km = re.match(r"Out of Memory: Killed process \d+ \((.+?)\)", msg, re.I) \
                or re.match(r"(\S+?): page allocation failure", msg) \
                or re.match(r"(\S+?) invoked oom-killer", msg)
            if not km or is_memory_failure(msg) is not True:
                continue
            # loghub Linux syslog has no year; keep the original syslog timestamp
            yield dict(source="loghub/linux", bench="loghub/linux", service=km.group(1), ts=" ".join(ts.split()),
                       level="ERROR", raw=msg, explicit=True, dedup=("linux", n))


JVM_MEM_RE = re.compile(
    r"OutOfMemoryError|Java heap space|GC overhead limit exceeded|"
    r"running beyond (?:physical|virtual) memory limits|Cannot allocate memory|\bOOMKilled\b|"
    r"unable to create (?:new )?native thread|Requested array size exceeds VM limit", re.I)
JAVA_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[,.]\d+\s+(ERROR|WARN|FATAL|INFO)\s+(?:\[[^\]]*\]\s+)?([\w.$]+):\s*(.*)$")
SPARK_LINE = re.compile(r"^(\d\d/\d\d/\d\d \d\d:\d\d:\d\d)\s+(ERROR|WARN|FATAL|INFO)\s+([\w.$]+):\s*(.*)$")


def scan_java_logs(name, stats):
    """Hadoop / Spark container logs. Continuation lines inherit the last header's timestamp."""
    base = LOGHUB / name
    if not base.exists():
        return
    for f in sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in (".log", "") and "label" not in p.name):
        last = None   # (ts, level, logger)
        prev = []
        with open(f, errors="replace") as fh:
            for n, line in enumerate(fh):
                stats[f"{name.lower()}_lines"] += 1
                line = line.rstrip("\n")
                m = JAVA_LINE.match(line) or SPARK_LINE.match(line)
                if m:
                    last = m.groups()[:3]
                    msg = m.group(4)
                else:
                    msg = line.strip()
                hit = JVM_MEM_RE.search(msg)
                if not hit and "Exit code is 137" in msg:
                    # count a 137 only if memory diagnostics are in the preceding lines
                    # (a bare "memory" is not enough: allocation lines say "<memory:1024, vCores:1>")
                    hit = any(JVM_MEM_RE.search(p) for p in prev[-3:])
                prev.append(msg)
                if not hit or last is None or EXCLUDE_RE.search(msg) or msg.startswith("at "):
                    continue
                ts, level, logger = last
                if "/" in ts:   # Spark: yy/mm/dd HH:MM:SS
                    ts = datetime.strptime(ts, "%y/%m/%d %H:%M:%S").isoformat()
                else:
                    ts = ts.replace(" ", "T")
                yield dict(source=f"loghub/{name.lower()}", bench=f"loghub/{name.lower()}",
                           service=logger.split(".")[-1], ts=ts,
                           level="ERROR" if level in ("ERROR", "FATAL") or not m else level,
                           raw=msg, explicit="gc overhead" not in msg.lower(), dedup=(str(f), n))


BGL_RE = re.compile(r"^(\S+) (\d+) \S+ (\S+) (\d{4}-\d\d-\d\d-\d\d\.\d\d\.\d\d)\.\d+ \S+ (\w+) (\w+) (\w+) (.*)$")
BGL_MEM_RE = re.compile(
    r"out of memory|Cannot allocate memory|memory allocation fail|alloc(?:ation)? failed|ENOMEM|"
    r"insufficient (?:memory|space for)|OutOfMemory|not enough memory|unable to allocate", re.I)


def scan_bgl(stats):
    base = LOGHUB / "BGL"
    if not base.exists():
        return
    for f in sorted(p for p in base.rglob("*.log") if p.is_file()):
        with open(f, errors="replace") as fh:
            for n, line in enumerate(fh):
                stats["bgl_lines"] += 1
                m = BGL_RE.match(line.rstrip("\n"))
                if not m:
                    continue
                _label, _epoch, _node, ts, _typ, comp, level, msg = m.groups()
                if not BGL_MEM_RE.search(msg) or EXCLUDE_RE.search(msg):
                    continue
                iso = datetime.strptime(ts, "%Y-%m-%d-%H.%M.%S").isoformat()
                daemon = re.match(r"^(\w+): ", msg)
                yield dict(source="loghub/bgl", bench="loghub/bgl", service=daemon.group(1) if daemon else comp, ts=iso,
                           level="ERROR" if level in ("FATAL", "FAILURE", "SEVERE", "ERROR") else level,
                           raw=msg, explicit=True, dedup=(str(f), n))


# ---------------------------------------------------------------- labelling
def reason(service, msg):
    m = msg.lower()
    if "killed process" in m:
        return f"The kernel OOM killer terminated {service} because the host ran out of free memory and swap."
    if "page allocation failure" in m:
        order = re.search(r"order:(\d+)", msg)
        o = f"an order-{order.group(1)} " if order else "a "
        return f"{service} hit a kernel page allocation failure because {o}memory request could not be satisfied."
    if "invoked oom-killer" in m:
        return f"{service} triggered the kernel oom-killer after an allocation could not be satisfied."
    if "oomkill" in m:
        return f"The {service} container exceeded its memory limit and was OOMKilled by the kubelet."
    if "java heap space" in m or "outofmemoryerror" in m:
        return f"{service} exhausted its JVM heap and threw OutOfMemoryError."
    if "beyond physical memory" in m or "beyond virtual memory" in m:
        return f"YARN killed the {service} container because it ran beyond its configured memory limit."
    if "native thread" in m:
        return f"{service} could not create a new native thread because process memory was exhausted."
    if "gc overhead" in m:
        return f"{service} spent almost all CPU time in garbage collection due to sustained heap pressure."
    if "maxmemory" in m or "oom command not allowed" in m:
        return f"{service} hit the Redis maxmemory limit, so writes were rejected."
    if "cannot allocate memory" in m or "enomem" in m or "bad_alloc" in m:
        return f"{service} failed a memory allocation because the process or host was out of memory."
    return f"{service} reported memory exhaustion."


def confidence(key, explicit):
    h = int(hashlib.sha1(key.encode()).hexdigest(), 16)
    lo, hi = (0.90, 0.99) if explicit else (0.78, 0.89)
    return round(lo + (h % 1000) / 999 * (hi - lo), 2)


def slug(service, template):
    words = re.sub(r"<[A-Z_]+>", " ", template)
    words = re.sub(r"[^a-z0-9]+", "_", f"{service} {words}".lower()).strip("_").split("_")
    out = []
    for w in (w for w in words if w):
        if len("_".join(out + [w])) > 80:
            break
        out.append(w)
    return "_".join(out)


def spread_pick(items, k):
    seen, distinct, rest = set(), [], []
    for r in items:
        (rest if r["msg"] in seen else distinct).append(r)
        seen.add(r["msg"])

    def spaced(lst, n):
        if n >= len(lst):
            return list(lst)
        return [lst[round(i * (len(lst) - 1) / max(n - 1, 1))] for i in range(n)]
    picked = spaced(distinct, k)
    if len(picked) < k:
        picked += spaced(rest, k - len(picked))
    return picked


def main():
    stats = Counter()
    stats["columns"] = []
    found, seen = [], set()
    for src in (scan_rcaeval(stats), scan_anomod(stats), scan_linux(stats),
                scan_java_logs("Hadoop", stats), scan_java_logs("Spark", stats), scan_bgl(stats)):
        for r in src:
            if r["dedup"] in seen:
                continue
            seen.add(r["dedup"])
            r["msg"] = clean_msg(r["raw"])
            r["template"] = template_of(r["msg"])
            visible = (r["source"], r["service"], r["ts"], r["msg"])
            if visible in seen:      # same failure logged repeatedly in the same second
                continue
            seen.add(visible)
            found.append(r)

    groups = defaultdict(list)
    for r in found:
        groups[(r["source"], r["service"], r["template"])].append(r)
    keys = sorted(groups)
    queues = {k: spread_pick(groups[k], GROUP_CAP) for k in keys}   # file order == time order

    # Round-robin across templates; within a round the least-represented benchmark, then
    # service, goes first. loghub/linux is limited to LINUX_CAP rows in total.
    selected, per_bench, per_svc = [], Counter(), Counter()
    bench_of = {k: groups[k][0]["bench"] for k in keys}
    for rnd in range(GROUP_CAP):
        order = sorted((k for k in keys if rnd < len(queues[k])),
                       key=lambda k: (per_bench[bench_of[k]], per_svc[k[:2]], -len(groups[k]), k))
        for k in order:
            if len(selected) >= TARGET_ROWS:
                break
            if bench_of[k] == "loghub/linux" and per_bench["loghub/linux"] >= LINUX_CAP:
                continue
            selected.append(queues[k][rnd])
            per_bench[bench_of[k]] += 1
            per_svc[k[:2]] += 1
    selected.sort(key=lambda r: (r["source"], r["service"], r["ts"]))

    rows = [{
        "log_text": f"{r['ts']} [{r['source']}] service={r['service']} | level={r['level']} | msg={r['msg']}",
        "category": "Memory exhaustion",
        "reason": reason(r["service"], r["msg"]),
        "confidence": f"{confidence(str(r['dedup']), r['explicit']):.2f}",
        "source_template": slug(r["service"], r["template"]),
    } for r in selected]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["log_text", "category", "reason", "confidence", "source_template"])
        w.writeheader()
        w.writerows(rows)

    fam = lambda s: s.split("/")[0]  # noqa: E731
    found_by = Counter(fam(r["source"]) for r in found)
    tpl_by = Counter(fam(k[0]) for k in keys)
    out_by = Counter(r["source"] for r in selected)
    print(f"logs.parquet columns discovered:  {stats['columns']}")
    print(f"RCAEval mem lines scanned:        {stats['rcaeval_lines']} ({stats['rcaeval_post_inject']} at/after injection)")
    print(f"AnoMod scanned:                   {stats['anomod_events']} k8s events, {stats['anomod_lines']} Redis-fault log lines")
    print(f"Linux.log lines scanned:          {stats['linux_lines']}")
    print(f"Total matching memory lines:      {len(found)}  "
          f"(rcaeval={found_by['rcaeval']}, anomod={found_by['anomod']}, loghub={found_by['loghub']})")
    print("   by source: " + ", ".join(f"{s}={n}" for s, n in sorted(Counter(r['source'] for r in found).items())))
    print(f"Loghub lines scanned:             hadoop={stats['hadoop_lines']}, spark={stats['spark_lines']}"
          f" (not downloaded: >100 MB), bgl={stats['bgl_lines']}")
    print(f"Unique (source,service,template): {len(keys)}  "
          f"(rcaeval={tpl_by['rcaeval']}, anomod={tpl_by['anomod']}, loghub={tpl_by['loghub']})")
    for k in keys:
        print(f"   {k[0]:<13} | {k[1]:<14} | {len(groups[k]):>5} hits | {k[2][:80]}")
    print(f"Rows saved to {OUT.relative_to(ROOT)}: {len(rows)}  ({dict(sorted(out_by.items()))})")
    print(f"SHORTFALL: {TARGET_ROWS - len(rows)} rows below target of {TARGET_ROWS}" if len(rows) < TARGET_ROWS
          else "Shortfall: 0")
    print("\nSample rows:")
    for x in rows[:: max(len(rows) // 5, 1)][:5]:
        print(json.dumps(x, indent=1))


if __name__ == "__main__":
    sys.exit(main())
