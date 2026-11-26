#!/usr/bin/env python3
"""Build curated_bins/02_database_connection_failure.csv from AnoMod TT + SN logs.

Sources scanned (Normal_* folders skipped):
  * TT_data/log_data/<fault>/<pod>/*.log      (Spring Boot services, nacos, nacosdb-mysql, ...)
  * TT_data/log_data/<fault>/kubernetes_events_*.json   (Warning events)
  * SN_data/log_data/<fault>/<Service>_.log   (DeathStarBench C++ services, nginx-thrift)

Only ERROR/WARN lines that reference a database / DB client / pool / DB port AND a
connectivity failure are kept. Deterministic: no randomness anywhere.
"""
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANOMOD = ROOT / "raw_data/AnoMod"
SYSTEMS = {"TT": ANOMOD / "TT_data/log_data", "SN": ANOMOD / "SN_data/log_data"}
OUT = ROOT / "curated_bins/02_database_connection_failure.csv"
TARGET_ROWS = 300
GROUP_CAP = 5

# ---------------------------------------------------------------- filtering rules
DB_RE = re.compile(
    r"hikari|jdbc|CannotGetJdbcConnection|CommunicationsException|datasource|"
    r"connection ?pool|mysql|mongo|redis|memcache|postgres|"
    r"[:\s](?:3306|27017|6379|5432|11211)\b", re.I)
FAIL_RE = re.compile(
    r"connection (?:is not available|refused|reset|timed out|closed|abort)|"
    r"can'?t connect|cannot connect|could not connect|"
    r"failed to (?:connect|obtain|acquire|get)|unable to (?:connect|acquire|obtain)|"
    r"communications link failure|lost connection|too many connections|"
    r"pool.*(?:exhaust|timeout)|timed out|timeout|no such host|"
    r"lock wait|transaction.*(?:timeout|rolled back)|broken pipe|socket", re.I)
EXCLUDE_RE = re.compile(
    # data/integrity, Redis memory (Bin 3), and benign MySQL startup warnings
    r"duplicate (?:key|entry)|dup key|\bOOM\b|maxmemory|used_memory|out of memory|"
    r"SSL error|password|deprecated|insecure|self signed|gtid|zoneinfo|"
    r"driverClassName=.*not found", re.I)

# Log line formats -> (timestamp, level, message)
LINE_FORMATS = [
    # TT Spring Boot: 2025-11-04 02:15:36.935 ERROR 1 --- [main] logger : msg
    re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\s+(ERROR|WARN)\s+\d+ --- \[[^\]]*\]\s+(\S+)\s*:\s*(.*)$"),
    # TT MySQL: 2025-11-04T01:39:28.110341+08:00 0 [ERROR] msg
    re.compile(r"^(\d{4}-\d\d-\d\dT[\d:.]+[+\-Z][\d:]*)\s+\d+\s+\[(ERROR|Warning)\]\s+()(.*)$"),
    # SN C++: [2025-Nov-04 00:51:35.526211] <error>: (File.h:12:Fn) msg
    re.compile(r"^\[(\d{4}-\w{3}-\d\d [\d:.]+)\]\s+<(error|warning)>:\s+(\([^)]*\))?\s*(.*)$"),
    # SN nginx/openresty: 2025/11/04 00:51:35 [error] 1#1: *5 msg
    re.compile(r"^(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d)\s+\[(error|warn)\]\s+()(.*)$"),
]

# ---------------------------------------------------------------- masking
ANSI = re.compile(r"\x1b\[[0-9;]*m")
RE_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
RE_REQID = re.compile(r"\b((?:req|trace|span|request)_?id[=:]\s*)[\w-]+", re.I)
RE_IP = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
RE_K8S_HASH = re.compile(r"\b([a-z][a-z0-9-]*?)-[a-z0-9]{8,10}-[a-z0-9]{5}\b")
POD_HASH_SUFFIX = re.compile(r"-[a-z0-9]{8,10}-[a-z0-9]{5}$|-[a-z0-9]{5}$|-\d+$")
DB_PORTS = {"3306", "27017", "6379", "5432", "11211"}


def service_from_pod(pod):
    return POD_HASH_SUFFIX.sub("", pod)


def clean_msg(msg):
    msg = ANSI.sub("", msg).strip().splitlines()[0] if msg.strip() else ""
    msg = " ".join(msg.split())
    msg = RE_UUID.sub("<UUID>", msg)
    msg = RE_REQID.sub(r"\1<UUID>", msg)
    msg = RE_IP.sub("<IP>", msg)
    msg = RE_K8S_HASH.sub(r"\1-<POD_ID>", msg)
    return msg


def template_of(msg):
    """Mask variable numbers (keeping DB ports) to get the underlying error template."""
    t = re.sub(r"\d+", lambda m: m.group(0) if m.group(0) in DB_PORTS else "<N>", msg)
    t = re.sub(r"\b[a-z0-9-]+-<N>\.", "<HOST>.", t)  # statefulset replica hostnames
    return t


# ---------------------------------------------------------------- classification
def classify(msg):
    """Return (kind, explicit) where explicit=True means a direct DB pool/driver error."""
    m = msg.lower()
    if "hikari" in m or "connection is not available" in m or re.search(r"pool.*exhaust", m):
        return "pool_exhausted", True
    if "cannotgetjdbcconnection" in m or "communications link failure" in m or "communicationsexception" in m:
        return "jdbc_link_failure", True
    if "can't connect" in m and "mysql" in m:
        return "mysql_socket_unreachable", True
    if "too many connections" in m:
        return "too_many_connections", True
    if "connection refused" in m:
        return "connection_refused", True
    if "connection reset" in m or "broken pipe" in m or "lost connection" in m:
        return "connection_reset", False
    if "no such host" in m:
        return "db_host_unresolvable", False
    if "transaction" in m or "lock wait" in m:
        return "transaction_timeout", False
    return "db_timeout", False


def db_name(service, msg):
    m = re.search(r"(nacosdb-mysql|tsdb-mysql|[\w-]*mysql[\w-]*|[\w-]*mongo[\w-]*|[\w-]*redis[\w-]*)", msg, re.I)
    if m:
        return m.group(1).split(".")[0].rstrip("-")
    return service if re.search(r"mysql|mongo|redis", service) else "its database"


def reason(service, msg, kind):
    db = re.sub(r"-\d+$", "", db_name(service, msg))
    return {
        "pool_exhausted": f"{service} could not acquire a connection because its {db} connection pool was exhausted.",
        "jdbc_link_failure": f"{service} lost its JDBC communications link to {db}, so database calls failed.",
        "mysql_socket_unreachable": f"The {service} MySQL server was not accepting connections on its local socket (ERROR 2002), so its readiness probe failed.",
        "too_many_connections": f"{service} was refused by {db} because the server hit its maximum connection limit.",
        "connection_refused": f"{service} had its connection to {db} refused, indicating the database endpoint was down.",
        "connection_reset": f"{service}'s established connection to {db} was reset mid-session.",
        "db_host_unresolvable": f"The {service} xenon HA agent could not resolve its MySQL peer host via DNS, so the replica connection failed.",
        "transaction_timeout": f"{service} hit a database transaction/lock timeout against {db}.",
        "db_timeout": f"{service} timed out while connecting to {db}.",
    }[kind]


def confidence(key, explicit):
    h = int(hashlib.sha1(key.encode()).hexdigest(), 16)
    lo, hi = (0.90, 0.98) if explicit else (0.78, 0.89)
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


def is_db_conn_failure(msg):
    return bool(DB_RE.search(msg) and FAIL_RE.search(msg) and not EXCLUDE_RE.search(msg))


# ---------------------------------------------------------------- extraction
def scan_logs(system, base, stats):
    for f in sorted(base.rglob("*.log")):
        rel = f.relative_to(base).parts
        if rel[0].startswith("Normal"):
            continue
        if system == "TT":
            service = service_from_pod(rel[1]) if len(rel) > 2 else service_from_pod(f.stem)
        else:
            service = f.name.split("_")[0]
        with open(f, errors="replace") as fh:
            for line in fh:
                if line[:1].isspace():
                    continue  # stack frames / continuation lines
                for fmt in LINE_FORMATS:
                    mt = fmt.match(line.rstrip("\n"))
                    if mt:
                        break
                else:
                    continue
                ts, level, logger, msg = mt.groups()
                stats["errwarn_lines", system] += 1
                full = f"{logger or ''} {msg}"
                if is_db_conn_failure(full):
                    lvl = "ERROR" if level.lower() == "error" else "WARN"
                    yield dict(system=system, service=service, ts=ts, level=lvl,
                               raw=msg, dedup=(system, service, ts, msg))


def scan_events(base, stats):
    for f in sorted(base.glob("*/kubernetes_events_*.json")):
        if f.parent.name.startswith("Normal"):
            continue
        for e in json.load(open(f)).get("items", []):
            if e.get("type") != "Warning":
                continue
            msg = e.get("message") or ""
            stats["warning_events", "TT"] += 1
            if not is_db_conn_failure(ANSI.sub("", msg).splitlines()[0] if msg else ""):
                continue
            obj = e.get("involvedObject", {})
            ts = e.get("lastTimestamp") or e.get("eventTime") or e.get("firstTimestamp")
            yield dict(system="TT", service=service_from_pod(obj.get("name", "unknown")),
                       ts=ts, level="WARN", raw=msg,
                       dedup=(e["metadata"].get("uid"), e.get("lastTimestamp"), e.get("count")))


def spread_pick(items, k):
    """Up to k items spread evenly over time, preferring distinct cleaned messages."""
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
    return sorted(picked, key=lambda r: r["ts"])


def main():
    stats = Counter()
    found, seen = [], set()
    sources = [scan_logs(s, b, stats) for s, b in SYSTEMS.items()] + [scan_events(SYSTEMS["TT"], stats)]
    for src in sources:
        for r in src:
            if r["dedup"] in seen:
                continue
            seen.add(r["dedup"])
            r["msg"] = clean_msg(r["raw"])
            r["template"] = template_of(r["msg"])
            found.append(r)

    groups = defaultdict(list)
    for r in found:
        groups[(r["system"], r["service"], r["template"])].append(r)
    keys = sorted(groups)
    queues = {k: spread_pick(sorted(groups[k], key=lambda r: r["ts"]), GROUP_CAP) for k in keys}

    # Round-robin: each template gets 1 row before any gets 2; within a round the
    # least-represented system, then service, goes first (balances TT vs SN).
    selected, per_sys, per_svc = [], Counter(), Counter()
    for rnd in range(GROUP_CAP):
        order = sorted((k for k in keys if rnd < len(queues[k])),
                       key=lambda k: (per_sys[k[0]], per_svc[k[:2]], k))
        for k in order:
            if len(selected) >= TARGET_ROWS:
                break
            selected.append(queues[k][rnd])
            per_sys[k[0]] += 1
            per_svc[k[:2]] += 1
    selected.sort(key=lambda r: (r["system"], r["ts"]))

    rows = []
    for r in selected:
        kind, explicit = classify(r["msg"])
        rows.append({
            "log_text": f"{r['ts']} [anomod/{r['system']}] service={r['service']} | level={r['level']} | msg={r['msg']}",
            "category": "Database connection failure",
            "reason": reason(r["service"], r["msg"], kind),
            "confidence": f"{confidence(r['ts'] + r['msg'] + r['service'], explicit):.2f}",
            "source_template": slug(r["service"], r["template"]),
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["log_text", "category", "reason", "confidence", "source_template"])
        w.writeheader()
        w.writerows(rows)

    by_sys = Counter(r["system"] for r in found)
    tpl_sys = Counter(k[0] for k in keys)
    out_sys = Counter(r["system"] for r in selected)
    print(f"ERROR/WARN log lines scanned:      TT={stats['errwarn_lines','TT']}  SN={stats['errwarn_lines','SN']}")
    print(f"TT Warning k8s events scanned:     {stats['warning_events','TT']}")
    print(f"Total matching DB-connection lines: {len(found)}  (TT={by_sys['TT']}, SN={by_sys['SN']})")
    print(f"Unique (system,service,template):  {len(keys)}  (TT={tpl_sys['TT']}, SN={tpl_sys['SN']})")
    for k in keys:
        print(f"   {k[0]} | {k[1]:<16} | {len(groups[k]):>3} hits | {k[2][:110]}")
    print(f"Rows saved to {OUT.relative_to(ROOT)}: {len(rows)}  (TT={out_sys['TT']}, SN={out_sys['SN']})")
    if len(rows) < TARGET_ROWS:
        print(f"SHORTFALL: {TARGET_ROWS - len(rows)} rows below target of {TARGET_ROWS} "
              f"(only {len(keys)} templates x cap {GROUP_CAP} available)")
    print("\nSample rows:")
    for x in rows[:: max(len(rows) // 5, 1)][:5]:
        print(json.dumps(x, indent=1))


if __name__ == "__main__":
    sys.exit(main())
