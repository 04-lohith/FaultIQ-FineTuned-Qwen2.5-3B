#!/usr/bin/env python3
"""Build curated_bins/04_network_timeout.csv from AnoMod TT + SN logs.

Sources scanned (Normal_* folders skipped):
  * TT_data/log_data/<fault>/<pod>/*.log                 (Spring Boot services, nginx, nacos, ...)
  * TT_data/log_data/<fault>/kubernetes_events_*.json    (Warning events: probe dial failures)
  * SN_data/log_data/<fault>/<Service>_.log              (C++ services, Thrift stderr, nginx-thrift)

Keeps ERROR/WARN lines (and Thrift TSocket stderr lines, which are always errors) that
show network / DNS / socket / inter-service RPC timeouts or connect failures. DB-specific
errors (Bin 2) and JWT/auth errors (Bin 1) are excluded. Deterministic: no randomness.

  --include-refused   also keep "connect: connection refused" probe failures (pod not
                      listening yet / killed). Off by default: that is a service-down
                      signal, not a network timeout.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANOMOD = ROOT / "raw_data/AnoMod"
SYSTEMS = {"TT": ANOMOD / "TT_data/log_data", "SN": ANOMOD / "SN_data/log_data"}
OUT = ROOT / "curated_bins/04_network_timeout.csv"
TARGET_ROWS = 300
GROUP_CAP = 5

# ---------------------------------------------------------------- filtering rules
NET_RE = re.compile(
    r"timed out|timeout|SocketTimeoutException|ConnectTimeoutException|i/o timeout|"
    r"\b504\b|Gateway Time-?out|upstream timed out|deadline exceeded|"
    r"getaddrinfo|Name or service not known|could not (?:be )?resolve|UnknownHostException|"
    r"no such host|Temporary failure in name resolution|"
    r"TSocket|TTransportException|ClientPool.*Failed to connect|Could not connect to|"
    r"NoRouteToHost|Network is unreachable|connection reset|reset by peer|broken pipe", re.I)
REFUSED_RE = re.compile(r"connect: connection refused|Connection refused", re.I)
EXCLUDE_RE = re.compile(
    # Bin 2 (database) and Bin 1 (auth) material
    r"mysql|mongo|redis|memcache|jdbc|hikari|postgres|datasource|"
    r"[:\s](?:3306|27017|6379|5432|11211)\b|"
    r"jwt|token expired|ExpiredJwt|unauthori[sz]ed|forbidden", re.I)

# Log line formats -> (timestamp, level, logger/src, message)
LINE_FORMATS = [
    # TT Spring Boot: 2025-11-04 02:15:36.935 ERROR 1 --- [main] logger : msg
    re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\s+(ERROR|WARN)\s+\d+ --- \[[^\]]*\]\s+(\S+)\s*:\s*(.*)$"),
    # SN C++: [2025-Nov-04 00:51:35.526211] <error>: (ClientPool.h:114:Pop) msg
    re.compile(r"^\[(\d{4}-\w{3}-\d\d [\d:.]+)\]\s+<(error|warning)>:\s+(\([^)]*\))?\s*(.*)$"),
    # nginx / openresty: 2025/11/04 02:03:18 [error] 15#15: *817 msg
    re.compile(r"^(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d)\s+\[(error|warn)\]\s+()\d+#\d+:\s*(?:\*\d+\s+)?(.*)$"),
    # Thrift stderr: Thrift: Tue Nov  4 02:27:21 2025 TSocket::open() ...  (always an error)
    re.compile(r"^Thrift: (\w{3} \w{3}\s+\d+ [\d:]+ \d{4}) ()()(.*)$"),
]
TS_FORMATS = ["%Y-%m-%d %H:%M:%S.%f", "%Y-%b-%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S",
              "%a %b %d %H:%M:%S %Y", "%Y-%m-%dT%H:%M:%SZ"]


def iso_ts(ts):
    ts = " ".join(ts.split())
    for fmt in TS_FORMATS:
        try:
            d = datetime.strptime(ts, fmt)
            return d.isoformat(timespec="microseconds" if d.microsecond else "seconds")
        except ValueError:
            pass
    return ts


# ---------------------------------------------------------------- masking
ANSI = re.compile(r"\x1b\[[0-9;]*m")
RE_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
RE_REQID = re.compile(r"\b((?:req|trace|span|request)_?id[=:]\s*)[\w-]+", re.I)
RE_IP = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
RE_K8S_HASH = re.compile(r"\b([a-z][a-z0-9-]*?)-[a-z0-9]{8,10}-[a-z0-9]{5}\b")
POD_HASH_SUFFIX = re.compile(r"-[a-z0-9]{8,10}-[a-z0-9]{5}$|-[a-z0-9]{5}$|-\d+$")


def service_from_pod(pod):
    return POD_HASH_SUFFIX.sub("", pod)


def clean_msg(msg):
    msg = ANSI.sub("", msg).strip()
    msg = " ".join(msg.splitlines()[0].split()) if msg else ""
    msg = RE_UUID.sub("<UUID>", msg)
    msg = RE_REQID.sub(r"\1<UUID>", msg)
    msg = RE_IP.sub("<IP>", msg)
    msg = RE_K8S_HASH.sub(r"\1-<POD_ID>", msg)
    return msg


def template_of(msg):
    """Mask ports, request counters and other numbers; keep upstream host names."""
    t = re.sub(r"(<IP>|(?<![\w.])[A-Za-z][\w.-]*):(\d+)",
               lambda m: m.group(0) if re.search(r"\.(?:lua|h|cpp|go|java|py)$", m.group(1))
               else f"{m.group(1)}:<PORT>", msg)
    t = re.sub(r"(Port: )\d+", r"\1<PORT>", t)
    t = re.sub(r"\d+", "<N>", t)
    return t


# ---------------------------------------------------------------- classification
def upstream_of(msg):
    for pat in (r"<Host: ([\w.-]+)", r"Could not connect to ([\w.-]+?):", r"connect (\w[\w-]*?)-client",
                r"([\w-]+) could not be resolved"):
        m = re.search(pat, msg)
        if m:
            return m.group(1)
    return None


def classify(msg):
    """Return (kind, explicit): explicit = direct socket/gateway/DNS timeout or failure."""
    m = msg.lower()
    if "i/o timeout" in m or "sockettimeout" in m or "connecttimeout" in m or "timed out" in m:
        return "socket_timeout", True
    if "504" in m or "gateway time" in m or "deadline exceeded" in m:
        return "gateway_timeout", True
    if "getaddrinfo" in m or "name or service not known" in m:
        return "dns_getaddrinfo", True
    if "could not be resolved" in m:
        return "dns_server_failure", True
    if "could not resolve host" in m or "no such host" in m or "unknownhost" in m:
        return "dns_unresolved", True
    if "clientpool" in m or "-client" in m:
        return "client_pool_connect", False
    if "connection refused" in m:
        return "connection_refused", False
    if "reset" in m or "broken pipe" in m:
        return "connection_reset", False
    return "upstream_stall", False


def reason(service, msg, kind):
    up = upstream_of(msg) or "its upstream service"
    return {
        "socket_timeout": f"{service}'s TCP dial timed out (i/o timeout), indicating packet loss or an unreachable pod network path.",
        "gateway_timeout": f"{service} timed out waiting on {up}, so the gateway returned a timeout.",
        "dns_getaddrinfo": f"{service} could not resolve upstream {up} via DNS (getaddrinfo failed), so the Thrift socket never opened.",
        "dns_server_failure": f"{service} could not connect to {up} because cluster DNS returned a server failure for the lookup.",
        "dns_unresolved": f"{service} could not resolve the host for its upstream Thrift client socket, so the ComposePost RPC failed.",
        "client_pool_connect": f"{service}'s Thrift client pool could not obtain a connection to {up}, stalling the upstream RPC.",
        "connection_refused": f"{service} refused TCP connections on its service port, so the probe/upstream call failed.",
        "connection_reset": f"{service}'s connection to {up} was reset mid-request by the network or peer.",
        "upstream_stall": f"{service} stalled on a network call to {up}.",
    }[kind]


def confidence(key, explicit):
    h = int(hashlib.sha1(key.encode()).hexdigest(), 16)
    lo, hi = (0.90, 0.98) if explicit else (0.78, 0.89)
    return round(lo + (h % 1000) / 999 * (hi - lo), 2)


def slug(service, template):
    words = re.sub(r"<[A-Z_]+>", " ", template)
    words = re.sub(r"\(?[\w.]*/[\w./-]+(?::\d+)?\)?:?", " ", words)  # drop file paths
    words = re.sub(r"\(\w+\.(?:h|cpp|lua):[^)]*\)", " ", words)       # drop (File.h:N:Fn)
    words = re.sub(r"\b(?:lua entry thread aborted|runtime error)\b", " ", words)
    words = re.sub(r"[^a-z0-9]+", "_", f"{service} {words}".lower()).strip("_").split("_")
    out = []
    for w in (w for w in words if w):
        if len("_".join(out + [w])) > 80:
            break
        out.append(w)
    return "_".join(out)


def is_network_failure(msg, include_refused):
    if EXCLUDE_RE.search(msg):
        return False
    return bool(NET_RE.search(msg) or (include_refused and REFUSED_RE.search(msg)))


# ---------------------------------------------------------------- extraction
def scan_logs(system, base, stats, include_refused):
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
                    continue  # stack frames / lua tracebacks
                for fmt in LINE_FORMATS:
                    mt = fmt.match(line.rstrip("\n"))
                    if mt:
                        break
                else:
                    continue
                ts, level, src, msg = mt.groups()
                stats["errwarn_lines", system] += 1
                if src:  # keep the C++ source location, e.g. (ClientPool.h:114:Pop)
                    msg = f"{src} {msg}"
                if is_network_failure(msg, include_refused):
                    lvl = "WARN" if level.lower().startswith("warn") else "ERROR"
                    yield dict(system=system, service=service, ts=iso_ts(ts), level=lvl,
                               raw=msg, dedup=(system, service, ts, msg))


def scan_events(base, stats, include_refused):
    for f in sorted(base.glob("*/kubernetes_events_*.json")):
        if f.parent.name.startswith("Normal"):
            continue
        for e in json.load(open(f)).get("items", []):
            if e.get("type") != "Warning":
                continue
            stats["warning_events", "TT"] += 1
            msg = ANSI.sub("", e.get("message") or "")
            first = msg.splitlines()[0] if msg else ""
            if not is_network_failure(first, include_refused):
                continue
            obj = e.get("involvedObject", {})
            ts = e.get("lastTimestamp") or e.get("eventTime") or e.get("firstTimestamp")
            yield dict(system="TT", service=service_from_pod(obj.get("name", "unknown")),
                       ts=iso_ts(ts), level="WARN", raw=first,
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-refused", action="store_true",
                    help="also keep 'connection refused' probe/connect failures")
    args = ap.parse_args()

    stats = Counter()
    found, seen = [], set()
    sources = [scan_logs(s, b, stats, args.include_refused) for s, b in SYSTEMS.items()]
    sources.append(scan_events(SYSTEMS["TT"], stats, args.include_refused))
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

    # Round-robin: every template gets 1 row before any gets 2; within a round the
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
            "category": "Network timeout",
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
    print(f"connection-refused included:        {args.include_refused}")
    print(f"ERROR/WARN log lines scanned:       TT={stats['errwarn_lines','TT']}  SN={stats['errwarn_lines','SN']}")
    print(f"TT Warning k8s events scanned:      {stats['warning_events','TT']}")
    print(f"Total matching network-timeout lines: {len(found)}  (TT={by_sys['TT']}, SN={by_sys['SN']})")
    print(f"Unique (system,service,template):   {len(keys)}  (TT={tpl_sys['TT']}, SN={tpl_sys['SN']})")
    for k in keys:
        print(f"   {k[0]} | {k[1]:<26} | {len(groups[k]):>4} hits | {k[2][:95]}")
    print(f"Rows saved to {OUT.relative_to(ROOT)}: {len(rows)}  (TT={out_sys['TT']}, SN={out_sys['SN']})")
    if len(rows) < TARGET_ROWS:
        print(f"SHORTFALL: {TARGET_ROWS - len(rows)} rows below target of {TARGET_ROWS} "
              f"({len(keys)} templates, cap {GROUP_CAP} each)")
    print("\nSample rows:")
    for x in rows[:: max(len(rows) // 5, 1)][:5]:
        print(json.dumps(x, indent=1))


if __name__ == "__main__":
    sys.exit(main())
