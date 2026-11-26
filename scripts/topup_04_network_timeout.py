#!/usr/bin/env python3
"""Top up curated_bins/04_network_timeout.csv (keeps existing rows) and append RE2-SS database
connection failures to curated_bins/02_database_connection_failure.csv.

Bin 4 sources:
  * raw_data/loghub/Zookeeper/Zookeeper.log  - quorum/socket failures, session-timeout expiry
  * raw_data/rcaeval/re2*_{delay,socket,loss}_*  - post-injection RPC/HTTP/DNS/socket timeouts
Bin 2 source:
  * raw_data/rcaeval/re2ss_*  - post-injection MongoDB/MySQL connection failures
DB lines are routed to Bin 2 and never enter Bin 4. Deterministic and idempotent.
"""
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curation_common import (ROOT, append_topup, confidence, epoch_iso,  # noqa: E402
                             iter_rcaeval, level_of, mask, slug, strip_app_prefix, template_of)

BIN4 = ROOT / "curated_bins/04_network_timeout.csv"
BIN2 = ROOT / "curated_bins/02_database_connection_failure.csv"
ZK_LOG = ROOT / "raw_data/loghub/Zookeeper/Zookeeper.log"

DB_RE = re.compile(r"mongo|mysql|redis|jdbc|hikari|postgres|database|\bdb:|-db\b|27017|3306|6379|5432", re.I)

# ---------------------------------------------------------------- Bin 4: network
NET_RE = re.compile(
    r"TimeoutException|SocketTimeout|ConnectTimeout|timed out|deadline exceeded|DEADLINE_EXCEEDED|"
    r"i/o timeout|UnknownHostException|no healthy upstream|upstream connect error|"
    r"Connection (?:refused|reset)|reset by peer|Broken pipe|NoRouteToHost|Network is unreachable|"
    r"ConnectException|could not be resolved|Name or service not known", re.I)
NET_EXCLUDE = re.compile(r"jwt|token|unauthori|forbidden|^\s*at |^\tat |^\s*(?:details|debug_error_string) = ", re.I)  # drop traceback fragments


def net_kind(msg):
    m = msg.lower()
    if "unknownhostexception" in m or "could not be resolved" in m or "name or service not known" in m:
        host = re.search(r"UnknownHostException: ([\w.-]+)", msg)
        return "dns", True, f"could not resolve upstream host {host.group(1)} via DNS" if host else "hit a DNS resolution failure"
    if "deadline" in m:
        tgt = "the trace collector" if "trace" in m or "jaeger" in m else "its upstream gRPC call"
        return "deadline", True, f"exceeded the gRPC deadline waiting on {tgt}"
    if "timeoutexception" in m or "timed out" in m or "sockettimeout" in m or "connecttimeout" in m or "i/o timeout" in m:
        return "timeout", True, "timed out waiting for a response from a downstream service"
    if "upstream connect error" in m or "connection refused" in m or "connectexception" in m:
        return "connect", True, "could not open a TCP connection to its upstream (connection refused/remote failure)"
    if "no healthy upstream" in m:
        return "no_upstream", False, "found no healthy upstream endpoint in the service mesh, so the RPC failed"
    return "reset", False, "had its network connection reset mid-request"


def rcaeval_network(stats):
    out = []
    for case, bench, ts, svc, line in iter_rcaeval("re2*_*_[dls][eoo][lsc]*_[0-9]*", NET_RE, stats=stats):
        if not re.search(r"_(delay|socket|loss)_\d+$", case) or DB_RE.search(line) or NET_EXCLUDE.search(line):
            continue
        msg = mask(strip_app_prefix(line))
        kind, explicit, why = net_kind(msg)
        fault = re.search(r"_(delay|socket|loss)_", case).group(1)
        tpl = template_of(msg)
        out.append(dict(bench=f"rcaeval/{bench}", ts=ts, group=(f"rcaeval/{bench}", svc, tpl), row={
            "log_text": f"{epoch_iso(ts)} [rcaeval/{bench}] service={svc} | level={level_of(line)} | msg={msg}",
            "category": "Network timeout",
            "reason": f"{svc} {why} during an injected network {fault} fault.",
            "confidence": confidence((case, ts, line), explicit, (0.90, 0.98), (0.78, 0.89)),
            "source_template": slug(svc, tpl),
        }))
    return out


ZK_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ - (\w+)\s+\[([^\]]*)\] - (.*)$")
ZK_KEEP = [  # (pattern, explicit, reason fragment)
    (re.compile(r"Expiring session .*timeout of \d+ms exceeded"), True,
     "expired a client session because no heartbeat arrived within the negotiated session timeout"),
    (re.compile(r"Cannot open channel to \d+ at election address"), True,
     "could not open a TCP channel to a quorum peer's election port"),
    (re.compile(r"Connection reset by peer|Broken pipe"), True,
     "had its socket to a peer or client reset/broken mid-stream"),
    (re.compile(r"Unexpected exception, tries=\d+, connecting to"), True,
     "repeatedly failed to connect to the quorum leader"),
    (re.compile(r"caught end of stream exception"), False,
     "lost a client socket unexpectedly (end of stream)"),
    (re.compile(r"Connection broken for id \d+"), False,
     "saw its quorum peer connection break"),
    (re.compile(r"Unexpected exception causing shutdown while sock still open"), False,
     "shut down a quorum socket after an unexpected exception"),
    (re.compile(r"Exception when following the leader"), False,
     "lost its connection while following the quorum leader"),
]


def zookeeper(stats):
    out = []
    with open(ZK_LOG, errors="replace") as fh:
        for n, line in enumerate(fh):
            stats["zk_lines"] += 1
            m = ZK_RE.match(line.rstrip("\n"))
            if not m:
                continue
            ts, level, thread, msg = m.groups()
            hit = next(((e, w) for p, e, w in ZK_KEEP if p.search(msg)), None)
            if not hit:
                continue
            explicit, why = hit
            comp = re.search(r"([A-Za-z]+)@\d+$", thread)
            svc = comp.group(1) if comp else "zookeeper"
            clean = mask(re.sub(r"0x[0-9a-f]+", "<SESSION_ID>", msg))
            clean = re.sub(r"<IP>:\d+", "<IP>:<PORT>", clean)
            clean = re.sub(r"\bid (?:= )?(\d{6,})", lambda m: m.group(0).replace(m.group(1), "<ID>"), clean)  # long peer sids
            tpl = template_of(clean)
            iso = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").isoformat()
            out.append(dict(bench="loghub/zookeeper", ts=iso, group=("loghub/zookeeper", svc, tpl), row={
                "log_text": f"{iso} [loghub/zookeeper] service={svc} | level={level} | msg={clean}",
                "category": "Network timeout",
                "reason": f"ZooKeeper {svc} {why}.",
                "confidence": confidence(("zk", n), explicit, (0.90, 0.98), (0.78, 0.89)),
                "source_template": slug(f"zookeeper_{svc}", tpl),
            }))
    return out


# ---------------------------------------------------------------- Bin 2: database
DBFAIL_RE = re.compile(
    r"database connection error|Aborted connection .* communication packets|MongoSocket\w*Exception|"
    r"MongoTimeoutException|socket exception .* (?:mongo|-db|27017)|Got socket exception on connection|"
    r"Communications link failure|CannotGetJdbcConnection|"
    r"(?:mongo|mysql|redis|-db)[^ ]*:?\d*.*(?:refused|timed out)", re.I)


def db_kind(msg):
    m = msg.lower()
    db = re.search(r"to ([\w-]+(?:db|mongo))[:\d]*|db: '(\w+)'", msg)
    name = (db.group(1) or db.group(2)) if db else ("MongoDB" if "mongo" in m else "its database")
    if "mongosocket" in m:
        return True, f"lost its MongoDB connection to {name} when the driver socket closed prematurely (MongoSocketReadException)"
    if "database connection error" in m:
        return True, "could not obtain a connection to its MySQL catalogue database"
    if "got socket exception" in m or "socket exception" in m:
        return False, f"hit a socket exception on its pooled MongoDB connection to {name}, closing all pooled connections"
    if "aborted connection" in m:
        return False, f"(MySQL) aborted a client connection to {name} after a communication-packet read error"
    return True, f"failed to connect to {name}"


def rcaeval_db(stats):
    out = []
    for case, bench, ts, svc, line in iter_rcaeval("re2ss_*", DBFAIL_RE, stats=stats):
        if line.startswith(("Order response", "{")):
            continue  # front-end echoes of downstream HTTP bodies, not DB client logs
        msg = mask(strip_app_prefix(line))
        msg = re.sub(r"connectionId\{[^}]*\}", "connectionId{<ID>}", msg)
        msg = re.sub(r"Aborted connection \d+", "Aborted connection <ID>", msg)
        msg = re.sub(r"^\S+Z \d+ \[Note\] ", "[Note] ", msg)
        explicit, why = db_kind(msg)
        tpl = template_of(msg)
        out.append(dict(bench="rcaeval/re2ss", ts=ts, group=("rcaeval/re2ss", svc, tpl), row={
            "log_text": f"{epoch_iso(ts)} [rcaeval/re2ss] service={svc} | level={'INFO' if '[Note]' in line else level_of(line, 'WARN')} | msg={msg}",
            "category": "Database connection failure",
            "reason": f"{svc} {why}.",
            "confidence": confidence((case, ts, line), explicit, (0.90, 0.98), (0.78, 0.89)),
            "source_template": slug(svc, tpl),
        }))
    return out


def report(name, path, res, extra=""):
    print(f"== {name}: {path.relative_to(ROOT)}")
    print(f"   candidate lines={res['candidate_lines']}  new templates={res['candidate_groups']} {extra}")
    print(f"   existing={res['existing']}  added={res['added']} {res['added_by_bench']}  total={res['total']}"
          f"  shortfall={max(300 - res['total'], 0)}")
    for s in res["samples"]:
        print("   " + json.dumps(s))


def main():
    stats = Counter()
    zk = zookeeper(stats)
    net = rcaeval_network(stats)
    res4 = append_topup(BIN4, zk + net)
    report("Bin 4 network timeout", BIN4, res4,
           f"(zookeeper lines={len(zk)}, rcaeval lines={len(net)})")
    db = rcaeval_db(stats)
    res2 = append_topup(BIN2, db)
    report("Bin 2 database connection failure (RE2-SS)", BIN2, res2)


if __name__ == "__main__":
    sys.exit(main())
