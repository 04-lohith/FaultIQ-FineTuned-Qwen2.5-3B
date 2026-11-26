#!/usr/bin/env python3
"""Top up curated_bins/05_configuration_error.csv (keeps existing rows).

Sources:
  * raw_data/rcaeval/re3*  (post-injection). cases.parquet only labels RE3 faults "code-level
    fault F1..F5"; per the RCAEval paper F1 = incorrect parameter values, F2 = missing parameters,
    F3 = missing function call, F4 = incorrect return value, F5 = missing exception handler. Rather
    than trusting fault codes, only lines that are themselves configuration / parameter / startup
    errors are kept (JWT/token failures -> Bin 1 and NullPointerExceptions -> code bugs are excluded).
  * raw_data/loghub/Apache/Apache.log  - mod_jk / jk2 worker, factory and config.update errors.
    Client-driven noise (File does not exist, script not found, Directory index forbidden,
    invalid URI/method, URI too long) is excluded.
Deterministic and idempotent.
"""
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curation_common import (ROOT, append_topup, confidence, epoch_iso, iter_rcaeval,  # noqa: E402
                             level_of, mask, slug, strip_app_prefix, template_of)

BIN5 = ROOT / "curated_bins/05_configuration_error.csv"
APACHE_LOG = ROOT / "raw_data/loghub/Apache/Apache.log"
CASES = ROOT / "raw_data/rcaeval/cases.parquet"
BANDS = ((0.90, 0.98), (0.78, 0.89))

RE3_RULES = [  # (pattern, explicit, reason template)
    (re.compile(r"Error opening zip file or JAR manifest missing\s*:\s*(\S+)"), True,
     "{svc} failed to start because its configured -javaagent JAR ({0}) is missing."),
    (re.compile(r"Error occurred during initialization of VM"), False,
     "{svc}'s JVM aborted during initialization because of an invalid startup/agent configuration."),
    (re.compile(r"non-dummy mode not implemented"), True,
     "{svc} was launched in non-dummy mode, a runtime mode its configuration does not support."),
    (re.compile(r"missing \d+ required positional argument: '(\w+)'"), True,
     "{svc} invoked a function without the required '{0}' parameter."),
    (re.compile(r"Failed to bind to address|BindException: Address in use"), True,
     "{svc} could not start its gRPC server because the configured listen port was already in use."),
    (re.compile(r"Conflicting setter definitions for property \"(\w+)\""), False,
     "{svc} could not deserialize requests because property '{0}' has conflicting setter mappings."),
    (re.compile(r"Request method '(\w+)' not supported"), False,
     "{svc} rejected {0} requests because no handler is mapped for that HTTP method on the route."),
    (re.compile(r"Invalid UUID string"), False,
     "{svc} received a malformed UUID parameter value it could not parse."),
]
RE3_PREFILTER = re.compile("|".join(p.pattern for p, _, _ in RE3_RULES))
RE3_EXCLUDE = re.compile(r"jwt|token|NullPointer|^\s*at |^\{|^Order response", re.I)


def rcaeval_re3(stats):
    labels = {}
    if CASES.exists():
        df = pd.read_parquet(CASES)
        labels = dict(zip(df["case"], df["fault"]))
    out = []
    for case, bench, ts, svc, line in iter_rcaeval("re3*", RE3_PREFILTER, stats=stats):
        if RE3_EXCLUDE.search(line):
            continue
        rule = next(((p, e, w) for p, e, w in RE3_RULES if p.search(line)), None)
        if not rule:
            continue
        pat, explicit, why = rule
        m = pat.search(line)
        msg = mask(strip_app_prefix(line))
        msg = re.sub(r"<IP>/<IP>:\d+", "<IP>/<IP>:<PORT>", msg)
        tpl = template_of(msg)
        fault = labels.get(case, re.search(r"_(f\d)_", case).group(1)).upper()
        out.append(dict(bench=f"rcaeval/{bench}", ts=ts, group=(f"rcaeval/{bench}", svc, tpl), row={
            "log_text": f"{epoch_iso(ts)} [rcaeval/{bench}] service={svc} | level={level_of(line)} | msg={msg}",
            "category": "Configuration error",
            "reason": why.format(*m.groups(), svc=svc).rstrip(".") + f" (RE3 code-level fault {fault}).",
            "confidence": confidence((case, ts, line), explicit, *BANDS),
            "source_template": slug(svc, tpl),
        }))
    return out


APACHE_RE = re.compile(r"^\[(\w{3} \w{3} \d\d \d\d:\d\d:\d\d \d{4})\] \[(error|warn)\] (.*)$")
APACHE_RULES = [
    (re.compile(r"mod_jk child workerEnv in error state \d+"), True,
     "mod_jk's worker environment stayed in an error state because workers2.properties could not be applied."),
    (re.compile(r"env\.createBean2\(\): Factory error creating (\S+)"), True,
     "mod_jk2 could not instantiate the '{0}' worker defined in its workers2.properties configuration."),
    (re.compile(r"config\.update\(\): Can't create (\S+)"), True,
     "mod_jk2 failed to apply its configuration because the '{0}' component could not be created."),
    (re.compile(r"jk2_init\(\) Can't find child \d+ in scoreboard"), False,
     "mod_jk2 could not locate its child process in the Apache scoreboard during initialization."),
    (re.compile(r"mod_jk child init \d+ -?\d+"), False,
     "an Apache child failed mod_jk initialization, leaving the JK connector misconfigured."),
]


def apache(stats):
    out = []
    with open(APACHE_LOG, errors="replace") as fh:
        for n, line in enumerate(fh):
            stats["apache_lines"] += 1
            m = APACHE_RE.match(line.rstrip("\n"))
            if not m:
                continue
            ts, level, msg = m.groups()
            rule = next(((p, e, w) for p, e, w in APACHE_RULES if p.search(msg)), None)
            if not rule:
                continue
            pat, explicit, why = rule
            mod = "mod_jk" if msg.startswith("mod_jk") else "mod_jk2"
            clean = mask(msg)
            tpl = template_of(clean)
            iso = datetime.strptime(ts, "%a %b %d %H:%M:%S %Y").isoformat()
            out.append(dict(bench="loghub/apache", ts=iso, group=("loghub/apache", mod, tpl), row={
                "log_text": f"{iso} [loghub/apache] service=httpd/{mod} | level={level.upper()} | msg={clean}",
                "category": "Configuration error",
                "reason": why.format(*pat.search(msg).groups()),
                "confidence": confidence(("apache", n), explicit, *BANDS),
                "source_template": slug(f"apache_{mod}", tpl),
            }))
    return out


def main():
    stats = Counter()
    re3 = rcaeval_re3(stats)
    ap = apache(stats)
    res = append_topup(BIN5, re3 + ap)
    print(f"== Bin 5 configuration error: {BIN5.relative_to(ROOT)}")
    print(f"   scanned: rcaeval re3 lines={stats['rcaeval_lines']}, apache lines={stats['apache_lines']}")
    print(f"   candidate lines={res['candidate_lines']} (re3={len(re3)}, apache={len(ap)})  "
          f"new templates={res['candidate_groups']}")
    print(f"   existing={res['existing']}  added={res['added']} {res['added_by_bench']}  total={res['total']}"
          f"  shortfall={max(300 - res['total'], 0)}")
    for s in res["samples"]:
        print("   " + json.dumps(s))


if __name__ == "__main__":
    sys.exit(main())
