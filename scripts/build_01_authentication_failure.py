#!/usr/bin/env python3
"""Build curated_bins/01_authentication_failure.csv from a flaws CloudTrail dump.

Deterministic: no randomness; selection and confidence depend only on input data.
"""
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "raw_data/cloudtrail/flaws_cloudtrail00.json"
OUT = ROOT / "curated_bins/01_authentication_failure.csv"
TARGET_ROWS = 300
GROUP_CAP = 5

EXPLICIT = {
    "AccessDenied", "AccessDeniedException", "UnauthorizedOperation",
    "Client.UnauthorizedOperation", "InvalidClientTokenId",
    "ExpiredToken", "ExpiredTokenException",
}
AMBIGUOUS = {"UnrecognizedClientException", "SignatureDoesNotMatch", "IncompleteSignature"}
AUTH_CODES = EXPLICIT | AMBIGUOUS
EXCLUDE = {"NoSuchEntity", "NoSuchEntityException", "NoSuchBucketPolicy",
           "MalformedPolicyDocument", "InvalidParameterValue",
           "Client.InvalidParameterValue", "ValidationError", "ValidationException"}

RE_ARN = re.compile(r"arn:aws[a-zA-Z-]*:[^\s,;\"'()]+")
RE_KEY = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")
RE_ACCT = re.compile(r"(?<!\d)\d{12}(?!\d)")
RE_IP = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")


def is_auth_failure(r):
    code = r.get("errorCode")
    if code in EXCLUDE:
        return False
    if code in AUTH_CODES:
        return True
    return (r.get("eventName") == "ConsoleLogin"
            and "Failed authentication" in (r.get("errorMessage") or ""))


def code_of(r):
    return r.get("errorCode") or "FailedAuthentication"


def mask(msg):
    msg = " ".join(str(msg).split())  # collapse newlines/whitespace
    msg = RE_ARN.sub("<ARN>", msg)
    msg = RE_KEY.sub("<ACCESS_KEY>", msg)
    msg = RE_ACCT.sub("<ACCOUNT_ID>", msg)
    msg = RE_IP.sub("<IP>", msg)
    return msg


def log_text(r):
    ident = (r.get("userIdentity") or {}).get("type") or "Unknown"
    msg = mask(r.get("errorMessage") or "none")
    return (f"{r.get('eventTime')} [cloudtrail] source={r.get('eventSource')} | "
            f"event={r.get('eventName')} | identity={ident} | code={code_of(r)} | msg={msg}")


def svc(r):
    return r["eventSource"].split(".")[0]


def reason(r):
    s, e, c = svc(r), r["eventName"], code_of(r)
    action = f"{s}:{e}"
    S = s.upper() if len(s) <= 4 else s.capitalize()
    if c in ("AccessDenied", "AccessDeniedException"):
        return f"The calling principal lacks an IAM/resource policy grant for {action}, so {S} denied the request."
    if c in ("UnauthorizedOperation", "Client.UnauthorizedOperation"):
        return f"The caller's IAM policy does not authorize {action}, so {S} rejected the operation as unauthorized."
    if c == "InvalidClientTokenId":
        return f"The access key used for {action} is invalid or deactivated, so {S} could not authenticate the caller."
    if c in ("ExpiredToken", "ExpiredTokenException"):
        return f"The temporary session credentials used for {action} had expired, so {S} refused authentication."
    if c == "UnrecognizedClientException":
        return f"{S} did not recognize the client security token presented for {action}, indicating bad or revoked credentials."
    if c == "SignatureDoesNotMatch":
        return f"The request signature for {action} did not match, suggesting a wrong secret key or clock skew."
    if c == "IncompleteSignature":
        return f"The {action} request carried an incomplete SigV4 signature, so {S} could not authenticate it."
    return f"Console sign-in failed because the supplied credentials for {action} were rejected."


def confidence(r):
    c = code_of(r)
    h = int(hashlib.sha1(r.get("eventID", "").encode()).hexdigest(), 16)
    msg = r.get("errorMessage") or ""
    if c in EXPLICIT or c == "FailedAuthentication":
        # explicit "not authorized to perform <action>" messages are most certain
        lo, hi = (0.96, 0.99) if "not authorized to perform" in msg else (0.92, 0.96)
    else:
        lo, hi = 0.80, 0.91
    return round(lo + (h % 1000) / 999 * (hi - lo), 2)


def slug(r):
    raw = f"{svc(r)}_{r['eventName']}_{code_of(r)}".lower()
    return re.sub(r"[^a-z0-9]+", "_", raw).strip("_")


def spread_pick(items, k):
    """Pick k items evenly spaced through a time-sorted list, preferring distinct msgs."""
    seen, distinct, rest = set(), [], []
    for r in items:
        m = mask(r.get("errorMessage") or "")
        (rest if m in seen else distinct).append(r)
        seen.add(m)
    def spaced(lst, n):
        if n >= len(lst):
            return list(lst)
        return [lst[round(i * (len(lst) - 1) / max(n - 1, 1))] for i in range(n)]
    picked = spaced(distinct, k)
    if len(picked) < k:
        picked += spaced(rest, k - len(picked))
    return sorted(picked, key=lambda r: (r.get("eventTime", ""), r.get("eventID", "")))


def main():
    records = json.load(open(SRC))["Records"]
    matches, seen_text = [], set()
    for r in records:
        # identical events in the same second would produce identical rows: keep one
        if is_auth_failure(r) and log_text(r) not in seen_text:
            seen_text.add(log_text(r))
            matches.append(r)
    groups = defaultdict(list)
    for r in matches:
        groups[(r["eventSource"], r["eventName"], code_of(r))].append(r)
    for g in groups.values():
        g.sort(key=lambda r: (r.get("eventTime", ""), r.get("eventID", "")))

    # Per-group candidate queues, capped at GROUP_CAP
    keys = sorted(groups)
    queues = {k: spread_pick(groups[k], GROUP_CAP) for k in keys}

    # Round-robin across groups: every group gets 1 row before any gets 2, etc.
    # Within a round, groups whose service has the fewest rows so far go first,
    # so a partial final round favours under-represented services (not alphabet order).
    selected = []
    per_source = defaultdict(int)
    for rnd in range(GROUP_CAP):
        order = sorted((k for k in keys if rnd < len(queues[k])),
                       key=lambda k: (per_source[k[0]], k))
        for k in order:
            if len(selected) >= TARGET_ROWS:
                break
            selected.append(queues[k][rnd])
            per_source[k[0]] += 1
    selected.sort(key=lambda r: (r.get("eventTime", ""), r.get("eventID", "")))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = [{
        "log_text": log_text(r),
        "category": "Authentication failure",
        "reason": reason(r),
        "confidence": f"{confidence(r):.2f}",
        "source_template": slug(r),
    } for r in selected]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        w.writerows(rows)

    print(f"Total records scanned:            {len(records)}")
    print(f"Matching auth-failure records:    {len(matches)}")
    print(f"Unique (source,event,code) groups: {len(groups)}")
    print(f"Distinct services in output:      {len({r['eventSource'] for r in selected})}")
    print(f"Max rows from a single group:     {max(sum(1 for x in rows if x['source_template']==s) for s in {x['source_template'] for x in rows})}")
    print(f"Rows saved to {OUT.relative_to(ROOT)}: {len(rows)}")
    print("\nSample rows:")
    for x in rows[:: max(len(rows) // 5, 1)][:5]:
        print(json.dumps(x, indent=1))


if __name__ == "__main__":
    sys.exit(main())
