#!/usr/bin/env python3
"""Build curated_bins/05_configuration_error.csv from a flaws CloudTrail dump.

Keeps configuration / policy / parameter errors only. EC2 reports its error codes with a
"Client." prefix (e.g. Client.InvalidSubnetID.NotFound), so codes are matched with that
prefix stripped; the original code is kept in the output. Deterministic: no randomness.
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
OUT = ROOT / "curated_bins/05_configuration_error.csv"
TARGET_ROWS = 300
GROUP_CAP = 5

CONFIG_CODES = {
    "NoSuchEntity", "NoSuchEntityException", "NoSuchBucketPolicy", "NoSuchLifecycleConfiguration",
    "NoSuchTagSet", "NoSuchCORSConfiguration", "NoSuchWebsiteConfiguration",
    "MalformedPolicyDocument", "MalformedPolicyDocumentException",
    "InvalidParameterValue", "InvalidParameterCombination", "ValidationError", "ValidationException",
    "InvalidInput", "InvalidGroup.NotFound", "InvalidSubnetID.NotFound", "InvalidVpcID.NotFound",
    "InvalidKeyPair.NotFound", "InvalidAMIID.NotFound",
}
AUTH_CODES = {
    "AccessDenied", "AccessDeniedException", "UnauthorizedOperation", "InvalidClientTokenId",
    "UnrecognizedClientException", "ExpiredToken", "ExpiredTokenException",
    "SignatureDoesNotMatch", "IncompleteSignature",
}
GENERIC_VALIDATION = {"ValidationError", "ValidationException"}

RE_ARN = re.compile(r"arn:aws[a-zA-Z-]*:[^\s,;\"'()]+")
RE_KEY = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")
RE_ACCT = re.compile(r"(?<!\d)\d{12}(?!\d)")
RE_IP = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
RE_RESOURCE = re.compile(r"\b(?:sg|subnet|vpc|vpce|ami|snap|vol|eni|igw|rtb|nat|i)-[a-f0-9]{8,17}\b|\b(?:sg|subnet|vpc|ami)-[a-f0-9]+\b")


def base_code(code):
    return code[len("Client."):] if code and code.startswith("Client.") else code


def is_config_error(r):
    code = base_code(r.get("errorCode"))
    if not code or code in AUTH_CODES or r.get("eventName") == "ConsoleLogin":
        return False
    return code in CONFIG_CODES


def mask(msg):
    msg = " ".join(str(msg).split())
    msg = RE_ARN.sub("<ARN>", msg)
    msg = RE_KEY.sub("<ACCESS_KEY>", msg)
    msg = RE_ACCT.sub("<ACCOUNT_ID>", msg)
    msg = RE_IP.sub("<IP>", msg)
    msg = RE_RESOURCE.sub("<RESOURCE_ID>", msg)
    return msg


def log_text(r):
    ident = (r.get("userIdentity") or {}).get("type") or "Unknown"
    msg = mask(r.get("errorMessage") or "none")
    return (f"{r.get('eventTime')} [cloudtrail] source={r.get('eventSource')} | "
            f"event={r.get('eventName')} | identity={ident} | code={r.get('errorCode')} | msg={msg}")


def svc(r):
    return r["eventSource"].split(".")[0]


def reason(r):
    s, e, c = svc(r), r["eventName"], base_code(r["errorCode"])
    S = s.upper() if len(s) <= 4 else s.capitalize()
    action = f"{s}:{e}"
    s3_missing = {
        "NoSuchBucketPolicy": "has no bucket policy attached",
        "NoSuchLifecycleConfiguration": "has no lifecycle configuration defined",
        "NoSuchTagSet": "has no tag set configured",
        "NoSuchCORSConfiguration": "has no CORS configuration defined",
        "NoSuchWebsiteConfiguration": "has no static website configuration enabled",
    }
    if c in s3_missing:
        return f"{action} failed because the target S3 bucket {s3_missing[c]}."
    if c in ("NoSuchEntity", "NoSuchEntityException"):
        return f"{action} referenced an {S} entity or setting (user, role, policy or profile) that is not configured."
    if c.startswith("MalformedPolicyDocument"):
        return f"{action} was rejected because the supplied policy document is syntactically or semantically invalid."
    if c == "InvalidParameterValue":
        return f"{action} was called with a parameter value that {S} does not accept."
    if c == "InvalidParameterCombination":
        return f"{action} was called with a combination of parameters that {S} does not allow together."
    if c == "InvalidInput":
        return f"{action} received malformed input that failed {S} parameter checks."
    if c.endswith(".NotFound"):
        kind = {"InvalidGroup": "security group", "InvalidSubnetID": "subnet", "InvalidVpcID": "VPC",
                "InvalidKeyPair": "key pair", "InvalidAMIID": "AMI"}[c.split(".")[0]]
        return f"{action} referenced a {kind} ID that does not exist in the configured account/region."
    return f"{action} failed {S} request validation due to an invalid or missing configuration value."


def confidence(r):
    h = int(hashlib.sha1(r.get("eventID", "").encode()).hexdigest(), 16)
    lo, hi = (0.78, 0.89) if base_code(r["errorCode"]) in GENERIC_VALIDATION else (0.90, 0.98)
    return round(lo + (h % 1000) / 999 * (hi - lo), 2)


def slug(r):
    raw = f"{svc(r)}_{r['eventName']}_{r['errorCode']}".lower()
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
    matches, seen_ids, seen_text = [], set(), set()
    for r in records:
        # drop repeated eventIDs and identical same-second events (identical log_text)
        if is_config_error(r) and r.get("eventID") not in seen_ids and log_text(r) not in seen_text:
            seen_ids.add(r.get("eventID"))
            seen_text.add(log_text(r))
            matches.append(r)

    groups = defaultdict(list)
    for r in matches:
        groups[(r["eventSource"], r["eventName"], r["errorCode"])].append(r)
    for g in groups.values():
        g.sort(key=lambda r: (r.get("eventTime", ""), r.get("eventID", "")))
    keys = sorted(groups)
    queues = {k: spread_pick(groups[k], GROUP_CAP) for k in keys}

    # Round-robin: every group gets 1 row before any gets 2; within a round the
    # least-represented service goes first so a partial round isn't alphabetical.
    selected, per_source = [], defaultdict(int)
    for rnd in range(GROUP_CAP):
        order = sorted((k for k in keys if rnd < len(queues[k])), key=lambda k: (per_source[k[0]], k))
        for k in order:
            if len(selected) >= TARGET_ROWS:
                break
            selected.append(queues[k][rnd])
            per_source[k[0]] += 1
    selected.sort(key=lambda r: (r.get("eventTime", ""), r.get("eventID", "")))

    rows = [{
        "log_text": log_text(r),
        "category": "Configuration error",
        "reason": reason(r),
        "confidence": f"{confidence(r):.2f}",
        "source_template": slug(r),
    } for r in selected]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["log_text", "category", "reason", "confidence", "source_template"])
        w.writeheader()
        w.writerows(rows)

    code_counts = defaultdict(int)
    for r in matches:
        code_counts[r["errorCode"]] += 1
    print(f"Total records scanned:               {len(records)}")
    print(f"Matching configuration records:      {len(matches)}")
    print("   by errorCode: " + ", ".join(f"{c}={n}" for c, n in sorted(code_counts.items(), key=lambda x: -x[1])))
    print(f"Unique (source,event,code) templates: {len(keys)}")
    print(f"Distinct services in output:         {len({r['eventSource'] for r in selected})}")
    print(f"Rows saved to {OUT.relative_to(ROOT)}: {len(rows)}")
    if len(rows) < TARGET_ROWS:
        print(f"SHORTFALL: {TARGET_ROWS - len(rows)} rows below target of {TARGET_ROWS} "
              f"({len(keys)} templates, cap {GROUP_CAP} each)")
    else:
        print("Shortfall: 0")
    print("\nSample rows:")
    for x in rows[:: max(len(rows) // 5, 1)][:5]:
        print(json.dumps(x, indent=1))


if __name__ == "__main__":
    sys.exit(main())
