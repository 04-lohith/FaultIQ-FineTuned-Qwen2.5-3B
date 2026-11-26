#!/usr/bin/env python3
"""Fetch remaining raw log datasets (stdlib only, idempotent: existing files are skipped).

1. Loghub (Zenodo record 8196385) -> raw_data/loghub/{Linux,Zookeeper,Apache}/
2. RCAEval (HF dataset phamquiluan/RCAEval) -> raw_data/rcaeval/<case>/
   Only the log file + inject_time.txt are downloaded for:
     RE2 *_mem_N                      (Bin 3: memory exhaustion)
     RE2 *_delay_N / *_socket_N / *_loss_N   (Bin 4: network timeout, Bin 2 DB errors in RE2-SS)
     RE3 * (all cases)                (Bin 5: configuration / application faults)
   The dataset stores logs as logs.parquet (there is no logs.csv); both names are accepted.
   metrics.*, traces.* and *.zip are never downloaded.
"""
import json
import re
import os
import shutil
import ssl
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGHUB_DIR = ROOT / "raw_data/loghub"
RCAEVAL_DIR = ROOT / "raw_data/rcaeval"

ZENODO = "https://zenodo.org/records/8196385/files/{name}.tar.gz?download=1"
LOGHUB_SETS = ["Linux", "Zookeeper", "Apache"]

HF_REPO = "phamquiluan/RCAEval"
HF_TREE = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main?recursive=true&expand=false"
HF_FILE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{{path}}"

CASE_RE = re.compile(
    r"^(?:"
    r"re2(?:ob|ss|tt)_.+_(?:mem|delay|socket|loss)_\d+"   # RE2 memory + network faults
    r"|re3(?:ob|ss|tt)_.+"                                 # RE3 all config/app faults
    r")$", re.I)
WANTED_FILES = {"logs.csv", "logs.parquet", "inject_time.txt"}

HEADERS = {"User-Agent": "faultiq-data-fetch/1.0"}


def _ssl_context():
    """Verified TLS context. python.org builds on macOS ship without a CA store, so fall back
    to certifi or the macOS system bundle instead of disabling verification."""
    ctx = ssl.create_default_context()
    if ctx.cert_store_stats().get("x509_ca", 0):
        return ctx
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    for bundle in ("/etc/ssl/cert.pem", "/usr/local/etc/openssl/cert.pem", "/opt/homebrew/etc/openssl@3/cert.pem"):
        if os.path.exists(bundle):
            return ssl.create_default_context(cafile=bundle)
    return ctx


SSL_CTX = _ssl_context()


def http_get(url, retries=4):
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120, context=SSL_CTX)
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt * 3
            print(f"   retry {attempt + 1} for {url.split('?')[0]} after error: {e} (sleep {wait}s)")
            time.sleep(wait)


def download(url, dest, expected_size=None):
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with http_get(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(dest)
    return True


# ------------------------------------------------------------------ loghub
def fetch_loghub():
    print("== Loghub (Zenodo 8196385)")
    for name in LOGHUB_SETS:
        out = LOGHUB_DIR / name
        if out.exists() and any(p.is_file() for p in out.rglob("*")):
            print(f"   {name}: already extracted, skipping")
            continue
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / f"{name}.tar.gz"
            download(ZENODO.format(name=name), archive)
            out.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive) as tf:
                members = tf.getmembers()
                # Strip a single top-level folder named like the dataset so files land in out/
                tops = {m.name.split("/")[0] for m in members}
                strip = len(tops) == 1 and any("/" in m.name for m in members)
                for m in members:
                    if strip:
                        parts = m.name.split("/", 1)
                        if len(parts) == 1:
                            continue
                        m.name = parts[1]
                    if not m.name or m.name.startswith(("/", "..")) or ".." in Path(m.name).parts:
                        continue
                    if m.isfile() or m.isdir():
                        tf.extract(m, out, filter="data")
            print(f"   {name}: {archive.stat().st_size / 1024:.0f} KB -> {out.relative_to(ROOT)}")


# ------------------------------------------------------------------ rcaeval
def list_hf_tree():
    """Recursive listing of the dataset repo, following Link: rel=next pagination."""
    url, entries = HF_TREE, []
    while url:
        with http_get(url) as r:
            entries.extend(json.load(r))
            link = r.headers.get("Link") or ""
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return entries


def fetch_rcaeval():
    print(f"== RCAEval ({HF_REPO})")
    entries = list_hf_tree()
    files = [e for e in entries if e.get("type") == "file"]
    print(f"   repo listing: {len(files)} files")
    selected, cases = [], set()
    for e in files:
        parts = e["path"].split("/")
        if len(parts) != 2:
            continue
        case, fname = parts
        if CASE_RE.match(case) and fname in WANTED_FILES:
            selected.append(e)
            cases.add(case)
    total = sum(e.get("size", 0) for e in selected)
    print(f"   selected {len(selected)} files across {len(cases)} cases ({total / 1e6:.1f} MB)")
    new = 0
    for i, e in enumerate(sorted(selected, key=lambda e: e["path"]), 1):
        if download(HF_FILE.format(path=e["path"]), RCAEVAL_DIR / e["path"], e.get("size")):
            new += 1
        if i % 50 == 0 or i == len(selected):
            print(f"   {i}/{len(selected)} done ({new} downloaded, {i - new} already present)")
    return cases


# ------------------------------------------------------------------ summary
def summarize(path):
    files = [p for p in path.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    return len(files), size


def main():
    fetch_loghub()
    cases = fetch_rcaeval()

    print("\n== Verification summary")
    for name in LOGHUB_SETS:
        n, s = summarize(LOGHUB_DIR / name)
        print(f"   raw_data/loghub/{name:<10} {n:>4} files  {s / 1e6:8.2f} MB")
    n, s = summarize(LOGHUB_DIR)
    print(f"   raw_data/loghub/ TOTAL     {n:>4} files  {s / 1e6:8.2f} MB")

    groups = {}
    for c in cases:
        bench = c[:3].upper() + "-" + c[3:5].upper()
        fault = "RE3" if c.startswith("re3") else re.search(r"_(mem|delay|socket|loss)_\d+$", c).group(1)
        groups.setdefault((bench, fault), 0)
        groups[(bench, fault)] += 1
    for (bench, fault), cnt in sorted(groups.items()):
        print(f"   rcaeval {bench:<7} {fault:<7} {cnt:>3} cases")
    n, s = summarize(RCAEVAL_DIR)
    print(f"   raw_data/rcaeval/ TOTAL    {n:>4} files  {s / 1e6:8.2f} MB  ({len(cases)} cases)")


if __name__ == "__main__":
    sys.exit(main())
