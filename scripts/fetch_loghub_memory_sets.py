#!/usr/bin/env python3
"""Fetch the Loghub archives used to top up Bin 3 (memory exhaustion).

Checks every archive's size against the Zenodo API before downloading and skips anything
>= MAX_MB (Spark is 183.5 MB, so it is skipped; Thunderbird is never requested). Verifies
md5 after download and extracts into raw_data/loghub/<Name>/. Idempotent.
"""
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_remaining_raw_data import http_get  # verified-TLS GET with retries

ROOT = Path(__file__).resolve().parent.parent
LOGHUB_DIR = ROOT / "raw_data/loghub"
API = "https://zenodo.org/api/records/8196385"
WANTED = ["Hadoop", "Spark", "BGL"]          # Thunderbird deliberately excluded
MAX_MB = 100


def safe_members_zip(zf):
    for m in zf.infolist():
        p = Path(m.filename)
        if m.is_dir() or p.is_absolute() or ".." in p.parts:
            continue
        yield m


def main():
    with http_get(API) as r:
        files = {f["key"]: f for f in json.load(r)["files"]}
    for name in WANTED:
        entry = next((files[k] for k in files if k.split(".")[0] == name), None)
        if entry is None:
            print(f"{name}: not in Zenodo record, skipping")
            continue
        mb = entry["size"] / 1e6
        if mb >= MAX_MB:
            print(f"{name}: {entry['key']} is {mb:.1f} MB (>= {MAX_MB} MB limit), SKIPPED")
            continue
        out = LOGHUB_DIR / name
        if out.exists() and any(p.is_file() for p in out.rglob("*")):
            print(f"{name}: already extracted, skipping")
            continue
        url = entry["links"]["self"]
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / entry["key"]
            for attempt in range(1, 4):   # large transfers occasionally arrive truncated
                with http_get(url) as r, open(archive, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                md5 = hashlib.md5(archive.read_bytes()).hexdigest()
                got = archive.stat().st_size
                if not entry.get("checksum") or entry["checksum"] == f"md5:{md5}":
                    break
                print(f"{name}: attempt {attempt} md5 mismatch ({got} of {entry['size']} bytes), retrying")
            else:
                raise SystemExit(f"{name}: md5 mismatch after 3 attempts ({md5} vs {entry['checksum']})")
            out.mkdir(parents=True, exist_ok=True)
            if archive.suffix == ".zip":
                with zipfile.ZipFile(archive) as zf:
                    for m in safe_members_zip(zf):
                        zf.extract(m, out)
            else:
                with tarfile.open(archive) as tf:
                    tf.extractall(out, filter="data")
        n = sum(1 for p in out.rglob("*") if p.is_file())
        size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
        print(f"{name}: {entry['key']} {mb:.1f} MB, md5 ok -> {n} files, {size / 1e6:.1f} MB extracted")


if __name__ == "__main__":
    sys.exit(main())
