"""
Download all raw datasets used in the study, and record provenance.

Sources (all public, no credentials required):
  1. OSHA Injury Tracking Application (ITA) Case Detail Data, CY2024
     US Department of Labor / OSHA. Public domain (US federal government work).
  2. keremberke/construction-safety-object-detection  (HuggingFace mirror of a
     Roboflow Universe dataset).  Licence: CC BY 4.0
  3. keremberke/hard-hat-detection (valid + test splits only, to bound disk use)
     (HuggingFace mirror of a Roboflow Universe dataset).  Licence: CC BY 4.0

Writes data/raw/<name> and data/raw/provenance.json (URL, bytes, sha256,
download timestamp UTC) so every number in the paper can be traced to a file.

Usage:  python scripts/download_data.py
"""

import hashlib
import json
import os
import sys
import time
import zipfile
from datetime import datetime, timezone

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
UA = {"User-Agent": "Mozilla/5.0 (OCHESAF academic research script)"}

HF = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"

DOWNLOADS = [
    {
        "name": "osha_ita_case_detail_2024.zip",
        "url": "https://www.osha.gov/sites/default/files/ITA_Case_Detail_Data_2024_through_12-31-2025.zip",
        "unzip_to": "osha_ita_case_detail_2024",
        "note": "OSHA ITA case-level detail, calendar year 2024 filings.",
    },
    {
        "name": "osha_ita_data_dictionary.pdf",
        "url": "https://www.osha.gov/sites/default/files/ITA_Data_Dictionary.pdf",
        "unzip_to": None,
        "note": "Official field definitions; used to interpret incident_outcome codes.",
    },
    {
        "name": "construction_safety_train.zip",
        "url": HF.format(repo="keremberke/construction-safety-object-detection", path="data/train.zip"),
        "unzip_to": "construction_safety/train",
        "note": "307 images, 17 PPE/hazard classes, COCO format.",
    },
    {
        "name": "construction_safety_valid.zip",
        "url": HF.format(repo="keremberke/construction-safety-object-detection", path="data/valid.zip"),
        "unzip_to": "construction_safety/valid",
        "note": "57 images.",
    },
    {
        "name": "construction_safety_test.zip",
        "url": HF.format(repo="keremberke/construction-safety-object-detection", path="data/test.zip"),
        "unzip_to": "construction_safety/test",
        "note": "34 images.",
    },
    {
        "name": "hardhat_valid.zip",
        "url": HF.format(repo="keremberke/hard-hat-detection", path="data/valid.zip"),
        "unzip_to": "hardhat/valid",
        "note": "3962 images, classes hardhat / no-hardhat. Source of classification crops.",
    },
    {
        "name": "hardhat_test.zip",
        "url": HF.format(repo="keremberke/hard-hat-detection", path="data/test.zip"),
        "unzip_to": "hardhat/test",
        "note": "2001 images, held out for the classification benchmark.",
    },
]


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def download(url, dest):
    """Stream a URL to dest, returning (bytes, sha256). Resumes nothing; simple and explicit."""
    sha = hashlib.sha256()
    total = 0
    started = time.time()
    with requests.get(url, stream=True, timeout=120, headers=UA) as r:
        r.raise_for_status()
        expected = r.headers.get("Content-Length")
        expected = int(expected) if expected and expected.isdigit() else None
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                if not chunk:
                    continue
                f.write(chunk)
                sha.update(chunk)
                total += len(chunk)
                if expected:
                    pct = 100 * total / expected
                    print(f"\r    {human(total)} / {human(expected)}  ({pct:5.1f}%)",
                          end="", flush=True)
                else:
                    print(f"\r    {human(total)}", end="", flush=True)
    dur = time.time() - started
    print(f"\r    {human(total)} in {dur:.0f}s" + " " * 20)
    return total, sha.hexdigest()


def main():
    os.makedirs(RAW, exist_ok=True)
    prov_path = os.path.join(RAW, "provenance.json")
    provenance = {}
    if os.path.exists(prov_path):
        with open(prov_path, encoding="utf-8") as f:
            provenance = json.load(f)

    for item in DOWNLOADS:
        name, url = item["name"], item["url"]
        dest = os.path.join(RAW, name)
        print(f"\n[{name}]")

        if name in provenance and os.path.exists(dest) \
                and os.path.getsize(dest) == provenance[name].get("bytes"):
            print("    already downloaded, skipping")
        else:
            try:
                nbytes, digest = download(url, dest)
            except Exception as e:
                print(f"    FAILED: {type(e).__name__}: {e}")
                continue
            provenance[name] = {
                "url": url,
                "bytes": nbytes,
                "sha256": digest,
                "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "note": item["note"],
            }
            with open(prov_path, "w", encoding="utf-8") as f:
                json.dump(provenance, f, indent=2)

        if item["unzip_to"]:
            out = os.path.join(RAW, item["unzip_to"])
            if os.path.isdir(out) and os.listdir(out):
                print(f"    already extracted -> {item['unzip_to']}")
            else:
                os.makedirs(out, exist_ok=True)
                print(f"    extracting -> {item['unzip_to']}")
                with zipfile.ZipFile(dest) as z:
                    z.extractall(out)

    print("\n" + "=" * 60)
    print(f"provenance written to {prov_path}")
    total = sum(v["bytes"] for v in provenance.values())
    print(f"{len(provenance)} files, {human(total)} total")


if __name__ == "__main__":
    sys.exit(main())
