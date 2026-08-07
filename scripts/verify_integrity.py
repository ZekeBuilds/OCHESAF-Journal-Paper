"""
Verify that every on-disk artefact is intact.

Written after an unclean shutdown (SYSTEM_SERVICE_EXCEPTION bugcheck) mid-run.
A crash during a write can truncate a file without changing its apparent size,
so this re-hashes the raw downloads against the digests recorded at download time
and actually deserialises the model checkpoint and the crop cache rather than
just stat-ing them.

Exit code 0 means everything checks out.

Usage:  python scripts/verify_integrity.py
"""

import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")

problems = []
checks = 0


def ok(msg):
    global checks
    checks += 1
    print(f"  OK      {msg}")


def bad(msg):
    problems.append(msg)
    print(f"  FAIL    {msg}")


def sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


print("=" * 68)
print("1. Raw downloads re-hashed against provenance.json")
print("=" * 68)
prov_path = os.path.join(RAW, "provenance.json")
if not os.path.exists(prov_path):
    bad("provenance.json missing")
else:
    prov = json.load(open(prov_path, encoding="utf-8"))
    for name, meta in sorted(prov.items()):
        p = os.path.join(RAW, name)
        if not os.path.exists(p):
            bad(f"{name}: file missing")
            continue
        size = os.path.getsize(p)
        if size != meta["bytes"]:
            bad(f"{name}: size {size:,} != recorded {meta['bytes']:,}")
            continue
        digest = sha256(p)
        if digest != meta["sha256"]:
            bad(f"{name}: sha256 mismatch")
        else:
            ok(f"{name}  ({size/1e6:.1f} MB)")

print()
print("=" * 68)
print("2. Derived caches and checkpoints actually deserialise")
print("=" * 68)

npz = os.path.join(ROOT, "data", "processed", "hardhat_crops", "crops_160.npz")
if os.path.exists(npz):
    try:
        import numpy as np
        d = np.load(npz, allow_pickle=True)
        shapes = {k: d[k].shape for k in ("Xtr", "ytr", "Xte", "yte")}
        # force a real read of the compressed payload, not just the header
        _ = int(d["Xtr"][-1].sum()) + int(d["Xte"][-1].sum())
        ok(f"crops_160.npz  {shapes}")
    except Exception as e:
        bad(f"crops_160.npz: {type(e).__name__}: {e}")
else:
    bad("crops_160.npz missing")

for w in ("last.pt", "best.pt"):
    p = os.path.join(ROOT, "results", "yolo", "ppe_yolov8n", "weights", w)
    if not os.path.exists(p):
        bad(f"{w} missing")
        continue
    try:
        import torch
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ep = ck.get("epoch", "?")
        ok(f"{w}  epoch={ep}  keys={len(ck)}")
    except Exception as e:
        bad(f"{w}: {type(e).__name__}: {e}")

print()
print("=" * 68)
print("3. JSON artefacts parse")
print("=" * 68)
for rel in ("results/module_a_risk.json", "results/references_verified.json",
            "results/module_b_classification.json", "results/module_c_detection.json"):
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        print(f"  absent  {rel}  (not produced yet)")
        continue
    try:
        json.load(open(p, encoding="utf-8"))
        ok(rel)
    except Exception as e:
        bad(f"{rel}: {type(e).__name__}: {e}")

print()
print("=" * 68)
if problems:
    print(f"{len(problems)} PROBLEM(S) FOUND:")
    for p in problems:
        print("   -", p)
    sys.exit(1)
print(f"ALL {checks} CHECKS PASSED - nothing corrupted")
