"""
Module D: unsafe-behaviour and PPE monitoring on real construction video.

Addresses the "Unsafe Behavior Videos" data type in the study protocol, which
Modules B and C do not cover because they operate on still images.

Source video is drawn from Wikimedia Commons under CC BY-SA licences, so it is
publicly redistributable and citable. Frames are sampled at a fixed rate and
passed through the Module C detector.

WHAT THIS MODULE CAN AND CANNOT MEASURE
---------------------------------------
The videos carry no frame-level ground truth, so detection accuracy CANNOT be
computed here and is not claimed. What can be measured honestly is:

  * throughput  - frames per second on CPU, which determines whether the
                  real-time alerting path in the system architecture is feasible
                  at all on commodity hardware
  * temporal behaviour - how detections and the derived PPE compliance rate vary
                  across a continuous sequence, including detection flicker,
                  which single-image benchmarks cannot reveal

Accuracy figures for the detector come from Module C, where labelled data exists.

Usage:  python scripts/module_d_video.py [--fps 1.0] [--max-frames 240]
"""

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone

import cv2
import numpy as np
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_DIR = os.path.join(ROOT, "data", "raw", "video")
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")
WEIGHTS = os.path.join(RESULTS, "yolo", "ppe_yolov8n", "weights", "best.pt")

# Wikimedia's user-agent policy asks for a descriptive agent with contact
# details; requests without one are rate-limited or refused outright.
UA = {
    "User-Agent": ("OCHESAF-JournalPaper/1.0 "
                   "(https://www.dlsu.edu.ph/; itsmelancelibao20@gmail.com) "
                   "python-requests"),
    "Accept": "*/*",
}

# Wikimedia Commons, all freely licensed and individually attributed.
VIDEOS = [
    {
        "name": "workers_dismantling_scaffolding.ogv",
        "url": "https://upload.wikimedia.org/wikipedia/commons/a/aa/Workers_dismantling_scaffolding.ogv",
        "title": "Workers dismantling scaffolding",
        "licence": "CC BY-SA 3.0",
        "source": "Wikimedia Commons",
        "why": "workers at height; scaffolding dismantling is a fall-risk task",
    },
    {
        "name": "construction_excavator.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/0/0c/Building_construction_Excavator_Moira_Close_Broadwater_Farm_Haringey_2025_01.webm",
        "title": "Building construction excavator, Moira Close, Broadwater Farm, Haringey 2025",
        "licence": "CC BY-SA 4.0",
        "source": "Wikimedia Commons",
        "why": "mobile plant operating near pedestrians; struck-by risk",
    },
]

# Classes that speak to compliance, mapped to their meaning.
COMPLIANT = {"hardhat", "safety vest", "mask", "gloves", "safety shoes"}
VIOLATION = {"no-hardhat", "no-safety vest", "no-mask"}
PLANT = {"excavators", "dump truck", "truck", "wheel loader", "mini-van"}


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} TB"


def download(item):
    os.makedirs(VIDEO_DIR, exist_ok=True)
    dest = os.path.join(VIDEO_DIR, item["name"])
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"  already have {item['name']} ({human(os.path.getsize(dest))})")
        return dest, None

    print(f"  downloading {item['name']} ...")
    last_err = None
    for attempt in range(1, 5):
        try:
            sha = hashlib.sha256()
            total = 0
            with requests.get(item["url"], stream=True, timeout=300,
                              headers=UA) as r:
                if r.status_code == 429:
                    raise requests.HTTPError("429 rate limited", response=r)
                r.raise_for_status()
                exp = r.headers.get("Content-Length")
                exp = int(exp) if exp and exp.isdigit() else None
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        sha.update(chunk)
                        total += len(chunk)
                        if exp:
                            print(f"\r    {human(total)} / {human(exp)} "
                                  f"({100*total/exp:5.1f}%)", end="", flush=True)
            print(f"\r    {human(total)}" + " " * 30)
            return dest, {
                "bytes": total, "sha256": sha.hexdigest(),
                "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        except Exception as e:
            last_err = e
            wait = 15 * attempt
            print(f"\r    attempt {attempt} failed ({type(e).__name__}); "
                  f"retrying in {wait}s" + " " * 20)
            if os.path.exists(dest):
                os.remove(dest)
            time.sleep(wait)
    raise last_err


def analyse(model, path, meta, target_fps, max_frames, names):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"    ERROR: OpenCV cannot open {os.path.basename(path)}")
        return None

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(src_fps / target_fps)))
    print(f"    {w}x{h} @ {src_fps:.1f} fps, {n_total} frames; "
          f"sampling every {step} frames")

    timeline, latencies = [], []
    grabbed = idx = 0
    sample_dir = os.path.join(FIGURES, "video_samples")
    os.makedirs(sample_dir, exist_ok=True)
    saved = 0

    while grabbed < max_frames:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            t0 = time.time()
            res = model.predict(frame, imgsz=512, device="cpu", verbose=False,
                                conf=0.25)[0]
            latencies.append(time.time() - t0)

            counts = {}
            for c in res.boxes.cls.tolist():
                nm = names[int(c)]
                counts[nm] = counts.get(nm, 0) + 1

            comp = sum(v for k, v in counts.items() if k in COMPLIANT)
            viol = sum(v for k, v in counts.items() if k in VIOLATION)
            timeline.append({
                "t_sec": round(idx / src_fps, 2),
                "detections": int(len(res.boxes)),
                "persons": counts.get("person", 0),
                "compliant_ppe": comp,
                "violations": viol,
                "plant": sum(v for k, v in counts.items() if k in PLANT),
                "by_class": counts,
            })

            if saved < 3 and len(res.boxes) > 0:
                out = os.path.join(
                    sample_dir,
                    f"{os.path.splitext(meta['name'])[0]}_t{int(idx/src_fps):04d}.jpg")
                cv2.imwrite(out, res.plot())
                saved += 1
            grabbed += 1
        idx += 1
    cap.release()

    lat = np.array(latencies)
    det = np.array([t["detections"] for t in timeline])
    agg = {}
    for t in timeline:
        for k, v in t["by_class"].items():
            agg[k] = agg.get(k, 0) + v

    total_comp = sum(t["compliant_ppe"] for t in timeline)
    total_viol = sum(t["violations"] for t in timeline)

    return {
        "video": meta["title"],
        "file": meta["name"],
        "licence": meta["licence"],
        "source": meta["source"],
        "url": meta["url"],
        "rationale": meta["why"],
        "resolution": f"{w}x{h}",
        "source_fps": round(src_fps, 2),
        "frames_in_file": n_total,
        "frames_sampled": len(timeline),
        "sample_rate_fps": target_fps,
        "throughput": {
            "mean_latency_s": float(lat.mean()) if len(lat) else None,
            "median_latency_s": float(np.median(lat)) if len(lat) else None,
            "p95_latency_s": float(np.percentile(lat, 95)) if len(lat) else None,
            "fps_cpu": float(1.0 / lat.mean()) if len(lat) and lat.mean() > 0 else None,
        },
        "detections": {
            "total": int(det.sum()),
            "mean_per_frame": float(det.mean()) if len(det) else 0.0,
            "frames_with_none": int((det == 0).sum()),
            "by_class": dict(sorted(agg.items(), key=lambda kv: -kv[1])),
        },
        "ppe": {
            "compliant_instances": int(total_comp),
            "violation_instances": int(total_viol),
            "compliance_rate": (float(total_comp / (total_comp + total_viol))
                                if (total_comp + total_viol) else None),
        },
        "timeline": timeline,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, default=1.0,
                    help="frames sampled per second of video")
    ap.add_argument("--max-frames", type=int, default=240)
    args = ap.parse_args()

    if not os.path.exists(WEIGHTS):
        raise SystemExit(f"missing detector weights at {WEIGHTS}; run module_c first")

    os.makedirs(RESULTS, exist_ok=True)
    prov_path = os.path.join(VIDEO_DIR, "provenance.json")
    prov = {}
    if os.path.exists(prov_path):
        prov = json.load(open(prov_path, encoding="utf-8"))

    print("Fetching video ...")
    paths = []
    for item in VIDEOS:
        try:
            p, meta = download(item)
            if meta:
                prov[item["name"]] = {**meta, "url": item["url"],
                                      "licence": item["licence"],
                                      "title": item["title"],
                                      "source": item["source"]}
                os.makedirs(VIDEO_DIR, exist_ok=True)
                with open(prov_path, "w", encoding="utf-8") as f:
                    json.dump(prov, f, indent=2)
            paths.append((p, item))
        except Exception as e:
            print(f"    FAILED {item['name']}: {type(e).__name__}: {e}")

    from ultralytics import YOLO
    import torch
    torch.set_num_threads(os.cpu_count() or 6)
    model = YOLO(WEIGHTS)
    names = model.names

    out = {
        "module": "D - unsafe behaviour / PPE monitoring on video",
        "detector": "YOLOv8n fine-tuned in Module C",
        "device": "cpu",
        "imgsz": 512,
        "confidence_threshold": 0.25,
        "caveat": ("Source videos carry no frame-level ground truth. Detection "
                   "accuracy is therefore NOT measured here and is not claimed; "
                   "accuracy figures come from Module C. This module measures "
                   "throughput and temporal behaviour only."),
        "videos": [],
    }

    for path, item in paths:
        print(f"\nAnalysing {item['name']} ...")
        r = analyse(model, path, item, args.fps, args.max_frames, names)
        if r:
            out["videos"].append(r)
            tp = r["throughput"]
            print(f"    sampled {r['frames_sampled']} frames, "
                  f"{r['detections']['total']} detections")
            print(f"    throughput {tp['fps_cpu']:.2f} fps "
                  f"(mean {tp['mean_latency_s']*1000:.0f} ms/frame)")
            if r["ppe"]["compliance_rate"] is not None:
                print(f"    PPE compliance rate {r['ppe']['compliance_rate']:.1%} "
                      f"({r['ppe']['compliant_instances']} compliant / "
                      f"{r['ppe']['violation_instances']} violations)")

    if out["videos"]:
        lat = [v["throughput"]["mean_latency_s"] for v in out["videos"]]
        out["overall_fps_cpu"] = float(1.0 / np.mean(lat))
    path = os.path.join(RESULTS, "module_d_video.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
