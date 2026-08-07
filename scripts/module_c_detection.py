"""
Module C: multi-class PPE / hazard detection with YOLOv8n.

Converts the construction-safety dataset (COCO JSON, 17 classes) to YOLO format,
fine-tunes YOLOv8n from COCO-pretrained weights on CPU, and evaluates on the
held-out test split.

Metrics reported: mAP@50, mAP@50-95, and per-class precision / recall, which is
what section 3.5 of the study protocol requires for the detection task.

Usage:  python scripts/module_c_detection.py [--epochs N] [--imgsz N]
"""

import argparse
import json
import os
import shutil
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "construction_safety")
YOLO_DIR = os.path.join(ROOT, "data", "processed", "construction_safety_yolo")
RESULTS = os.path.join(ROOT, "results")
SPLITS = ["train", "valid", "test"]


def find_ann(split_dir):
    for f in os.listdir(split_dir):
        if f.endswith(".json"):
            return os.path.join(split_dir, f)
    raise FileNotFoundError(f"no COCO json in {split_dir}")


def convert():
    """COCO bbox (x,y,w,h absolute) -> YOLO (cx,cy,w,h normalised). Returns class names."""
    names = None
    stats = {}
    for split in SPLITS:
        src = os.path.join(RAW, split)
        with open(find_ann(src), encoding="utf-8") as f:
            coco = json.load(f)

        cats = sorted(coco["categories"], key=lambda c: c["id"])
        # Roboflow exports sometimes carry a placeholder supercategory at id 0.
        cat_names = [c["name"] for c in cats]
        remap = {c["id"]: i for i, c in enumerate(cats)}
        if names is None:
            names = cat_names
        elif names != cat_names:
            raise ValueError(f"class list differs in {split}: {cat_names} vs {names}")

        img_dir = os.path.join(YOLO_DIR, "images", split)
        lbl_dir = os.path.join(YOLO_DIR, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        images = {im["id"]: im for im in coco["images"]}
        boxes_by_img = {}
        for ann in coco["annotations"]:
            boxes_by_img.setdefault(ann["image_id"], []).append(ann)

        n_box = 0
        for iid, im in images.items():
            W, H = im["width"], im["height"]
            shutil.copy2(os.path.join(src, im["file_name"]),
                         os.path.join(img_dir, im["file_name"]))
            lines = []
            for ann in boxes_by_img.get(iid, []):
                if ann.get("iscrowd"):
                    continue
                x, y, w, h = ann["bbox"]
                if w <= 0 or h <= 0:
                    continue
                cx, cy = (x + w / 2) / W, (y + h / 2) / H
                nw, nh = w / W, h / H
                # clamp to the unit square; a few Roboflow boxes overhang by a pixel
                cx, cy = min(max(cx, 0), 1), min(max(cy, 0), 1)
                nw, nh = min(nw, 1), min(nh, 1)
                lines.append(f"{remap[ann['category_id']]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                n_box += 1
            stem = os.path.splitext(im["file_name"])[0]
            with open(os.path.join(lbl_dir, stem + ".txt"), "w") as f:
                f.write("\n".join(lines))
        stats[split] = {"images": len(images), "boxes": n_box}
        print(f"  {split:6s} {len(images):4d} images  {n_box:5d} boxes")

    yaml_path = os.path.join(YOLO_DIR, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {YOLO_DIR.replace(os.sep, '/')}\n")
        f.write("train: images/train\nval: images/valid\ntest: images/test\n")
        f.write(f"nc: {len(names)}\n")
        f.write("names:\n")
        for i, n in enumerate(names):
            f.write(f"  {i}: {n}\n")
    print(f"  class names ({len(names)}): {names}")
    return yaml_path, names, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--resume", action="store_true",
                    help="continue from weights/last.pt instead of starting over")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training and evaluate the existing best.pt")
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    print("Converting COCO -> YOLO ...")
    yaml_path, names, stats = convert()

    from ultralytics import YOLO
    import torch
    torch.set_num_threads(os.cpu_count() or 6)

    last = os.path.join(RESULTS, "yolo", "ppe_yolov8n", "weights", "last.pt")
    best = os.path.join(RESULTS, "yolo", "ppe_yolov8n", "weights", "best.pt")
    t0 = time.time()
    if args.eval_only:
        if not os.path.exists(best):
            raise SystemExit(f"--eval-only needs {best}, which does not exist")
        print(f"\nEvaluating existing weights: {best}")
        model = YOLO(best)
    elif args.resume and os.path.exists(last):
        # Ultralytics restores optimiser state, epoch counter and the original
        # training arguments from the checkpoint, so nothing is re-specified here.
        print(f"\nResuming YOLOv8n from {last}")
        model = YOLO(last)
        model.train(resume=True)
    else:
        print(f"\nTraining YOLOv8n  epochs={args.epochs} imgsz={args.imgsz} "
              f"batch={args.batch} (CPU)")
        model = YOLO("yolov8n.pt")
        model.train(
            data=yaml_path,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device="cpu",
            workers=4,
            project=os.path.join(RESULTS, "yolo"),
            name="ppe_yolov8n",
            exist_ok=True,
            seed=42,
            patience=20,
            val=True,
            plots=True,
            verbose=True,
        )
    train_secs = time.time() - t0
    print(f"\nTraining finished in {train_secs/60:.1f} min")

    def evaluate(split):
        """Run validation on a named split and pull out overall + per-class numbers."""
        print(f"\nEvaluating on {split} split ...")
        mt = model.val(data=yaml_path, split=split, imgsz=args.imgsz,
                       device="cpu", batch=args.batch,
                       project=os.path.join(RESULTS, "yolo"),
                       name=f"ppe_yolov8n_{split}", exist_ok=True, plots=True)
        pc = {}
        try:
            for i, c in enumerate(mt.box.ap_class_index):
                pc[names[c]] = {
                    "precision": float(mt.box.p[i]),
                    "recall": float(mt.box.r[i]),
                    "ap50": float(mt.box.ap50[i]),
                    "ap50_95": float(mt.box.ap[i]),
                }
        except Exception as e:
            print(f"per-class extraction issue on {split}:", e)
        overall = {
            "mAP50": float(mt.box.map50),
            "mAP50_95": float(mt.box.map),
            "precision_mean": float(mt.box.mp),
            "recall_mean": float(mt.box.mr),
        }
        return overall, pc

    # The test split holds only 73 boxes across 17 classes, so per-class numbers
    # there are noisy. Report the larger validation split alongside it.
    # NB: the split key must be "val" -- Ultralytics looks up a key of that exact
    # name in data.yaml, and "valid" raises FileNotFoundError even though the
    # images are present under images/valid.
    test_overall, per_class = evaluate("test")
    valid_overall, valid_per_class = evaluate("val")

    # Epochs actually run: early stopping (patience=20) can end the schedule
    # before args.epochs, so read it from the log rather than assuming.
    epochs_completed = args.epochs
    csv_path = os.path.join(RESULTS, "yolo", "ppe_yolov8n", "results.csv")
    if os.path.exists(csv_path):
        with open(csv_path, encoding="utf-8") as f:
            epochs_completed = max(0, sum(1 for _ in f) - 1)

    out = {
        "model": "YOLOv8n",
        "pretrained": "COCO",
        "device": "cpu",
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": 42,
        # When resumed, this covers only the resumed portion of the run, not the
        # whole schedule. Flagged so the paper does not misreport wall-clock cost.
        "train_minutes": round(train_secs / 60, 2),
        "train_minutes_is_partial": bool(args.resume or args.eval_only),
        "epochs_completed": epochs_completed,
        "dataset": {"name": "keremberke/construction-safety-object-detection",
                    "splits": stats, "classes": names},
        "test_metrics": test_overall,
        "valid_metrics": valid_overall,
        "per_class": per_class,
        "per_class_valid": valid_per_class,
    }
    path = os.path.join(RESULTS, "module_c_detection.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 60)
    for label, m_ in (("TEST ", test_overall), ("VALID", valid_overall)):
        print(f"{label}  mAP@50={m_['mAP50']:.4f}  mAP@50-95={m_['mAP50_95']:.4f}  "
              f"P={m_['precision_mean']:.4f}  R={m_['recall_mean']:.4f}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
