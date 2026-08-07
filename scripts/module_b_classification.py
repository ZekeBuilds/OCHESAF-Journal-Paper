"""
Module B: PPE-compliance image classification benchmark.

Builds a binary "hardhat / no-hardhat" classification dataset by cropping the
annotated bounding boxes out of the hard-hat detection dataset, then compares
three architectures under an identical protocol:

    1. Scratch CNN      - four conv blocks, trained end to end from random init
    2. ResNet50         - ImageNet-pretrained, frozen backbone + trained head
    3. EfficientNet-B0  - ImageNet-pretrained, frozen backbone + trained head

Design decisions made for the CPU-only compute budget, and stated as such in
the paper rather than presented as tuned optima:
  * 160x160 input for every model (backbones use adaptive pooling, so this is
    valid; it roughly halves the cost of 224x224)
  * frozen backbones with trained heads, i.e. transfer learning by feature
    extraction rather than full fine-tuning
  * crop counts capped (see CAP_TRAIN / CAP_TEST)

Split integrity: training crops come only from the dataset's *valid* split and
test crops only from its *test* split, so no two crops from the same source
image can straddle the train/test boundary.

Metrics: accuracy, precision, recall, F1, ROC-AUC (protocol section 3.5).

Usage:  python scripts/module_b_classification.py [--epochs N]
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "hardhat")
CACHE = os.path.join(ROOT, "data", "processed", "hardhat_crops")
CKPT = os.path.join(ROOT, "data", "processed", "module_b_ckpt")
RESULTS = os.path.join(ROOT, "results")
PARTIAL = os.path.join(RESULTS, "module_b_partial.json")

IMG = 160
CAP_TRAIN = 12000
CAP_TEST = 4000
MIN_BOX = 24        # ignore boxes smaller than this; they carry no usable detail
PAD = 0.15          # expand each box by 15% for a little context
SEED = 42

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --------------------------------------------------------------------------
# dataset construction
# --------------------------------------------------------------------------
def find_ann(d):
    for f in os.listdir(d):
        if f.endswith(".json"):
            return os.path.join(d, f)
    raise FileNotFoundError(f"no COCO json in {d}")


def build_split(split, cap, rng):
    """Crop every usable box in `split` into a uint8 array. Returns (X, y, names)."""
    import json as _json
    src = os.path.join(RAW, split)
    with open(find_ann(src), encoding="utf-8") as f:
        coco = _json.load(f)

    cats = sorted(coco["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in cats]
    remap = {c["id"]: i for i, c in enumerate(cats)}
    images = {im["id"]: im for im in coco["images"]}

    anns = [a for a in coco["annotations"]
            if not a.get("iscrowd") and a["bbox"][2] >= MIN_BOX and a["bbox"][3] >= MIN_BOX]
    rng.shuffle(anns)
    if cap and len(anns) > cap:
        anns = anns[:cap]

    by_img = {}
    for a in anns:
        by_img.setdefault(a["image_id"], []).append(a)

    X = np.zeros((len(anns), IMG, IMG, 3), dtype=np.uint8)
    y = np.zeros(len(anns), dtype=np.int64)
    k = 0
    for n, (iid, alist) in enumerate(by_img.items()):
        im_meta = images[iid]
        path = os.path.join(src, im_meta["file_name"])
        try:
            im = Image.open(path).convert("RGB")
        except Exception:
            continue
        W, H = im.size
        for a in alist:
            x, yy, w, h = a["bbox"]
            px, py = w * PAD, h * PAD
            box = (max(0, int(x - px)), max(0, int(yy - py)),
                   min(W, int(x + w + px)), min(H, int(yy + h + py)))
            if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                continue
            crop = im.crop(box).resize((IMG, IMG), Image.BILINEAR)
            X[k] = np.asarray(crop, dtype=np.uint8)
            y[k] = remap[a["category_id"]]
            k += 1
        if (n + 1) % 400 == 0:
            print(f"    {split}: {n+1} images -> {k} crops")
    X, y = X[:k], y[:k]
    print(f"  {split}: {k} crops from {len(by_img)} images | "
          f"class counts {np.bincount(y, minlength=len(names)).tolist()} ({names})")
    return X, y, names


def get_data():
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f"crops_{IMG}.npz")
    if os.path.exists(f):
        print(f"Loading cached crops from {f}")
        d = np.load(f, allow_pickle=True)
        return (d["Xtr"], d["ytr"], d["Xte"], d["yte"], list(d["names"]))

    rng = np.random.default_rng(SEED)
    print("Building crops (train <- valid split, test <- test split) ...")
    Xtr, ytr, names = build_split("valid", CAP_TRAIN, rng)
    Xte, yte, names2 = build_split("test", CAP_TEST, rng)
    assert names == names2, (names, names2)
    np.savez_compressed(f, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, names=np.array(names))
    print(f"  cached -> {f}")
    return Xtr, ytr, Xte, yte, names


def to_tensor(X):
    """uint8 NHWC -> normalised float32 NCHW"""
    a = X.astype(np.float32) / 255.0
    a = (a - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(a.transpose(0, 3, 1, 2))


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
class ScratchCNN(nn.Module):
    """Deliberately compact: 10k training crops cannot support a large model."""

    def __init__(self, n_classes=2):
        super().__init__()
        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 16), block(16, 32),
                                      block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def frozen_backbone(kind):
    from torchvision import models
    if kind == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        dim = m.fc.in_features
        m.fc = nn.Identity()
    elif kind == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        dim = m.classifier[1].in_features
        m.classifier = nn.Identity()
    else:
        raise ValueError(kind)
    for p in m.parameters():
        p.requires_grad = False
    m.eval()
    return m, dim


@torch.no_grad()
def extract(model, X, batch=64):
    out = []
    t0 = time.time()
    for i in range(0, len(X), batch):
        out.append(model(to_tensor(X[i:i + batch])).numpy())
        if i and i % (batch * 20) == 0:
            done = i + batch
            rate = done / (time.time() - t0)
            print(f"      {done}/{len(X)}  {rate:.0f} img/s", end="\r", flush=True)
    print(" " * 60, end="\r")
    return np.concatenate(out)


def cached_features(backbone, kind, Xtr, Xte):
    """Extract frozen-backbone features once and reuse them across runs.

    A full pass over 13,465 crops costs minutes of CPU; caching means an
    interrupted run does not pay for it twice.
    """
    os.makedirs(CKPT, exist_ok=True)
    path = os.path.join(CKPT, f"feats_{kind}_{IMG}.npz")
    if os.path.exists(path):
        try:
            d = np.load(path)
            if d["Ftr"].shape[0] == len(Xtr) and d["Fte"].shape[0] == len(Xte):
                print(f"    reusing cached features ({path})")
                return d["Ftr"], d["Fte"], 0.0
            print("    cached features have wrong shape, re-extracting")
        except Exception as e:
            print(f"    feature cache unreadable ({type(e).__name__}), re-extracting")

    t0 = time.time()
    Ftr = extract(backbone, Xtr)
    Fte = extract(backbone, Xte)
    secs = time.time() - t0
    tmp = path + ".tmp.npz"
    np.savez(tmp, Ftr=Ftr, Fte=Fte)
    os.replace(tmp, path)
    return Ftr, Fte, secs


# --------------------------------------------------------------------------
# training / evaluation
# --------------------------------------------------------------------------
def metrics_from(yte, pred, proba, name, secs, extra=None):
    m = {
        "model": name,
        "accuracy": float(accuracy_score(yte, pred)),
        "precision": float(precision_score(yte, pred, zero_division=0)),
        "recall": float(recall_score(yte, pred, zero_division=0)),
        "f1": float(f1_score(yte, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(yte, proba)),
        "train_seconds": round(secs, 1),
        "confusion_matrix": confusion_matrix(yte, pred).tolist(),
    }
    if extra:
        m.update(extra)
    print(f"  {name:20s} acc={m['accuracy']:.4f} prec={m['precision']:.4f} "
          f"rec={m['recall']:.4f} f1={m['f1']:.4f} auc={m['roc_auc']:.4f} ({secs:.0f}s)")
    return m


def train_torch(model, Xtr, ytr, Xte, yte, epochs, lr, batch, name,
                tensors_are_features=False, ckpt_name=None):
    """Train, checkpointing after every epoch so a crash costs one epoch, not all.

    An unclean shutdown during an earlier run cost ~28 minutes of scratch-CNN
    training that lived only in memory. Checkpoints make that recoverable.
    """
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=lr, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    n = len(Xtr)

    start_ep, elapsed_prior = 0, 0.0
    ckpt_path = os.path.join(CKPT, f"{ckpt_name}.pt") if ckpt_name else None
    if ckpt_path and os.path.exists(ckpt_path):
        try:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            # A checkpoint written by an earlier diverged run can contain NaN
            # weights. Loading one would silently poison the whole result.
            if any(not torch.isfinite(v).all() for v in ck["model"].values()
                   if v.is_floating_point()):
                raise ValueError("checkpoint contains non-finite weights")
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            start_ep = ck["epoch"]
            elapsed_prior = ck.get("elapsed", 0.0)
            print(f"    resuming {name} from epoch {start_ep}/{epochs}")
        except Exception as e:
            print(f"    checkpoint unreadable ({type(e).__name__}), starting over")
            start_ep, elapsed_prior = 0, 0.0

    best_loss, best_state = float("inf"), None
    t0 = time.time()
    for ep in range(start_ep, epochs):
        model.train()
        perm = np.random.default_rng(SEED + ep).permutation(n)
        tot, seen = 0.0, 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb = (torch.from_numpy(Xtr[idx]) if tensors_are_features
                  else to_tensor(Xtr[idx]))
            yb = torch.from_numpy(ytr[idx])
            opt.zero_grad()
            out = model(xb)
            loss = lossf(out, yb)
            loss.backward()
            # Frozen ImageNet features are close to linearly separable here, so the
            # loss collapses toward zero and the logits grow without bound. Clipping
            # keeps a late epoch from diverging into NaN.
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0)
            opt.step()
            tot += loss.item() * len(idx)
            seen += len(idx)
        epoch_loss = tot / seen
        print(f"    {name} epoch {ep+1}/{epochs} loss={epoch_loss:.4f} "
              f"({elapsed_prior + time.time()-t0:.0f}s)", flush=True)

        # Keep the best finite state and refuse to report a diverged model.
        if np.isfinite(epoch_loss):
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
        else:
            print(f"    {name}: loss became non-finite at epoch {ep+1}; "
                  f"restoring best state (loss={best_loss:.4f}) and stopping",
                  flush=True)
            if best_state is not None:
                model.load_state_dict(best_state)
            break

        if ckpt_path:
            os.makedirs(CKPT, exist_ok=True)
            tmp = ckpt_path + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "epoch": ep + 1,
                        "elapsed": elapsed_prior + time.time() - t0}, tmp)
            os.replace(tmp, ckpt_path)  # atomic: never a half-written checkpoint
    secs = elapsed_prior + time.time() - t0

    # Always evaluate the best finite state, never whatever the last epoch left.
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(Xte), 128):
            xb = (torch.from_numpy(Xte[i:i + 128]) if tensors_are_features
                  else to_tensor(Xte[i:i + 128]))
            probs.append(torch.softmax(model(xb), 1)[:, 1].numpy())
    proba = np.concatenate(probs)
    return (proba >= 0.5).astype(int), proba, secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--head-epochs", type=int, default=30)
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 6)

    Xtr, ytr, Xte, yte, names = get_data()
    # class index 0/1 -> ensure "no-hardhat" (the violation) is the positive class
    pos_name = "no-hardhat"
    if names[1] != pos_name:
        if names[0] == pos_name:
            ytr, yte = 1 - ytr, 1 - yte
            names = [names[1], names[0]]
        else:
            raise ValueError(f"unexpected class names {names}")
    print(f"\nPositive class = '{pos_name}' (a PPE violation)")
    print(f"train {len(Xtr)} crops (pos {ytr.mean():.1%}) | "
          f"test {len(Xte)} crops (pos {yte.mean():.1%})")

    # Reload anything a previous run already finished, so an interrupted run
    # never repeats completed work.
    results, curves = [], {}
    if os.path.exists(PARTIAL):
        try:
            p = json.load(open(PARTIAL, encoding="utf-8"))
            results, curves = p.get("results", []), p.get("curves", {})
            if results:
                print(f"\nresuming: {[r['model'] for r in results]} already done")
        except Exception as e:
            print(f"partial results unreadable ({type(e).__name__}), starting over")

    done = {r["model"] for r in results}

    def save_partial():
        os.makedirs(RESULTS, exist_ok=True)
        tmp = PARTIAL + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"results": results, "curves": curves}, f, indent=2)
        os.replace(tmp, PARTIAL)

    def record(label, pred, proba, secs, extra):
        results.append(metrics_from(yte, pred, proba, label, secs, extra))
        fpr, tpr, _ = roc_curve(yte, proba)
        curves[label] = {"fpr": fpr.tolist()[::max(1, len(fpr)//300)],
                         "tpr": tpr.tolist()[::max(1, len(tpr)//300)]}
        save_partial()

    # 1) scratch CNN --------------------------------------------------------
    if "Scratch CNN" not in done:
        print("\n--- Scratch CNN (end-to-end) ---")
        pred, proba, secs = train_torch(ScratchCNN(), Xtr, ytr, Xte, yte,
                                        epochs=args.epochs, lr=1e-3, batch=64,
                                        name="ScratchCNN", ckpt_name="scratch_cnn")
        nparams = sum(p.numel() for p in ScratchCNN().parameters())
        record("Scratch CNN", pred, proba, secs,
               {"trainable_params": nparams, "protocol": "end-to-end"})

    # 2/3) frozen pretrained backbones + trained head -----------------------
    for kind, label in (("resnet50", "ResNet50"), ("efficientnet_b0", "EfficientNet-B0")):
        if label in done:
            continue
        print(f"\n--- {label} (frozen backbone + trained head) ---")
        backbone, dim = frozen_backbone(kind)
        print(f"    features (dim={dim}) ...", flush=True)
        Ftr, Fte, feat_secs = cached_features(backbone, kind, Xtr, Xte)
        print(f"    feature stage {feat_secs:.0f}s")

        # Standardise on train statistics only. Post-ReLU pooled features are
        # non-negative and vary widely in scale, which conditions the head badly.
        mu = Ftr.mean(axis=0, keepdims=True)
        sd = Ftr.std(axis=0, keepdims=True)
        sd[sd < 1e-6] = 1.0
        Ftr = ((Ftr - mu) / sd).astype(np.float32)
        Fte = ((Fte - mu) / sd).astype(np.float32)

        head = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(inplace=True),
                             nn.Dropout(0.3), nn.Linear(256, 2))
        pred, proba, secs = train_torch(head, Ftr, ytr, Fte, yte,
                                        epochs=args.head_epochs, lr=3e-4, batch=128,
                                        name=f"{label}-head", tensors_are_features=True,
                                        ckpt_name=f"head_{kind}")
        record(label, pred, proba, secs + feat_secs,
               {"trainable_params": sum(p.numel() for p in head.parameters()),
                "feature_dim": dim,
                "feature_extraction_seconds": round(feat_secs, 1),
                "protocol": "frozen ImageNet backbone + trained MLP head"})

    # keep a stable model order regardless of which run produced which result
    order = {"Scratch CNN": 0, "ResNet50": 1, "EfficientNet-B0": 2}
    results.sort(key=lambda r: order.get(r["model"], 99))

    out = {
        "task": "binary PPE compliance classification (hardhat vs no-hardhat)",
        "positive_class": pos_name,
        "dataset": {
            "source": "keremberke/hard-hat-detection (Roboflow, CC BY 4.0)",
            "train_from_split": "valid", "test_from_split": "test",
            "train_crops": int(len(Xtr)), "test_crops": int(len(Xte)),
            "train_positive_rate": float(ytr.mean()),
            "test_positive_rate": float(yte.mean()),
            "input_resolution": IMG, "min_box_px": MIN_BOX, "box_padding": PAD,
        },
        "seed": SEED,
        "results": results,
        "curves": curves,
    }
    path = os.path.join(RESULTS, "module_b_classification.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
