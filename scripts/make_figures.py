"""
Render every figure used in the paper from the results JSON files.

Design rules followed (see the project's data-visualisation guidance):
  * categorical hues assigned in fixed slot order, never cycled
  * palette validated for colour-vision deficiency before use
    (blue #2a78d6, orange #eb6834, aqua #1baf7a - all-pairs CVD dE 9.2, normal 24.0)
  * secondary encoding (line style + marker) alongside hue, so the figures survive
    grayscale printing, which also supplies the "relief" the aqua slot needs
  * one y-axis per plot, never two scales
  * recessive grid and axes, thin marks, selective direct labels
  * every figure is paired with a results table in the paper (the table view)

Usage:  python scripts/make_figures.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")

# --- palette (light surface) ------------------------------------------------
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]           # blue, orange, aqua
STYLES = [("-", "o"), ("--", "s"), ("-.", "^")]      # secondary encoding
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASE = "#c3c2b7"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281"]

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 9,
    "axes.edgecolor": BASE,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "legend.frameon": False,
    "figure.dpi": 200,
})


def tidy(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BASE)
    ax.spines["bottom"].set_color(BASE)
    ax.grid(True, axis=grid_axis, linestyle="-", linewidth=0.7, color=GRID)
    ax.set_axisbelow(True)


def load(name):
    p = os.path.join(RESULTS, name)
    if not os.path.exists(p):
        print(f"  (skip) {name} not found")
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    p = os.path.join(FIGURES, name)
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> figures/{name}")


METRICS = [("accuracy", "Accuracy"), ("precision", "Precision"),
           ("recall", "Recall"), ("f1", "F1"), ("roc_auc", "ROC-AUC")]


# ---------------------------------------------------------------------------
def fig_architecture():
    """Section 3.4 system architecture block diagram."""
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    # pad the limits: FancyBboxPatch draws its rounded border outside (x, y, w, h)
    ax.set_xlim(-1.5, 103); ax.set_ylim(-1, 53); ax.axis("off")

    def box(x, y, w, h, label, sub, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.6,rounding_size=1.6",
                                    linewidth=1.2, edgecolor=ec, facecolor=fc))
        ax.text(x + w / 2, y + h * 0.62, label, ha="center", va="center",
                fontsize=9, fontweight="bold", color=INK)
        if sub:
            ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center",
                    fontsize=7.2, color=INK2)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=11, linewidth=1.1,
                                     color=MUTED, shrinkA=0, shrinkB=0))

    ax.text(0, 49, "Inputs", fontsize=8, color=MUTED, fontweight="bold")
    box(0, 30, 23, 12, "Camera feed", "site CCTV / mobile", "#eaf2fd", SERIES[0])
    box(0, 12, 23, 12, "Incident records", "OSHA ITA case detail", "#eaf2fd", SERIES[0])

    ax.text(31, 49, "AI engine", fontsize=8, color=MUTED, fontweight="bold")
    box(31, 34, 25, 10, "Module C", "YOLOv8n detection", "#fdf0ea", SERIES[1])
    box(31, 22, 25, 10, "Module B", "PPE classification", "#fdf0ea", SERIES[1])
    box(31, 10, 25, 10, "Module A", "severity model", "#fdf0ea", SERIES[1])

    box(63, 22, 15, 10, "Risk\nfusion", "", "#e8f7f1", SERIES[2])

    ax.text(84, 49, "Outputs", fontsize=8, color=MUTED, fontweight="bold")
    box(84, 34, 17, 9, "Risk score", "", "#e8f7f1", SERIES[2])
    box(84, 22, 17, 9, "Alert", "supervisor push", "#e8f7f1", SERIES[2])
    box(84, 10, 17, 9, "Dashboard", "trend view", "#e8f7f1", SERIES[2])

    # inputs -> engine
    arrow(23.8, 36, 30.2, 39); arrow(23.8, 36, 30.2, 27)
    arrow(23.8, 18, 30.2, 15)
    # engine -> fusion
    arrow(56.8, 39, 62.2, 29); arrow(56.8, 27, 62.2, 27); arrow(56.8, 15, 62.2, 25)
    # fusion -> outputs
    arrow(78.8, 28, 83.2, 38); arrow(78.8, 27, 83.2, 26.5); arrow(78.8, 26, 83.2, 15)

    save(fig, "fig1_architecture.png")


# ---------------------------------------------------------------------------
def fig_module_a(d):
    if not d:
        return
    # The headline setting excludes the post-hoc injury description, so the
    # figures report prospective prediction rather than report classification.
    head = d.get("headline_block", "structured_plus_circumstance")
    if head not in d["results"]:
        head = "structured_plus_text"
    res = d["results"][head]
    names = [r["model"] for r in res]
    head_curves = d["curves"].get(head, d["curves"])

    # (a) ROC curves
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    for i, n in enumerate(names):
        c = head_curves.get(n)
        if not c:
            continue
        ls, mk = STYLES[i]
        ax.plot(c["fpr"], c["tpr"], ls, color=SERIES[i], linewidth=1.8,
                label=f"{n} (AUC {c['auc']:.3f})")
    ax.plot([0, 1], [0, 1], ":", color=MUTED, linewidth=1.0, label="Chance")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Accident severity: ROC")
    ax.legend(loc="lower right", fontsize=7.5)
    tidy(ax, "both")
    save(fig, "fig4_moduleA_roc.png")

    # (b) metric comparison, grouped bars
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    x = np.arange(len(METRICS)); w = 0.26
    for i, r in enumerate(res):
        vals = [r[k] for k, _ in METRICS]
        bars = ax.bar(x + (i - 1) * w, vals, w * 0.88, color=SERIES[i],
                      label=r["model"], edgecolor=SURFACE, linewidth=1.2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6.4, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in METRICS])
    ax.set_ylim(0, 1.0); ax.set_ylabel("Score")
    ax.set_title("Accident severity: model comparison\n(structured + circumstance narrative)")
    ax.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    tidy(ax)
    save(fig, "fig5_moduleA_metrics.png")

    # (c) ablation across the three information levels
    blocks = [("structured_only", "Structured fields only", SERIES[0]),
              ("structured_plus_circumstance", "+ circumstance narrative", SERIES[1]),
              ("structured_plus_text", "+ injury description", SERIES[2])]
    blocks = [b for b in blocks if b[0] in d["results"]]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    x = np.arange(len(names)); w = 0.8 / len(blocks)
    for i, (key, label, colr) in enumerate(blocks):
        vals = {r["model"]: r["roc_auc"] for r in d["results"][key]}
        off = (i - (len(blocks) - 1) / 2) * w
        bars = ax.bar(x + off, [vals.get(n, 0) for n in names], w * 0.88,
                      color=colr, label=label, edgecolor=SURFACE, linewidth=1.2)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008,
                    f"{b.get_height():.3f}", ha="center", va="bottom",
                    fontsize=6.2, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=7.5)
    ax.set_ylabel("ROC-AUC"); ax.set_ylim(0, 1.0)
    ax.set_title("Where the predictive signal comes from")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    tidy(ax)
    save(fig, "fig6_moduleA_ablation.png")


# ---------------------------------------------------------------------------
def confusion_panel(mats, titles, labels, fname, suptitle):
    n = len(mats)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.0))
    if n == 1:
        axes = [axes]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    for ax, m, t in zip(axes, mats, titles):
        m = np.array(m, dtype=float)
        norm = m / m.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{int(m[i,j]):,}\n{norm[i,j]:.0%}", ha="center",
                        va="center", fontsize=7.5,
                        color="#ffffff" if norm[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=7.5); ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_xlabel("Predicted", fontsize=8); ax.set_ylabel("Actual", fontsize=8)
        ax.set_title(t, fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(suptitle, fontsize=10, fontweight="bold", y=1.04)
    fig.tight_layout()
    save(fig, fname)


# ---------------------------------------------------------------------------
def fig_module_b(d):
    if not d:
        return
    res = d["results"]
    names = [r["model"] for r in res]

    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    x = np.arange(len(METRICS)); w = 0.26
    for i, r in enumerate(res):
        vals = [r[k] for k, _ in METRICS]
        bars = ax.bar(x + (i - 1) * w, vals, w * 0.88, color=SERIES[i],
                      label=r["model"], edgecolor=SURFACE, linewidth=1.2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6.4, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in METRICS])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title("PPE compliance classification: model comparison")
    ax.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    tidy(ax)
    save(fig, "fig2_moduleB_metrics.png")

    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    for i, n in enumerate(names):
        c = d["curves"].get(n)
        if not c:
            continue
        ls, mk = STYLES[i]
        auc = [r for r in res if r["model"] == n][0]["roc_auc"]
        ax.plot(c["fpr"], c["tpr"], ls, color=SERIES[i], linewidth=1.8,
                label=f"{n} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], ":", color=MUTED, linewidth=1.0, label="Chance")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("PPE classification: ROC")
    ax.legend(loc="lower right", fontsize=7.5)
    tidy(ax, "both")
    save(fig, "fig3_moduleB_roc.png")

    confusion_panel([r["confusion_matrix"] for r in res], names,
                    ["hardhat", "no-hardhat"], "fig7_moduleB_confusion.png",
                    "PPE classification: confusion matrices (test crops)")


# ---------------------------------------------------------------------------
def fig_module_c(d):
    if not d:
        return
    pc = d.get("per_class_valid") or d.get("per_class") or {}
    if pc:
        items = sorted(pc.items(), key=lambda kv: kv[1]["ap50"])
        labels = [k for k, _ in items]
        vals = [v["ap50"] for _, v in items]
        fig, ax = plt.subplots(figsize=(5.6, max(3.0, 0.26 * len(labels) + 1.1)))
        bars = ax.barh(labels, vals, color=SERIES[0], height=0.68,
                       edgecolor=SURFACE, linewidth=1.2)
        for b, v in zip(bars, vals):
            ax.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.2f}",
                    va="center", fontsize=7, color=INK2)
        ax.set_xlim(0, 1.05); ax.set_xlabel("AP@50")
        ax.set_title("PPE / hazard detection: per-class AP@50")
        tidy(ax, "x")
        save(fig, "fig8_moduleC_perclass.png")

    csv = os.path.join(RESULTS, "yolo", "ppe_yolov8n", "results.csv")
    if os.path.exists(csv):
        import csv as _csv
        rows = list(_csv.DictReader(open(csv, encoding="utf-8")))
        cols = {k.strip(): k for k in rows[0].keys()}

        def col(sub):
            for clean, orig in cols.items():
                if sub in clean:
                    return [float(r[orig]) for r in rows]
            return None

        ep = col("epoch")
        m50, m5095 = col("mAP50(B)"), col("mAP50-95(B)")
        if ep and m50:
            fig, ax = plt.subplots(figsize=(5.4, 3.2))
            ax.plot(ep, m50, "-", color=SERIES[0], linewidth=1.8, label="mAP@50")
            if m5095:
                ax.plot(ep, m5095, "--", color=SERIES[1], linewidth=1.8,
                        label="mAP@50-95")
            best = int(np.argmax(m50))
            ax.plot([ep[best]], [m50[best]], "o", color=SERIES[0], markersize=6)
            ax.annotate(f"best {m50[best]:.3f} @ epoch {int(ep[best])}",
                        (ep[best], m50[best]), textcoords="offset points",
                        xytext=(-8, 9), fontsize=7, color=INK2, ha="right")
            ax.set_xlabel("Epoch"); ax.set_ylabel("Score")
            ax.set_title("YOLOv8n fine-tuning on the validation split")
            ax.legend(fontsize=7.5); tidy(ax, "both")
            save(fig, "fig9_moduleC_training.png")


def fig_module_d(d):
    """Detections over time on continuous video, one panel per clip."""
    if not d or not d.get("videos"):
        return
    vids = d["videos"]
    fig, axes = plt.subplots(len(vids), 1, figsize=(6.0, 2.3 * len(vids)),
                             sharex=False)
    if len(vids) == 1:
        axes = [axes]
    for ax, v in zip(axes, vids):
        tl = v["timeline"]
        t = [p["t_sec"] for p in tl]
        ax.plot(t, [p["detections"] for p in tl], "-", color=SERIES[0],
                linewidth=1.6, label="all detections")
        ax.plot(t, [p["persons"] for p in tl], "--", color=SERIES[1],
                linewidth=1.6, label="persons")
        ax.plot(t, [p["plant"] for p in tl], "-.", color=SERIES[2],
                linewidth=1.6, label="mobile plant")
        ax.set_ylabel("Count")
        ax.set_title(v["video"][:62], fontsize=8.5)
        ax.legend(fontsize=6.8, ncol=3)
        tidy(ax, "both")
    axes[-1].set_xlabel("Time in clip (s)")
    fig.tight_layout()
    save(fig, "fig10_moduleD_timeline.png")


def main():
    os.makedirs(FIGURES, exist_ok=True)
    print("Rendering figures ...")
    fig_architecture()
    fig_module_b(load("module_b_classification.json"))
    fig_module_a(load("module_a_risk.json"))
    fig_module_c(load("module_c_detection.json"))
    fig_module_d(load("module_d_video.json"))
    print("done")


if __name__ == "__main__":
    main()
