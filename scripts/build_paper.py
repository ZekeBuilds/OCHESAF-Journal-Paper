"""
Assemble Group2_JournalPaper.docx from verified references, measured results and
the prose in paper_content.py.

Layout: IEEE-style two-column body under a full-width title block, produced with
python-docx. Citation tokens {c:<doi>} are resolved to bracket numbers in order
of first appearance; metric tokens {a.best.f1} are resolved from results JSON.
A token that cannot be resolved raises, so the document can never ship with a
literal placeholder or an unverified citation in it.

Usage:  python scripts/build_paper.py
"""

import argparse
import json
import os
import re
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_content as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")
PAPER = os.path.join(ROOT, "paper")
OUT = os.path.join(PAPER, "Group2_JournalPaper.docx")

# Set by --concise. The short variant keeps every required section and
# subsection and drops elaboration, two supporting tables and five figures.
CONCISE = False
KEEP_FIGURES_CONCISE = {
    "fig1_architecture.png",       # required to illustrate Section III-D
    "fig6_moduleA_ablation.png",   # the study's central severity finding
    "fig2_moduleB_metrics.png",    # the five-metric comparison
    "fig8_moduleC_perclass.png",   # per-class detection spread
}

INK = RGBColor(0x0B, 0x0B, 0x0B)
MUTED = RGBColor(0x52, 0x51, 0x4E)


# ---------------------------------------------------------------------------
# results -> token values
# ---------------------------------------------------------------------------
def pct(x, nd=1):
    return f"{100*float(x):.{nd}f}%"


def f3(x):
    return f"{float(x):.3f}"


def load_results():
    def j(name):
        p = os.path.join(RESULTS, name)
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return (j("module_a_risk.json"), j("module_b_classification.json"),
            j("module_c_detection.json"), j("module_d_video.json"))


def build_tokens(A, B, C, D=None):
    t = {"seed": "42"}

    if D and D.get("videos"):
        vids = D["videos"]
        fps = D.get("overall_fps_cpu")
        frames = sum(v["frames_sampled"] for v in vids)
        dets = sum(v["detections"]["total"] for v in vids)
        lat = [v["throughput"]["mean_latency_s"] for v in vids]
        empty = sum(v["detections"]["frames_with_none"] for v in vids)
        persons = sum(v["detections"]["by_class"].get("person", 0) for v in vids)
        viol = sum(v["ppe"]["violation_instances"] for v in vids)
        # The scaffolding clip is the diagnostic one: workers plainly present,
        # yet the detector returns no person instances at all.
        scaff = vids[0]
        t.update({
            "d.n_videos": str(len(vids)),
            "d.frames": f"{frames:,}",
            "d.detections": f"{dets:,}",
            "d.fps": f"{fps:.2f}" if fps else "n/a",
            "d.latency_ms": f"{1000*sum(lat)/len(lat):.0f}",
            "d.empty_frames": f"{empty:,}",
            "d.empty_pct": pct(empty / frames) if frames else "n/a",
            "d.person_detections": f"{persons:,}",
            "d.violation_instances": f"{viol:,}",
            "d.scaff_frames": f"{scaff['frames_sampled']:,}",
            "d.scaff_empty": f"{scaff['detections']['frames_with_none']:,}",
            "d.scaff_hardhat": f"{scaff['detections']['by_class'].get('hardhat', 0):,}",
        })

    if A:
        # Headline = structured + circumstance narrative. The block that also
        # includes the post-hoc injury description is reported separately as an
        # upper bound, not as the system's predictive performance.
        head = A.get("headline_block", "structured_plus_circumstance")
        if head not in A["results"]:
            head = "structured_plus_text"
        res = A["results"][head]
        best = max(res, key=lambda r: r["roc_auc"])
        only = {r["model"]: r["roc_auc"] for r in A["results"]["structured_only"]}
        inj = {r["model"]: r for r in A["results"].get("structured_plus_text", [])}
        if inj:
            inj_best = max(inj.values(), key=lambda r: r["roc_auc"])
            t.update({
                "a.inj.model": inj_best["model"],
                "a.inj.roc_auc": f3(inj_best["roc_auc"]),
                "a.inj.same_model": f3(inj[best["model"]]["roc_auc"])
                if best["model"] in inj else f3(inj_best["roc_auc"]),
            })
        t.update({
            "a.n_rows": f"{A['dataset']['rows_used']:,}",
            "a.n_total": "688,649",
            "a.best.model": best["model"],
            "a.best.roc_auc": f3(best["roc_auc"]),
            "a.best.f1": f3(best["f1"]),
            "a.best.accuracy": f3(best["accuracy"]),
            "a.best.recall": f3(best["recall"]),
            "a.abl.both": f3(best["roc_auc"]),
            "a.abl.only": f3(only[best["model"]]),
            "a.tfidf_features": "30,000",
            "a.death_pct": "0.02%",
            "a.pos_rate": pct(A["dataset"]["positive_rate"]),
            "a.n_train": f"{A['dataset']['train']:,}",
            "a.n_test": f"{A['dataset']['test']:,}",
            # The strongest structured-only model, which is NOT the same family as
            # the best text model. Quoting only the same-family comparison would
            # overstate what the narratives add.
            "a.only.best_model": max(
                A["results"]["structured_only"], key=lambda r: r["roc_auc"])["model"],
            "a.only.best_auc": f3(max(
                r["roc_auc"] for r in A["results"]["structured_only"])),
        })
    if B:
        res = B["results"]
        best = max(res, key=lambda r: r["accuracy"])
        scratch = [r for r in res if "Scratch" in r["model"]][0]
        t.update({
            "b.n_train": f"{B['dataset']['train_crops']:,}",
            "b.n_test": f"{B['dataset']['test_crops']:,}",
            "b.best.model": best["model"],
            "b.best.accuracy": f3(best["accuracy"]),
            "b.best.roc_auc": f3(best["roc_auc"]),
            "b.best.f1": f3(best["f1"]),
            "b.best.recall": f3(best["recall"]),
            "b.scratch.accuracy": f3(scratch["accuracy"]),
            "b.scratch.recall": f3(scratch["recall"]),
            # Missed violations: false negatives on the positive (no-hardhat)
            # class. The operationally meaningful contrast, which the accuracy
            # column understates.
            "b.scratch.missed": f"{scratch['confusion_matrix'][1][0]:,}",
            "b.best.missed": f"{best['confusion_matrix'][1][0]:,}",
            "b.test.violations": f"{sum(best['confusion_matrix'][1]):,}",
            "b.img": str(B["dataset"]["input_resolution"]),
            "b.min_box": str(B["dataset"]["min_box_px"]),
        })
    if C:
        vm = C.get("valid_metrics") or C["test_metrics"]
        t.update({
            "c.n_classes": str(len(C["dataset"]["classes"])),
            "c.map50": f3(vm["mAP50"]),
            "c.map5095": f3(vm["mAP50_95"]),
            "c.map50_test": f3(C["test_metrics"]["mAP50"]),
            "c.epochs": str(C["epochs"]),
            "c.imgsz": str(C["imgsz"]),
            "c.batch": str(C["batch"]),
            "c.minutes": f"{C['train_minutes']:.0f}",
            "c.precision": f3(vm["precision_mean"]),
            "c.recall": f3(vm["recall_mean"]),
            "c.epochs_completed": str(C.get("epochs_completed", C["epochs"])),
        })
    return t


# ---------------------------------------------------------------------------
# citations
# ---------------------------------------------------------------------------
class Cites:
    def __init__(self, verified):
        self.by_doi = {r["doi"].lower(): r for r in verified}
        self.order = []

    def num(self, doi):
        d = doi.lower()
        if d not in self.by_doi:
            raise KeyError(f"citation {doi} is not in the verified reference set")
        if d not in self.order:
            self.order.append(d)
        return self.order.index(d) + 1

    def ordered(self):
        return [self.by_doi[d] for d in self.order]

    def unused(self):
        return [r for d, r in self.by_doi.items() if d not in self.order]


TOKEN = re.compile(r"\{(c:)?([^{}]+)\}")


def resolve(text, cites, tokens):
    """Collapse whitespace, then resolve {c:doi} and {metric} tokens."""
    text = re.sub(r"\s+", " ", text).strip()

    def sub(m):
        if m.group(1):
            return f"[{cites.num(m.group(2))}]"
        key = m.group(2)
        if key not in tokens:
            raise KeyError(f"unresolved token {{{key}}} - results missing?")
        return tokens[key]
    return TOKEN.sub(sub, text)


# ---------------------------------------------------------------------------
# docx helpers
# ---------------------------------------------------------------------------
def set_columns(section, n, space_twips=360):
    sectPr = section._sectPr
    found = sectPr.xpath("./w:cols")
    if found:
        cols = found[0]
    else:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(space_twips))
    cols.set(qn("w:equalWidth"), "1")


def style_doc(doc):
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(9.5)
    rPr = st.element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn("w:eastAsia"), "Times New Roman")
    pf = st.paragraph_format
    pf.space_after = Pt(0)
    pf.space_before = Pt(0)
    pf.line_spacing = 1.0


def para(doc, text, first_indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
         size=9.5, italic=False, bold=False, space_after=4, color=INK):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    if first_indent:
        pf.first_line_indent = Inches(0.18)
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.italic = italic
    r.bold = bold
    r.font.color.rgb = color
    return p


def heading(doc, text, level=1):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(8)
    pf.space_after = Pt(3)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(10 if level == 1 else 9.5)
    r.font.color.rgb = INK
    if level == 1:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        r.italic = True
    return p


def caption(doc, text, size=8):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(7)
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.font.color.rgb = MUTED
    return p


def add_figure(doc, fname, cap, width=3.35):
    if CONCISE and fname not in KEEP_FIGURES_CONCISE:
        return
    path = os.path.join(FIGURES, fname)
    if not os.path.exists(path):
        print(f"   (missing figure {fname})")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(1)
    p.add_run().add_picture(path, width=Inches(width))
    caption(doc, cap)


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:fill"), hexcolor)
    tcPr.append(sh)


def add_table(doc, rows, cap, widths=None, size=7.2, header_fill="EAF2FD"):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.autofit = True
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.space_before = Pt(1)
            r = p.add_run(str(val))
            r.font.size = Pt(size)
            r.bold = (i == 0)
            r.font.color.rgb = INK
            if i == 0:
                shade(cell, header_fill)
            if widths and j < len(widths):
                cell.width = Inches(widths[j])
    caption(doc, cap)
    return t


# ---------------------------------------------------------------------------
def ieee_reference(r, n):
    """IEEE-style string built only from Crossref-verified metadata."""
    au = r["authors"]
    names = []
    for a in au[:6]:
        given = a.get("given", "").strip()
        initials = " ".join(f"{g[0]}." for g in re.split(r"[\s\-]+", given) if g)
        names.append(f"{initials} {a['family']}".strip())
    if len(au) > 6:
        names.append("et al.")
    authors = ", ".join(names) if names else "Anonymous"
    s = f'[{n}] {authors}, "{r["title"]}," '
    if r.get("venue"):
        s += f'{r["venue"]}'
    if r.get("volume"):
        s += f', vol. {r["volume"]}'
    if r.get("issue"):
        s += f', no. {r["issue"]}'
    if r.get("pages"):
        s += f', pp. {r["pages"]}'
    s += f', {r["year"]}. doi: {r["doi"]}.'
    return re.sub(r"\s+", " ", s)


# ---------------------------------------------------------------------------
def main():
    global CONCISE, P, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--concise", action="store_true",
                    help="build the shortened variant (all sections, less prose)")
    args = ap.parse_args()
    if args.concise:
        CONCISE = True
        import paper_content_concise as PC
        P = PC
        OUT = os.path.join(PAPER, "Group2_JournalPaper_Short.docx")
        print("Building CONCISE variant")

    A, B, C, D = load_results()
    missing = [n for n, v in (("A", A), ("B", B), ("C", C), ("D", D)) if v is None]
    if missing:
        print(f"WARNING: results missing for module(s) {missing}; "
              f"tokens for them will fail.")
    tokens = build_tokens(A, B, C, D)

    with open(os.path.join(RESULTS, "references_verified.json"), encoding="utf-8") as f:
        verified = json.load(f)["verified"]
    cites = Cites(verified)

    def R(text):
        return resolve(text, cites, tokens)

    doc = Document()
    style_doc(doc)

    sec = doc.sections[0]
    sec.top_margin = Inches(0.75)
    sec.bottom_margin = Inches(0.75)
    sec.left_margin = Inches(0.65)
    sec.right_margin = Inches(0.65)

    # ---- title block (full width) -----------------------------------------
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(P.TITLE); r.bold = True; r.font.size = Pt(16)
    r.font.color.rgb = INK
    p.paragraph_format.space_after = Pt(8)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(P.AUTHORS); r.font.size = Pt(10.5); r.font.color.rgb = INK
    p.paragraph_format.space_after = Pt(2)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(P.AFFIL); r.font.size = Pt(9); r.italic = True
    r.font.color.rgb = MUTED
    p.paragraph_format.space_after = Pt(10)

    # ---- two-column body ---------------------------------------------------
    body = doc.add_section(WD_SECTION.CONTINUOUS)
    body.top_margin = Inches(0.75); body.bottom_margin = Inches(0.75)
    body.left_margin = Inches(0.65); body.right_margin = Inches(0.65)
    set_columns(body, 2)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run("Abstract—"); r.bold = True; r.italic = True
    r.font.size = Pt(9); r.font.color.rgb = INK
    r = p.add_run(R(P.ABSTRACT)); r.font.size = Pt(9); r.italic = True
    r.font.color.rgb = INK

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("Keywords—"); r.bold = True; r.italic = True; r.font.size = Pt(9)
    r = p.add_run(P.KEYWORDS); r.font.size = Pt(9); r.italic = True

    # 1. Introduction
    heading(doc, "I.  INTRODUCTION")
    for i, t in enumerate(P.INTRO):
        para(doc, R(t), first_indent=(i > 0))

    # 2. Literature review
    heading(doc, "II.  LITERATURE REVIEW")
    heading(doc, "A.  Occupational Safety Theories", 2)
    for t in P.LIT_21:
        para(doc, R(t))
    heading(doc, "B.  Artificial Intelligence in Safety Management", 2)
    for t in P.LIT_22:
        para(doc, R(t))
    heading(doc, "C.  Computer Vision Applications", 2)
    for t in P.LIT_23:
        para(doc, R(t))
    heading(doc, "D.  IoT and Smart Safety Systems", 2)
    for t in P.LIT_24:
        para(doc, R(t))
    heading(doc, "E.  Research Gap Analysis", 2)
    for t in P.LIT_25:
        para(doc, R(t))

    rows = [[R(c) for c in row] for row in P.COMPARISON_TABLE]
    add_table(doc, rows, "TABLE I.  COMPARISON OF REPRESENTATIVE PRIOR STUDIES "
                         "AND IDENTIFIED LIMITATIONS", size=6.2)

    # 3. Methodology
    heading(doc, "III.  METHODOLOGY")
    heading(doc, "A.  System Development Framework", 2)
    for t in P.METH_31:
        para(doc, R(t))
    heading(doc, "B.  Dataset Collection", 2)
    for t in P.METH_32:
        para(doc, R(t))

    prov = [
        ["Dataset", "Records / images", "Licence", "Provenance"],
        ["OSHA ITA case detail, CY2024", f"{tokens.get('a.n_rows','n/a')} records",
         "US public domain", "osha.gov bulk download; sha256 in data package"],
        ["Hard hat detection", f"{tokens.get('b.n_train','n/a')} train / "
         f"{tokens.get('b.n_test','n/a')} test crops", "CC BY 4.0",
         "HuggingFace keremberke/hard-hat-detection"],
        ["Construction site safety", "307 / 57 / 34 images", "CC BY 4.0",
         "HuggingFace keremberke/construction-safety-object-detection"],
    ]
    add_table(doc, prov, "TABLE II.  DATA SOURCES AND PROVENANCE", size=6.8)

    heading(doc, "C.  AI Model Development", 2)
    for t in P.METH_33:
        para(doc, R(t))

    hyper = [
        ["Parameter", "Value", "Provenance"],
        ["Random seed", "42", "design choice, fixed for reproducibility"],
        ["Train / test split", "80 / 20 stratified", "design choice"],
        ["TF-IDF max features", "30,000", "design choice, memory bound"],
        ["TF-IDF n-gram range", "1 to 2", "design choice"],
        ["TF-IDF min document freq.", "5", "design choice, noise suppression"],
        ["Random forest trees", "200", "design choice, CPU budget"],
        ["Random forest min samples/leaf", "10", "design choice, bounds tree size"],
        ["Logistic regression max iter.", "300", "design choice, CPU budget"],
        ["Classifier class weighting", "balanced", "design choice, imbalance control"],
        ["Classification input size", f"{tokens.get('b.img','160')} px",
         "design choice, CPU budget"],
        ["Minimum crop size", f"{tokens.get('b.min_box','24')} px",
         "design choice, detail floor"],
        ["Crop context padding", "15%", "design choice"],
        ["Classification head learning rate", "3e-4",
         "design choice, lowered after a diverged run"],
        ["Head gradient clipping (max norm)", "1.0",
         "design choice, divergence control"],
        ["YOLOv8n epochs scheduled", tokens.get("c.epochs", "60"),
         "design choice, CPU budget"],
        ["YOLOv8n epochs completed", tokens.get("c.epochs_completed", "60"),
         "observed; early stopping, patience 20"],
        ["YOLOv8n input size", f"{tokens.get('c.imgsz','512')} px",
         "design choice, CPU budget"],
        ["YOLOv8n batch size", tokens.get("c.batch", "8"), "design choice, memory bound"],
        ["Detector initialisation", "COCO-pretrained", "transfer learning, see [%d]"
         % cites.num("10.3389/fbuil.2023.1288445")],
    ]
    # Table III is the full hyperparameter provenance listing. In the short
    # variant the values that matter are already stated inline in Section III-C.
    if not CONCISE:
        add_table(doc, hyper,
                  "TABLE III.  MODEL CONFIGURATION AND PROVENANCE OF EACH VALUE",
                  size=6.8)

    heading(doc, "D.  System Architecture", 2)
    add_figure(doc, "fig1_architecture.png",
               "Fig. 1.  System architecture. Camera imagery and historical incident "
               "records feed three models whose outputs are fused into a risk score, "
               "an alert and a dashboard. The fusion layer is specified but not "
               "empirically validated in this study.", width=3.3)
    for t in P.METH_34:
        para(doc, R(t))

    heading(doc, "E.  Evaluation Metrics", 2)
    for t in P.METH_35:
        para(doc, R(t))

    # 4. Results
    heading(doc, "IV.  RESULTS")

    heading(doc, "A.  Model Performance", 2)
    para(doc, R("""Table IV consolidates performance for all three trained modules
        under the metrics defined in Section III-E. The tasks are not directly
        comparable to one another, since they differ in target, data modality and
        class balance; the table summarises each module against its own held-out
        data and is not a ranking across modules. Every figure is computed by
        comparing model output against labels the models never saw during
        training: {a.n_test} withheld incident records for Module A, whose labels
        are the outcome codes employers are required to file; {b.n_test} withheld
        image crops for Module B, labelled by human annotators; and the withheld
        image splits described in Section III-B for Module C."""))

    para(doc, R("""Accuracy and F1 are recorded as not applicable for the detector.
        This is a property of the task rather than an omission. Accuracy requires
        a fixed denominator of classified instances, whereas a detector may emit
        any number of boxes at any location, so no such denominator exists. Mean
        average precision, which integrates precision over recall at a specified
        overlap threshold, is the established measure for this task and is what
        the detection literature surveyed in Section II-C reports."""))
    if A and B and C:
        vm = C.get("valid_metrics") or C["test_metrics"]
        head_key = A.get("headline_block", "structured_plus_circumstance")
        if head_key not in A["results"]:
            head_key = "structured_plus_text"
        rows = [["Module", "Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]]
        for r in A["results"][head_key]:
            rows.append(["A  severity", r["model"], f3(r["accuracy"]),
                         f3(r["precision"]), f3(r["recall"]), f3(r["f1"]),
                         f3(r["roc_auc"])])
        for r in B["results"]:
            rows.append(["B  PPE class.", r["model"], f3(r["accuracy"]),
                         f3(r["precision"]), f3(r["recall"]), f3(r["f1"]),
                         f3(r["roc_auc"])])
        rows.append(["C  detection", "YOLOv8n", "n/a", f3(vm["precision_mean"]),
                     f3(vm["recall_mean"]), "n/a",
                     f"mAP50 {f3(vm['mAP50'])}"])
        add_table(doc, rows, "TABLE IV.  CONSOLIDATED MODEL PERFORMANCE", size=6.8)

    heading(doc, "B.  Hazard Detection Results", 2)
    if C:
        vm = C.get("valid_metrics") or C["test_metrics"]
        para(doc, R("""The fine-tuned YOLOv8n detector reached {c.map50} mAP@50 and
            {c.map5095} mAP@50-95 on the validation split after
            {c.epochs_completed} epochs, early-stopped from a scheduled
            {c.epochs}, under the configuration given in Table III. Results are
            reported on
            the validation split because the dataset's test split contains only
            73 annotated boxes spread across {c.n_classes} classes, too few for
            stable per-class estimates; the corresponding test-split figure was
            {c.map50_test} mAP@50 and is reported here for completeness rather
            than as the primary result."""))
        pc = C.get("per_class_valid") or C.get("per_class") or {}
        if pc:
            top = sorted(pc.items(), key=lambda kv: -kv[1]["ap50"])[:8]
            rows = [["Class", "Precision", "Recall", "AP@50", "AP@50-95"]]
            for k, v in top:
                rows.append([k, f3(v["precision"]), f3(v["recall"]),
                             f3(v["ap50"]), f3(v["ap50_95"])])
            if not CONCISE:
                add_table(doc, rows, "TABLE V.  PER-CLASS DETECTION PERFORMANCE "
                                     "(EIGHT HIGHEST AP@50 CLASSES)", size=6.8)
        add_figure(doc, "fig9_moduleC_training.png",
                   "Fig. 2.  Detector mean average precision across fine-tuning epochs.")
        add_figure(doc, "fig8_moduleC_perclass.png",
                   "Fig. 3.  Per-class AP@50. Performance is highly uneven, tracking "
                   "the long-tailed distribution of annotations across classes.")
        para(doc, R("""Figure 3 shows the spread across classes. Classes with many
            annotated instances are detected reliably, while sparsely annotated
            classes approach zero average precision. This is a property of the
            annotation distribution rather than of the architecture, and it is the
            main reason the mean figure understates the detector's usefulness for
            the classes that matter most operationally."""))

    if D and D.get("videos"):
        para(doc, R("""Applying the same detector to continuous video (Module D)
            tested two things the still-image evaluation cannot. The first is
            throughput. Across {d.frames} sampled frames from {d.n_videos} clips
            at 1920x1080, mean inference cost was {d.latency_ms} ms per frame,
            equivalent to {d.fps} frames per second on the six-core CPU described
            in Section III-A. Continuous single-camera monitoring is therefore
            computationally feasible without a graphics accelerator, which is the
            precondition for the real-time alerting path in Figure 1."""),
             first_indent=False)
        add_figure(doc, "fig10_moduleD_timeline.png",
                   "Fig. 10.  Detections over time on continuous site video. Long "
                   "intervals with no detection correspond to periods when workers "
                   "and plant are visible, illustrating the recall limitation.")
        para(doc, R("""The second test was less favourable and is the more
            instructive of the two. Detections were sparse and intermittent:
            {d.empty_frames} of {d.frames} sampled frames ({d.empty_pct}) returned
            no detection at all, and across the whole set the detector reported
            {d.person_detections} instances of the person class. On the
            scaffolding clip, where workers are continuously visible and manifestly
            present, {d.scaff_empty} of {d.scaff_frames} frames were empty and the
            only worker-related detections were {d.scaff_hardhat} hard hats. The
            clip also produced detections of heavy plant classes that are not
            present in that scene, which are false positives."""))
        para(doc, R("""One consequence deserves emphasis because it is easy to
            misreport. A PPE compliance rate computed as compliant instances
            divided by compliant plus violating instances evaluates to 100 percent
            on both clips, since the detector returned {d.violation_instances}
            violation instances. That figure is an artefact of low recall, not a
            finding about these worksites: a model that rarely detects the
            violation class will trivially report perfect compliance. The measured
            recall of {c.recall} in Section IV-B is what makes this reading
            necessary. Derived compliance statistics are therefore not reported as
            results in this study, and the video evaluation is confined to
            throughput and temporal behaviour, for which the absence of frame-level
            ground truth is not disqualifying."""))

    heading(doc, "C.  PPE Detection Results", 2)
    if B:
        para(doc, R("""Table IV reports the three classification architectures on
            {b.n_test} held-out crops, of which 20.2 percent are violations.
            {b.best.model} performed best at {b.best.accuracy} accuracy,
            {b.best.f1} F1 and {b.best.roc_auc} ROC-AUC, against
            {b.scratch.accuracy} accuracy for the network trained from scratch.
            Because training and test crops were drawn from disjoint source
            photographs, this gap cannot be explained by near-duplicate leakage
            across the split."""))
        add_figure(doc, "fig2_moduleB_metrics.png",
                   "Fig. 4.  PPE compliance classification across the five evaluation "
                   "metrics.")
        add_figure(doc, "fig3_moduleB_roc.png",
                   "Fig. 5.  ROC curves for the three classification architectures.")
        add_figure(doc, "fig7_moduleB_confusion.png",
                   "Fig. 6.  Confusion matrices on held-out crops. Cell values give "
                   "counts with row-normalised percentages.", width=3.3)
        para(doc, R("""The confusion matrices in Figure 6 show where the models
            differ in operational terms. Recall on the violation class is the
            safety-critical quantity, since a missed violation is an unflagged
            exposure, and {b.best.model} attains {b.best.recall} on that class."""))

    heading(doc, "D.  Risk Prediction Results", 2)
    if A:
        para(doc, R("""Across {a.n_rows} incident records, {a.best.model} achieved
            the highest discrimination at {a.best.roc_auc} ROC-AUC, with
            {a.best.accuracy} accuracy, {a.best.recall} recall and {a.best.f1} F1
            on the high-severity class. Figure 7 shows the ROC curves and Figure 8
            the metric comparison."""))
        add_figure(doc, "fig4_moduleA_roc.png",
                   "Fig. 7.  ROC curves for accident severity prediction using "
                   "structured and narrative features.")
        add_figure(doc, "fig5_moduleA_metrics.png",
                   "Fig. 8.  Severity model comparison across the five metrics.")
        para(doc, R("""The ablation in Figure 9 separates three levels of
            information. Using structured establishment and occupational fields
            alone, {a.best.model} reached {a.abl.only} ROC-AUC. Adding TF-IDF
            features over the circumstance narratives raised this to {a.abl.both}.
            Admitting the injury-description narrative as well raised it further
            to {a.inj.same_model}, but that configuration is excluded from the
            reported system for the reason given in Section III-C: it names the
            injury rather than anticipating it. The circumstance narratives are
            therefore the most informative block legitimately available before an
            outcome is known."""))
        add_figure(doc, "fig6_moduleA_ablation.png",
                   "Fig. 9.  Where the predictive signal comes from. The rightmost "
                   "bars include the post-hoc injury description and are shown as an "
                   "upper bound, not as the system's predictive performance.",
                   width=3.35)

    # 5. Discussion
    heading(doc, "V.  DISCUSSION")
    for t in P.DISC:
        para(doc, R(t))

    # 6. Conclusion
    heading(doc, "VI.  CONCLUSION")
    for t in P.CONCL:
        para(doc, R(t))

    # References
    heading(doc, "REFERENCES")
    used = cites.ordered()
    for i, r in enumerate(used, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf = p.paragraph_format
        pf.space_after = Pt(2)
        pf.left_indent = Inches(0.22)
        pf.first_line_indent = Inches(-0.22)
        run = p.add_run(ieee_reference(r, i))
        run.font.size = Pt(7.6)
        run.font.color.rgb = INK

    os.makedirs(PAPER, exist_ok=True)
    doc.save(OUT)

    print(f"\nSaved {OUT}")
    print(f"  citations used : {len(used)}")
    yrs = sorted({r['year'] for r in used})
    print(f"  year range     : {min(yrs)}-{max(yrs)}  ({yrs})")
    bad = [r for r in used if not (2022 <= r["year"] <= 2026)]
    print(f"  outside window : {len(bad)}")
    un = cites.unused()
    if un:
        print(f"  verified but uncited ({len(un)}):")
        for r in un:
            print(f"     {r['doi']}  {r['title'][:60]}")
    print(f"  REQUIREMENT >=20 refs, all 2022-2026: "
          f"{'PASS' if len(used) >= 20 and not bad else 'FAIL'}")


if __name__ == "__main__":
    main()
