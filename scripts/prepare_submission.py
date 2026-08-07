"""
Assemble the submission bundle.

The guidelines require the raw data to be submitted alongside the paper. The full
raw corpus is ~432 MB, which is impractical to hand in directly, so the bundle
contains:

  * the paper itself
  * every download URL with its sha256 and retrieval timestamp, so the exact
    inputs can be re-obtained and checked byte for byte
  * a stratified sample of the OSHA records actually used, as a readable CSV
  * the full derived per-image label files for the detection dataset
  * all result JSON files and figures
  * every script needed to reproduce the numbers from scratch

Usage:  python scripts/prepare_submission.py
"""

import json
import os
import shutil
import zipfile

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
SUB = os.path.join(ROOT, "submission")
SAMPLE_N = 25_000
SEED = 42

OSHA_CSV = os.path.join(RAW, "osha_ita_case_detail_2024",
                        "ITA_Case_Detail_Data_2024_through_12-31-2025.csv")


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} TB"


def osha_sample(dest):
    """Stratified sample of the records the severity model consumed."""
    print("  sampling OSHA records ...")
    df = pd.read_csv(OSHA_CSV, encoding="latin-1", low_memory=False)
    df = df[df["incident_outcome"].isin([1, 2, 3, 4])]
    # keep every fatality (there are few and they matter), sample the rest
    deaths = df[df["incident_outcome"] == 1]
    rest = df[df["incident_outcome"] != 1]
    per = max(1, (SAMPLE_N - len(deaths)) // 3)
    parts = [deaths] + [g.sample(n=min(per, len(g)), random_state=SEED)
                        for _, g in rest.groupby("incident_outcome")]
    out = pd.concat(parts).sample(frac=1, random_state=SEED)
    out.to_csv(dest, index=False, encoding="utf-8")
    print(f"    {len(out):,} rows -> {os.path.basename(dest)} "
          f"({human(os.path.getsize(dest))})")
    return len(out), len(df)


def main():
    if os.path.exists(SUB):
        shutil.rmtree(SUB)
    for d in ["raw_data", "results", "figures", "scripts"]:
        os.makedirs(os.path.join(SUB, d), exist_ok=True)

    print("Building submission bundle ...")

    # 1. paper
    # The PDF is the named deliverable; the .docx ships alongside it for editing.
    for f in ["Group2_JournalPaper.pdf", "Group2_JournalPaper.docx", "references.bib"]:
        p = os.path.join(ROOT, "paper", f)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(SUB, f))
            print(f"  + {f}")

    # 2. provenance + data dictionary
    prov_src = os.path.join(RAW, "provenance.json")
    if os.path.exists(prov_src):
        shutil.copy2(prov_src, os.path.join(SUB, "raw_data", "provenance.json"))
    dd = os.path.join(RAW, "osha_ita_data_dictionary.pdf")
    if os.path.exists(dd):
        shutil.copy2(dd, os.path.join(SUB, "raw_data", "OSHA_ITA_Data_Dictionary.pdf"))

    # 3. OSHA sample
    n_sample = n_total = 0
    if os.path.exists(OSHA_CSV):
        n_sample, n_total = osha_sample(
            os.path.join(SUB, "raw_data", "osha_ita_2024_sample.csv"))

    # 4. detection labels (small, fully derived)
    ylabels = os.path.join(ROOT, "data", "processed",
                           "construction_safety_yolo", "labels")
    if os.path.isdir(ylabels):
        zp = os.path.join(SUB, "raw_data", "construction_safety_yolo_labels.zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for split in os.listdir(ylabels):
                sd = os.path.join(ylabels, split)
                if not os.path.isdir(sd):
                    continue
                for f in os.listdir(sd):
                    z.write(os.path.join(sd, f), f"{split}/{f}")
            yml = os.path.join(ROOT, "data", "processed",
                               "construction_safety_yolo", "data.yaml")
            if os.path.exists(yml):
                z.write(yml, "data.yaml")
        print(f"  + detection labels ({human(os.path.getsize(zp))})")

    # 5. results + figures + scripts
    for src, dst in ((os.path.join(ROOT, "results"), "results"),
                     (os.path.join(ROOT, "figures"), "figures")):
        if not os.path.isdir(src):
            continue
        for f in os.listdir(src):
            p = os.path.join(src, f)
            if os.path.isfile(p):
                shutil.copy2(p, os.path.join(SUB, dst, f))
    for f in os.listdir(os.path.join(ROOT, "scripts")):
        if f.endswith(".py"):
            shutil.copy2(os.path.join(ROOT, "scripts", f),
                         os.path.join(SUB, "scripts", f))

    # 6. README
    prov = {}
    if os.path.exists(prov_src):
        with open(prov_src, encoding="utf-8") as f:
            prov = json.load(f)

    lines = [
        "# Group 2 - OCHESAF Journal Paper: data and reproduction package",
        "",
        "Paper: `Group2_JournalPaper.docx` (submit as `Group2_JournalPaper.pdf`).",
        "",
        "## Why this is a sample, not the full corpus",
        "",
        f"The raw corpus totals {human(sum(v.get('bytes',0) for v in prov.values()))} "
        "across the files listed below. Rather than ship that volume, this package "
        "records the exact download URL, byte count and SHA-256 digest of every "
        "file, so any of them can be re-obtained and verified byte for byte. The "
        "OSHA records actually consumed by the severity model are included as a "
        "stratified sample.",
        "",
        "## Source files",
        "",
        "| File | Bytes | SHA-256 (first 16) | Retrieved (UTC) |",
        "|---|---|---|---|",
    ]
    for name, v in sorted(prov.items()):
        lines.append(f"| {name} | {v.get('bytes',0):,} | "
                     f"`{str(v.get('sha256',''))[:16]}` | {v.get('downloaded_utc','')} |")

    lines += [
        "",
        "### Download URLs",
        "",
    ]
    for name, v in sorted(prov.items()):
        lines.append(f"- **{name}**  \n  {v.get('url','')}")

    lines += [
        "",
        "## Contents",
        "",
        "- `raw_data/provenance.json` - URL, bytes, sha256, timestamp for every file",
        f"- `raw_data/osha_ita_2024_sample.csv` - {n_sample:,} of {n_total:,} OSHA "
        "records, stratified by outcome, with all fatalities retained",
        "- `raw_data/OSHA_ITA_Data_Dictionary.pdf` - official field definitions",
        "- `raw_data/construction_safety_yolo_labels.zip` - derived detection labels",
        "- `results/*.json` - every metric reported in the paper",
        "- `figures/*.png` - every figure in the paper",
        "- `scripts/*.py` - full reproduction pipeline",
        "",
        "## Reproducing the results",
        "",
        "```",
        "pip install pandas scikit-learn torch torchvision ultralytics python-docx matplotlib",
        "python scripts/download_data.py           # re-fetch raw data (~432 MB)",
        "python scripts/module_a_risk.py --sample 0",
        "python scripts/module_b_classification.py",
        "python scripts/module_c_detection.py",
        "python scripts/verify_references.py       # re-check every DOI",
        "python scripts/make_figures.py",
        "python scripts/build_paper.py",
        "```",
        "",
        "All runs use a fixed seed of 42. Training was performed on CPU only "
        "(AMD Ryzen 5 3600, 6 cores, no CUDA device).",
        "",
        "## Licences",
        "",
        "- OSHA ITA data: US federal government work, public domain.",
        "- `keremberke/hard-hat-detection`: CC BY 4.0 (Roboflow Universe).",
        "- `keremberke/construction-safety-object-detection`: CC BY 4.0 "
        "(Roboflow Universe).",
    ]
    with open(os.path.join(SUB, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    total = sum(os.path.getsize(os.path.join(dp, f))
                for dp, _, fs in os.walk(SUB) for f in fs)
    print(f"\nBundle at {SUB}")
    print(f"  total size {human(total)}")


if __name__ == "__main__":
    main()
