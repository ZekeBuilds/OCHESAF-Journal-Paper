#!/usr/bin/env bash
# Full pipeline, start to finish. Run from the repository root:
#
#     bash scripts/run_all.sh
#
# Expect roughly 2-3 hours on a 6-core CPU with no GPU.
#
# IMPORTANT: the stages run strictly one at a time, on purpose. Running the
# modules concurrently on 6 cores caused memory pressure that paged the detector
# out and slowed it from 1.6 to 24.7 seconds per iteration.
#
# Every module checkpoints, so if the machine dies mid-run just start this again:
#   A snapshots after each feature block
#   B checkpoints each epoch, caches backbone features, skips finished models
#   C resumes from weights/last.pt
# After any unclean shutdown, run scripts/verify_integrity.py first.

set -u
cd "$(dirname "$0")/.." || exit 1

run () {
  echo
  echo "########## $1 ##########"
  shift
  "$@"
  echo "EXIT=$?"
}

run "DATA: download everything (~432 MB)" \
    python -u scripts/download_data.py

run "MODULE A: accident severity, three feature blocks" \
    python -u scripts/module_a_risk.py --sample 0

run "MODULE B: PPE classification, three architectures" \
    python -u scripts/module_b_classification.py --epochs 12 --head-epochs 30

run "MODULE C: YOLOv8n detection" \
    python -u scripts/module_c_detection.py --epochs 60 --imgsz 512 --batch 8

run "MODULE D: video throughput and temporal analysis" \
    python -u scripts/module_d_video.py --fps 1.0 --max-frames 240

run "REFERENCES: re-verify every DOI against Crossref" \
    python -u scripts/verify_references.py

run "FIGURES"   python -u scripts/make_figures.py
run "PAPER"     python -u scripts/build_paper.py
run "PDF"       python -u scripts/export_pdf.py
run "BUNDLE"    python -u scripts/prepare_submission.py
run "INTEGRITY" python -u scripts/verify_integrity.py

echo
echo "PIPELINE_COMPLETE"
