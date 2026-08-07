"""
Export the paper to PDF via Word COM automation, and report page and word counts
so the >= 6 page requirement can be checked without opening the file.

Usage:  python scripts/export_pdf.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEM = sys.argv[1] if len(sys.argv) > 1 else "Group2_JournalPaper"
DOCX = os.path.join(ROOT, "paper", f"{STEM}.docx")
PDF = os.path.join(ROOT, "paper", f"{STEM}.pdf")

WD_STAT_WORDS = 0
WD_STAT_PAGES = 2
WD_FORMAT_PDF = 17


def main():
    if not os.path.exists(DOCX):
        sys.exit(f"missing {DOCX}; run build_paper.py first")

    try:
        import win32com.client as win32
    except ImportError:
        print("pywin32 not installed; installing ...")
        os.system(f'"{sys.executable}" -m pip install --quiet pywin32')
        import win32com.client as win32

    word = win32.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = False
    try:
        doc = word.Documents.Open(DOCX, False, True)
        doc.Repaginate()
        pages = doc.ComputeStatistics(WD_STAT_PAGES)
        words = doc.ComputeStatistics(WD_STAT_WORDS)
        doc.SaveAs(PDF, FileFormat=WD_FORMAT_PDF)
        doc.Close(0)
    finally:
        word.Quit()

    size_mb = os.path.getsize(PDF) / 1e6
    print(f"Exported {PDF}  ({size_mb:.2f} MB)")
    print(f"  pages : {pages}")
    print(f"  words : {words:,}")
    print(f"  REQUIREMENT >= 6 pages: {'PASS' if pages >= 6 else 'FAIL'}")


if __name__ == "__main__":
    main()
