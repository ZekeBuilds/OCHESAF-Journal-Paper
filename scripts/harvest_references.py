"""
Harvest candidate references from the Crossref REST API.

Nothing here is written from memory. Every candidate is a real Crossref record,
filtered to journal/conference items published 2022-2026 with a DOI. The output
(results/reference_candidates.json) is then hand-screened for topical fit before
anything enters the paper; verify_references.py re-checks the final shortlist.

Usage:  python scripts/harvest_references.py
"""

import json
import os
import time
from collections import OrderedDict

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "reference_candidates.json")

# Polite pool: Crossref asks for a contact address in the User-Agent.
MAILTO = "itsmelancelibao20@gmail.com"
HEADERS = {"User-Agent": f"OCHESAF-JournalPaper/1.0 (mailto:{MAILTO})"}

QUERIES = [
    # 2.1 occupational safety theory
    "Heinrich domino theory accident causation",
    "Swiss cheese model safety accident causation",
    "human factors theory workplace accident",
    "safety climate construction workers",
    # 2.2 AI in safety management
    "machine learning occupational safety accident prediction",
    "deep learning construction safety management",
    "explainable AI safety risk prediction",
    "artificial intelligence occupational health and safety review",
    "predicting workplace injury severity machine learning",
    # 2.3 computer vision
    "YOLOv8 personal protective equipment detection",
    "YOLO helmet detection construction site",
    "deep learning PPE compliance monitoring computer vision",
    "Faster R-CNN construction safety detection",
    "convolutional neural network safety helmet detection",
    "unsafe behaviour recognition construction video",
    # 2.4 IoT / wearables
    "wearable sensors construction worker safety monitoring",
    "IoT environmental monitoring occupational safety",
    "smart personal protective equipment internet of things",
    # methods / metrics
    "class imbalance evaluation metrics machine learning classification",
    "transfer learning image classification industrial inspection",
    "gradient boosting tabular data classification comparison",
    # data source context
    "OSHA injury illness data analysis machine learning",
    "occupational injury severity prediction gradient boosting",
    "construction accident narrative text mining classification",
]


def crossref(query, rows=18):
    params = {
        "query.bibliographic": query,
        "rows": rows,
        "filter": "from-pub-date:2022-01-01,until-pub-date:2026-12-31,has-abstract:true",
        "select": "DOI,title,author,container-title,issued,type,volume,issue,page,publisher,abstract,is-referenced-by-count",
        "sort": "relevance",
        "mailto": MAILTO,
    }
    r = requests.get("https://api.crossref.org/works", params=params,
                     timeout=60, headers=HEADERS)
    r.raise_for_status()
    return r.json()["message"]["items"]


def year_of(item):
    try:
        return item["issued"]["date-parts"][0][0]
    except Exception:
        return None


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    found = OrderedDict()

    for q in QUERIES:
        print(f"\n>>> {q}")
        try:
            items = crossref(q)
        except Exception as e:
            print(f"    FAILED: {type(e).__name__}: {e}")
            continue

        for it in items:
            doi = it.get("DOI")
            yr = year_of(it)
            typ = it.get("type", "")
            if not doi or yr is None:
                continue
            if not (2022 <= yr <= 2026):
                continue
            if typ not in ("journal-article", "proceedings-article", "book-chapter"):
                continue
            title = (it.get("title") or [""])[0].strip()
            if not title:
                continue
            if doi in found:
                found[doi]["queries"].append(q)
                continue

            authors = []
            for a in (it.get("author") or [])[:12]:
                fam, given = a.get("family"), a.get("given")
                if fam:
                    authors.append(f"{fam}, {given}" if given else fam)
            found[doi] = {
                "doi": doi,
                "title": title,
                "authors": authors,
                "venue": (it.get("container-title") or [""])[0],
                "year": yr,
                "type": typ,
                "volume": it.get("volume"),
                "issue": it.get("issue"),
                "page": it.get("page"),
                "publisher": it.get("publisher"),
                "cited_by": it.get("is-referenced-by-count", 0),
                "queries": [q],
            }
            print(f"    [{yr}] {title[:88]}")
        time.sleep(0.6)  # be polite to the API

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(list(found.values()), f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(f"{len(found)} unique candidates (2022-2026, DOI present) -> {OUT}")
    by_year = {}
    for v in found.values():
        by_year[v["year"]] = by_year.get(v["year"], 0) + 1
    print("by year:", dict(sorted(by_year.items())))


if __name__ == "__main__":
    main()
