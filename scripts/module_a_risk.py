"""
Module A: accident severity (risk) prediction from OSHA ITA case-detail records.

Task
----
Binary classification of recorded workplace incidents into

    high severity  : incident_outcome in {1 death, 2 days away from work}
    lower severity : incident_outcome in {3 job transfer/restriction, 4 other recordable}

The binary reformulation follows common practice in accident-severity modelling,
where the fully multi-class problem is dominated by the rarest class (deaths are
~0.02% of records here) and a clinically meaningful "did this cost the worker
time away from work" split is more actionable for prevention.

Feature blocks
--------------
  structured : industry (NAICS 2-digit), occupation (SOC major group),
               establishment size band, establishment type, incident type,
               employees, hours worked, month, shift hour, hours into shift
  narrative  : TF-IDF over the concatenated free-text incident narratives

IMPORTANT leakage control: dafw_num_away / djtr_num_tr are the day counts that
*define* the outcome, and date_of_death likewise. They are excluded from the
feature set. So are the OIICS *_pred fields, which are model-generated rather
than observed.

Models compared: Logistic Regression, Random Forest, Histogram Gradient Boosting.
Metrics: accuracy, precision, recall, F1, ROC-AUC (matches protocol section 3.5).

Usage:  python scripts/module_a_risk.py [--sample N]
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve,
                             precision_recall_curve, average_precision_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "data", "raw", "osha_ita_case_detail_2024",
                   "ITA_Case_Detail_Data_2024_through_12-31-2025.csv")
RESULTS = os.path.join(ROOT, "results")
PROCESSED = os.path.join(ROOT, "data", "processed")
SEED = 42

# Circumstance narratives describe how the incident arose. They are legitimately
# available before an outcome is known.
CIRCUMSTANCE_COLS = ["NEW_NAR_WHAT_HAPPENED", "NEW_NAR_BEFORE_INCIDENT",
                     "NEW_NAR_OBJECT_SUBSTANCE", "NEW_INCIDENT_LOCATION"]
# The injury description records what the worker actually suffered. It is written
# after the fact and encodes severity almost directly ("amputation", "fracture"),
# so a model using it is classifying a completed report rather than predicting
# risk. It is isolated in its own feature block for exactly that reason.
OUTCOME_NARRATIVE_COLS = ["NEW_NAR_INJURY_ILLNESS"]
NARRATIVE_COLS = CIRCUMSTANCE_COLS + OUTCOME_NARRATIVE_COLS

USECOLS = ["incident_outcome", "naics_code", "soc_code", "size", "establishment_type",
           "type_of_incident", "annual_average_employees", "total_hours_worked",
           "date_of_incident", "time_started_work", "time_of_incident",
           "job_description"] + NARRATIVE_COLS


def parse_hhmm(s):
    """'15:30' -> 15.5 hours. Returns NaN on anything unparseable."""
    out = pd.to_datetime(s, format="%H:%M", errors="coerce")
    return out.dt.hour + out.dt.minute / 60.0


def load(sample=None):
    print(f"Reading {os.path.basename(CSV)} ...")
    df = pd.read_csv(CSV, usecols=lambda c: c in USECOLS,
                     encoding="latin-1", low_memory=False)
    print(f"  {len(df):,} rows loaded")

    df = df[df["incident_outcome"].isin([1, 2, 3, 4])].copy()
    df["y"] = df["incident_outcome"].isin([1, 2]).astype(int)

    if sample and sample < len(df):
        df = df.sample(n=sample, random_state=SEED).reset_index(drop=True)
        print(f"  sampled down to {len(df):,} rows")

    # --- engineered structured features -------------------------------------
    df["naics2"] = (df["naics_code"].astype(str).str.zfill(6).str[:2])
    df["soc2"] = df["soc_code"].astype(str).str.strip().str[:2]
    df["soc2"] = df["soc2"].where(df["soc2"].str.match(r"^\d{2}$"), "unk")

    dt = pd.to_datetime(df["date_of_incident"], errors="coerce", format="mixed")
    df["month"] = dt.dt.month
    df["dayofweek"] = dt.dt.dayofweek

    start_h = parse_hhmm(df["time_started_work"])
    inc_h = parse_hhmm(df["time_of_incident"])
    df["incident_hour"] = inc_h
    # hours elapsed into the shift, wrapping overnight shifts
    delta = inc_h - start_h
    df["hours_into_shift"] = np.where(delta < 0, delta + 24, delta)

    df["log_hours"] = np.log1p(df["total_hours_worked"].clip(lower=0))
    df["log_employees"] = np.log1p(df["annual_average_employees"].clip(lower=0))

    # --- narrative text -----------------------------------------------------
    for c in NARRATIVE_COLS + ["job_description"]:
        if c not in df.columns:
            df[c] = ""
    df["narrative_circ"] = (df[CIRCUMSTANCE_COLS + ["job_description"]]
                            .fillna("").agg(" ".join, axis=1).str.lower().str.strip())
    df["narrative"] = (df[NARRATIVE_COLS + ["job_description"]]
                       .fillna("").agg(" ".join, axis=1).str.lower().str.strip())

    print(f"  class balance: high={df['y'].mean():.3%} (n={int(df['y'].sum()):,})"
          f"  lower={1-df['y'].mean():.3%}")
    return df


CAT = ["naics2", "soc2", "size", "establishment_type", "type_of_incident",
       "month", "dayofweek"]
NUM = ["log_hours", "log_employees", "incident_hour", "hours_into_shift"]


def build_matrices(tr, te, use_text=True, text_col="narrative", max_features=30000):
    """Return (Xtr, Xte, feature_names). Fitted only on train to avoid leakage."""
    pre = ColumnTransformer([
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=20, sparse_output=True)),
        ]), CAT),
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), NUM),
    ])
    Xtr = pre.fit_transform(tr)
    Xte = pre.transform(te)
    names = list(pre.get_feature_names_out())

    if use_text:
        tfidf = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2),
                                min_df=5, sublinear_tf=True, strip_accents="unicode")
        Ttr = tfidf.fit_transform(tr[text_col])
        Tte = tfidf.transform(te[text_col])
        Xtr = hstack([csr_matrix(Xtr), Ttr]).tocsr()
        Xte = hstack([csr_matrix(Xte), Tte]).tocsr()
        names += [f"tfidf__{t}" for t in tfidf.get_feature_names_out()]
        print(f"  features: structured={len(pre.get_feature_names_out())} "
              f"+ tfidf={Ttr.shape[1]} = {Xtr.shape[1]}")
    else:
        Xtr, Xte = csr_matrix(Xtr), csr_matrix(Xte)
        print(f"  features: structured only = {Xtr.shape[1]}")
    return Xtr, Xte, names


def evaluate(name, yte, pred, proba, secs):
    m = {
        "model": name,
        "accuracy": accuracy_score(yte, pred),
        "precision": precision_score(yte, pred, zero_division=0),
        "recall": recall_score(yte, pred, zero_division=0),
        "f1": f1_score(yte, pred, zero_division=0),
        "roc_auc": roc_auc_score(yte, proba),
        "avg_precision": average_precision_score(yte, proba),
        "train_seconds": round(secs, 1),
        "confusion_matrix": confusion_matrix(yte, pred).tolist(),
    }
    print(f"  {name:26s} acc={m['accuracy']:.4f} prec={m['precision']:.4f} "
          f"rec={m['recall']:.4f} f1={m['f1']:.4f} auc={m['roc_auc']:.4f} "
          f"({secs:.0f}s)")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=250_000,
                    help="rows to sample (0 = use all)")
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(PROCESSED, exist_ok=True)

    df = load(args.sample if args.sample > 0 else None)

    tr, te = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["y"])
    ytr, yte = tr["y"].values, te["y"].values
    print(f"\ntrain={len(tr):,}  test={len(te):,}")

    # Three feature blocks, ordered from least to most information:
    #   structured_only            - coded administrative fields
    #   structured_plus_circumstance - + how the incident arose (pre-outcome text)
    #   structured_plus_text       - + the injury description (post-hoc text)
    # The middle block is the defensible "prediction" setting; the last one
    # quantifies how much of the apparent signal is really outcome description.
    BLOCKS = (
        ("structured_plus_text", True, "narrative"),
        ("structured_plus_circumstance", True, "narrative_circ"),
        ("structured_only", False, "narrative"),
    )
    results = {b: [] for b, _, _ in BLOCKS}
    curves = {}
    top_features = {}

    def snapshot(path):
        """Write results so far. Called after every block, so an interrupted run
        keeps whatever finished instead of losing everything held in memory."""
        out = {
            "task": "binary accident severity (high = death or days away from work)",
            "dataset": {
                "source": "OSHA ITA Case Detail Data, CY2024",
                "url": "https://www.osha.gov/sites/default/files/"
                       "ITA_Case_Detail_Data_2024_through_12-31-2025.zip",
                "rows_used": int(len(df)),
                "train": int(len(tr)), "test": int(len(te)),
                "positive_rate": float(df["y"].mean()),
            },
            "seed": SEED,
            "leakage_excluded": ["dafw_num_away", "djtr_num_tr", "date_of_death",
                                 "nature_*_pred", "part_*_pred", "event_*_pred",
                                 "source_*_pred"],
            "narrative_blocks": {
                "circumstance": CIRCUMSTANCE_COLS,
                "outcome_description": OUTCOME_NARRATIVE_COLS,
                "note": ("The injury-description narrative is written after the "
                         "incident and names the injury directly, so blocks that "
                         "include it measure report classification rather than "
                         "prospective risk prediction."),
            },
            "headline_block": "structured_plus_circumstance",
            "results": results,
            "curves": curves,
            "top_features": top_features,
        }
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        os.replace(tmp, path)   # atomic; never a half-written results file
        return out

    for block, use_text, text_col in BLOCKS:
        print(f"\n--- feature set: {block} ---", flush=True)
        t_feat = time.time()
        Xtr, Xte, names = build_matrices(tr, te, use_text=use_text, text_col=text_col)
        print(f"  feature build {time.time()-t_feat:.0f}s", flush=True)

        # Hyperparameters below are bounded for tractability on a 6-core CPU with
        # ~550k training rows: liblinear is single-threaded, and unbounded forests
        # on data this size explode in both time and tree memory.
        models = [
            ("Logistic Regression",
             LogisticRegression(max_iter=300, C=1.0, solver="liblinear",
                                tol=1e-3, class_weight="balanced",
                                random_state=SEED)),
            ("Random Forest",
             RandomForestClassifier(n_estimators=200, min_samples_leaf=10,
                                    max_features="sqrt", n_jobs=6,
                                    class_weight="balanced_subsample",
                                    random_state=SEED)),
            ("Hist Gradient Boosting",
             HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1,
                                            max_leaf_nodes=63, early_stopping=True,
                                            validation_fraction=0.1,
                                            random_state=SEED)),
        ]

        for mname, model in models:
            print(f"  fitting {mname} on {Xtr.shape[0]:,}x{Xtr.shape[1]:,} ...",
                  flush=True)
            t0 = time.time()
            if isinstance(model, HistGradientBoostingClassifier):
                # HGB has no sparse support; densify only when the matrix is small
                if Xtr.shape[1] > 2000:
                    from sklearn.decomposition import TruncatedSVD
                    print("    reducing with TruncatedSVD ...", flush=True)
                    svd = TruncatedSVD(n_components=150, random_state=SEED,
                                       n_iter=4)
                    Atr = svd.fit_transform(Xtr).astype(np.float32)
                    Ate = svd.transform(Xte).astype(np.float32)
                    note = (f"TruncatedSVD->150 (explained var "
                            f"{svd.explained_variance_ratio_.sum():.3f})")
                else:
                    Atr, Ate = Xtr.toarray(), Xte.toarray()
                    note = "dense"
                # HGB has no class_weight parameter; balance via sample weights so
                # it is directly comparable to the other two balanced models.
                cw = len(ytr) / (2.0 * np.bincount(ytr))
                model.fit(Atr, ytr, sample_weight=cw[ytr])
                proba = model.predict_proba(Ate)[:, 1]
            else:
                note = "sparse"
                model.fit(Xtr, ytr)
                proba = model.predict_proba(Xte)[:, 1]
            pred = (proba >= 0.5).astype(int)
            m = evaluate(mname, yte, pred, proba, time.time() - t0)
            m["preprocessing"] = note
            m["n_features"] = int(Xtr.shape[1])
            results[block].append(m)

            fpr, tpr, _ = roc_curve(yte, proba)
            prec, rec, _ = precision_recall_curve(yte, proba)
            idx = np.linspace(0, len(fpr) - 1, min(400, len(fpr))).astype(int)
            pidx = np.linspace(0, len(prec) - 1, min(400, len(prec))).astype(int)
            curves.setdefault(block, {})[mname] = {
                "fpr": fpr[idx].tolist(), "tpr": tpr[idx].tolist(),
                "precision": prec[pidx].tolist(), "recall": rec[pidx].tolist(),
                "auc": float(roc_auc_score(yte, proba))}

        # top TF-IDF signals from the linear model, for the discussion section
        if use_text:
            lr = [m for n, m in models if n == "Logistic Regression"][0]
            coefs = lr.coef_[0]
            order = np.argsort(coefs)
            top_features.setdefault(block, {})["high_severity"] = [
                (names[i], float(coefs[i])) for i in order[-25:][::-1]]
            top_features.setdefault(block, {})["low_severity"] = [
                (names[i], float(coefs[i])) for i in order[:25]]

        # persist after each block, not only at the end
        snapshot(os.path.join(RESULTS, "module_a_risk.json"))
        print(f"  [saved results through block '{block}']", flush=True)

        del Xtr, Xte

    path = os.path.join(RESULTS, "module_a_risk.json")
    snapshot(path)
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
