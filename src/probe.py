"""
probe.py — Train a linear probe on frozen ESM2 embeddings to predict
TP53 variant pathogenicity (Pathogenic=1 vs Benign=0, from ClinVar).

This is the "probing / representation learning" step: ESM2 itself is
never fine-tuned. We just ask whether a simple linear classifier on top
of its frozen embeddings can separate pathogenic from benign variants.

Compares two feature choices (both extracted in embeddings.py):
  - mut_embedding:   pooled embedding of the mutant sequence alone
  - delta_embedding: mut_embedding - wt_embedding

Uses stratified 5-fold cross-validation (N=385 is small enough that a
single train/test split would be noisy) with standardized features +
L2-regularized logistic regression. Reports accuracy and ROC-AUC against
the majority-class baseline, then refits the better feature set on the
full dataset and saves it for attribution.py.

Run locally:
    python src/probe.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VARIANTS_CSV = DATA_DIR / "processed" / "tp53_variants.csv"
EMB_PATH = DATA_DIR / "processed" / "tp53_embeddings.npz"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

N_FOLDS = 5
RANDOM_STATE = 42


def evaluate_features(X, y, name):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"),
    )
    proba = cross_val_predict(clf, X, y, cv=skf, method="predict_proba")[:, 1]
    preds = (proba >= 0.5).astype(int)

    acc = accuracy_score(y, preds)
    auc = roc_auc_score(y, proba)
    print(f"[{name}] CV accuracy: {acc:.3f} | CV ROC-AUC: {auc:.3f}")
    return acc, auc, clf


def main():
    variants = pd.read_csv(VARIANTS_CSV)
    emb = np.load(EMB_PATH)

    # align embeddings to variants by variation_id (same order guaranteed by
    # embeddings.py, but we re-align explicitly to be safe)
    emb_ids = pd.Series(emb["variation_id"]).reset_index(drop=True)
    assert (emb_ids.values == variants["variation_id"].values).all(), (
        "variation_id order mismatch between embeddings and variants csv"
    )

    y = variants["label"].to_numpy()
    baseline = max(y.mean(), 1 - y.mean())
    print(f"Majority-class baseline accuracy: {baseline:.3f}  (N={len(y)}, "
          f"pathogenic={y.sum()}, benign={(1 - y).sum()})")
    print()

    results = {}
    for feat_name in ["mut_embeddings", "delta_embeddings"]:
        X = emb[feat_name]
        acc, auc, clf = evaluate_features(X, y, feat_name)
        results[feat_name] = {"accuracy": acc, "auc": auc}

    best_feat = max(results, key=lambda k: results[k]["auc"])
    print(f"\nBest feature set: {best_feat} (AUC={results[best_feat]['auc']:.3f})")

    # refit on full dataset with the winning feature set, for use in attribution.py
    X_best = emb[best_feat]
    final_clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"),
    )
    final_clf.fit(X_best, y)

    joblib.dump(final_clf, MODEL_DIR / "linear_probe.joblib")
    with open(MODEL_DIR / "probe_results.json", "w") as f:
        json.dump(
            {
                "baseline_accuracy": baseline,
                "results": results,
                "best_feature_set": best_feat,
                "n_folds": N_FOLDS,
                "n_variants": int(len(y)),
            },
            f,
            indent=2,
        )
    print(f"Saved probe -> {MODEL_DIR / 'linear_probe.joblib'}")
    print(f"Saved results -> {MODEL_DIR / 'probe_results.json'}")


if __name__ == "__main__":
    main()
