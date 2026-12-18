"""
Model evaluation for MovieMind (all numbers are computed from real predictions).

Multi-label metrics explained
-----------------------------
* Subset (exact-match) accuracy: a movie counts as correct ONLY if the whole
  predicted label set equals the true label set. Very strict.
* Hamming loss: fraction of individual (movie, genre) decisions that are wrong.
* Micro precision/recall/F1: pool every (movie, genre) decision, then compute
  the metric. Dominated by frequent labels.
* Macro precision/recall/F1: compute per genre, then average. Treats every
  genre equally.
* Primary-genre accuracy: is the single top-scoring genre equal to the
  record's primary genre? Easy to read, and allows a normal 6x6 confusion matrix.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             hamming_loss, multilabel_confusion_matrix,
                             precision_recall_fscore_support)

from . import config
from .prediction import apply_threshold

COMPARISON_COLUMNS = [
    "Model", "Threshold", "Subset Accuracy", "Primary-Genre Accuracy", "Hamming Loss",
    "Precision (micro)", "Recall (micro)", "F1 (micro)",
    "Precision (macro)", "Recall (macro)", "F1 (macro)", "CV F1 (micro, train)",
]


def evaluate_scores(Y_true: np.ndarray, scores: np.ndarray, threshold: float,
                    primary_true: list[str], genres: list[str]) -> dict:
    """Compute every metric for one model from its test-set scores."""
    Y_pred = apply_threshold(scores, threshold, ensure_one=True)
    p_mi, r_mi, f_mi, _ = precision_recall_fscore_support(Y_true, Y_pred, average="micro", zero_division=0)
    p_ma, r_ma, f_ma, _ = precision_recall_fscore_support(Y_true, Y_pred, average="macro", zero_division=0)
    top1 = [genres[i] for i in scores.argmax(axis=1)]
    return {
        "Y_pred": Y_pred,
        "top1": top1,
        "Threshold": threshold,
        "Subset Accuracy": accuracy_score(Y_true, Y_pred),      # exact match for multi-label
        "Primary-Genre Accuracy": float(np.mean(np.array(top1) == np.array(primary_true))),
        "Hamming Loss": hamming_loss(Y_true, Y_pred),
        "Precision (micro)": p_mi, "Recall (micro)": r_mi, "F1 (micro)": f_mi,
        "Precision (macro)": p_ma, "Recall (macro)": r_ma, "F1 (macro)": f_ma,
    }


def per_label_table(Y_true, Y_pred, genres) -> pd.DataFrame:
    """Precision / recall / F1 / support for each genre."""
    p, r, f, s = precision_recall_fscore_support(Y_true, Y_pred, average=None, zero_division=0)
    return pd.DataFrame({"Genre": genres, "Precision": p, "Recall": r, "F1": f, "Support": s})


def report_text(Y_true, Y_pred, genres) -> str:
    """sklearn classification report (per genre + micro/macro/weighted/samples averages)."""
    return classification_report(Y_true, Y_pred, target_names=genres, zero_division=0, digits=3)


def multilabel_confusions(Y_true, Y_pred) -> np.ndarray:
    """One 2x2 confusion matrix per genre: [[TN, FP], [FN, TP]]."""
    return multilabel_confusion_matrix(Y_true, Y_pred)


def primary_confusion(primary_true, top1, genres) -> np.ndarray:
    """6x6 confusion matrix: true primary genre (rows) vs top-scoring genre (columns)."""
    return confusion_matrix(primary_true, top1, labels=genres)


def choose_best_model(comparison: pd.DataFrame) -> str:
    """Best model = highest micro-F1 on the test set; ties broken by macro-F1."""
    ranked = comparison.sort_values(["F1 (micro)", "F1 (macro)"], ascending=False)
    return str(ranked.iloc[0]["Model"])


def write_report(path, meta: dict, comparison: pd.DataFrame, details: dict, best: str) -> None:
    """Write results/evaluation_report.txt from the real evaluation results."""
    L = []
    add = L.append
    add("=" * 78)
    add("MOVIEMIND - EVALUATION REPORT")
    add("=" * 78)
    add(f"Generated        : {meta['trained_at']}")
    add(f"Corpus size      : {meta['n_total']} movies "
        f"({meta['n_train']} train / {meta['n_test']} test, stratified on primary genre, "
        f"random_state={meta['random_state']})")
    add(f"Labels           : {', '.join(meta['genres'])}")
    add(f"Single/multi     : {meta['n_single']} single-label, {meta['n_multi']} multi-label records")
    add(f"TF-IDF           : {meta['tfidf_params']}  (fitted on training data only; "
        f"{meta['n_features']} features kept)")
    add("")
    add("HOW TO READ THE METRICS")
    add("- Subset accuracy = exact match of the whole genre set (strict).")
    add("- Primary-genre accuracy = top-scoring genre equals the primary genre.")
    add("- Micro metrics pool all decisions; macro metrics average the genres equally.")
    add("- Thresholds were tuned with 5-fold cross-validation on the TRAINING set only.")
    add("- Every movie receives at least its top-scoring genre when evaluated.")
    add("")
    add("MODEL COMPARISON (test set)")
    add("-" * 78)
    add(comparison.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    add("")
    add(f"BEST MODEL: {best}  (highest micro-F1 on the test set; tie-break macro-F1)")
    add("")
    for name, d in details.items():
        add("=" * 78)
        add(f"{name}")
        add("=" * 78)
        add(f"Threshold {d['Threshold']:.2f} | subset accuracy {d['Subset Accuracy']:.4f} | "
            f"primary-genre accuracy {d['Primary-Genre Accuracy']:.4f} | "
            f"hamming loss {d['Hamming Loss']:.4f}")
        add("")
        add("Classification report (per genre):")
        add(d["report"])
        add("Per-genre confusion matrices [[TN, FP], [FN, TP]]:")
        for genre, cm in zip(meta["genres"], d["mcm"]):
            add(f"  {genre:<8} TN={cm[0][0]:<4} FP={cm[0][1]:<4} FN={cm[1][0]:<4} TP={cm[1][1]:<4}")
        add("")
        add("Primary-genre confusion matrix (rows = true, columns = predicted top genre):")
        header = " " * 10 + "".join(f"{g:>9}" for g in meta["genres"])
        add(header)
        for g, row in zip(meta["genres"], d["primary_cm"]):
            add(f"{g:<10}" + "".join(f"{v:>9}" for v in row))
        add("")
    add("CAVEATS")
    add("- The corpus is synthetic (written by one AI model) and labelled by one annotator;")
    add("  scores will not transfer directly to real movie synopses.")
    add(f"- The test set has only {meta['n_test']} movies, so small differences between")
    add("  models are not statistically reliable.")
    add("- Multi-label records are a small minority, so per-genre scores for rarely")
    add("  co-occurring genres are unreliable.")
    path.write_text("\n".join(L), encoding="utf-8")
