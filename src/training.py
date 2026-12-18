"""
Training pipeline for MovieMind (run it with:  python train.py).

Steps
  1. Load corpus and preprocess descriptions.
  2. Stratified, reproducible train/test split.
  3. Fit TF-IDF on the TRAINING descriptions only; transform the test set.
  4. Tune one decision threshold per model with cross-validation on the
     training set only (TF-IDF is re-fitted inside every fold -> no leakage).
  5. Fit the final models on the full training set.
  6. Evaluate on the untouched test set, pick the best model.
  7. Save models, metadata, tables, reports and plots.
"""
from __future__ import annotations

import json
import platform
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from . import config, evaluation, visuals
from .corpus import corpus_summary, load_corpus, make_label_binarizer, split_corpus
from .prediction import apply_threshold, slugify

# Newest scikit-learn versions announce that LogisticRegression's `C` will one day be
# renamed. `C` works on all supported versions (1.3 and later), so just hide the notice.
warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------
def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(**config.TFIDF_PARAMS)


def build_models(random_state: int = config.RANDOM_STATE) -> dict:
    """The three classifiers, each wrapped in One-vs-Rest for multi-label output."""
    return {
        "Naive Bayes": OneVsRestClassifier(MultinomialNB(alpha=config.NB_ALPHA)),
        "Logistic Regression": OneVsRestClassifier(
            LogisticRegression(C=config.LR_C, max_iter=2000, random_state=random_state)),
        # LinearSVC has no probabilities, so Platt-scaling calibration is added.
        "SVM": OneVsRestClassifier(CalibratedClassifierCV(
            LinearSVC(C=config.SVM_C, random_state=random_state),
            method="sigmoid", cv=config.SVM_CALIBRATION_CV)),
    }


# --------------------------------------------------------------------------
# Threshold tuning (training data only)
# --------------------------------------------------------------------------
def cross_validated_scores(model, texts: pd.Series, Y: np.ndarray, strata: pd.Series, seed: int):
    """Out-of-fold scores on the training set. TF-IDF is fitted inside each fold."""
    pipe = Pipeline([("tfidf", build_vectorizer()), ("clf", clone(model))])
    folds = list(StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=seed)
                 .split(texts, strata))
    return cross_val_predict(pipe, texts, Y, cv=folds, method="predict_proba")


def tune_threshold(oof_scores: np.ndarray, Y: np.ndarray) -> tuple[float, float]:
    """Pick the threshold with the best micro-F1 on out-of-fold scores."""
    best_t, best_f = config.DEFAULT_THRESHOLD, -1.0
    for t in config.THRESHOLD_GRID:
        f = f1_score(Y, apply_threshold(oof_scores, t), average="micro", zero_division=0)
        if f > best_f + 1e-12 or (abs(f - best_f) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_f = t, f
    return best_t, best_f


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------
def run_training(random_state: int = config.RANDOM_STATE, test_size: float = config.TEST_SIZE,
                 make_plots: bool = True, log=print) -> dict:
    for d in (config.MODELS_DIR, config.RESULTS_DIR, config.PLOTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1-2. data + split ---------------------------------------------------
    log("[1/7] Loading and preprocessing the corpus ...")
    df = load_corpus()
    summary = corpus_summary(df)
    train_df, test_df = split_corpus(df, test_size, random_state)
    log(f"      {len(df)} movies -> {len(train_df)} train / {len(test_df)} test "
        f"({summary['n_multi']} multi-label records in total)")

    mlb = make_label_binarizer().fit([config.GENRES])
    Y_train = mlb.transform(train_df["labels"])
    Y_test = mlb.transform(test_df["labels"])
    genres = list(mlb.classes_)

    # 3. TF-IDF (fit on train only) ---------------------------------------
    log("[2/7] Fitting TF-IDF on the training set only ...")
    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(train_df["clean_text"])
    X_test = vectorizer.transform(test_df["clean_text"])
    log(f"      {X_train.shape[1]} TF-IDF features (unigrams + bigrams)")

    # 4. thresholds via CV --------------------------------------------------
    models = build_models(random_state)
    thresholds, cv_f1 = {}, {}
    log("[3/7] Tuning decision thresholds with cross-validation on the training set ...")
    for name, model in models.items():
        oof = cross_validated_scores(model, train_df["clean_text"], Y_train,
                                     train_df[config.PRIMARY_COLUMN], random_state)
        thresholds[name], cv_f1[name] = tune_threshold(oof, Y_train)
        log(f"      {name:<20} threshold={thresholds[name]:.2f}  CV micro-F1={cv_f1[name]:.3f}")

    # 5. final fit ----------------------------------------------------------
    log("[4/7] Training the final models ...")
    for name, model in models.items():
        model.fit(X_train, Y_train)
        log(f"      trained {name}")

    # 6. evaluation ---------------------------------------------------------
    log("[5/7] Evaluating on the held-out test set ...")
    rows, details, per_label, primary_cms = [], {}, {}, {}
    primary_true = test_df[config.PRIMARY_COLUMN].tolist()
    for name, model in models.items():
        scores = model.predict_proba(X_test)
        ev = evaluation.evaluate_scores(Y_test, scores, thresholds[name], primary_true, genres)
        Y_pred = ev.pop("Y_pred")
        top1 = ev.pop("top1")
        row = {"Model": name, **ev, "CV F1 (micro, train)": cv_f1[name]}
        rows.append(row)
        per_label[name] = evaluation.per_label_table(Y_test, Y_pred, genres)
        primary_cms[name] = evaluation.primary_confusion(primary_true, top1, genres)
        details[name] = {**ev, "report": evaluation.report_text(Y_test, Y_pred, genres),
                         "mcm": evaluation.multilabel_confusions(Y_test, Y_pred),
                         "primary_cm": primary_cms[name]}
        (config.RESULTS_DIR / f"classification_report_{slugify(name)}.txt").write_text(
            details[name]["report"], encoding="utf-8")
        per_label[name].to_csv(config.RESULTS_DIR / f"per_genre_metrics_{slugify(name)}.csv", index=False)

    comparison = pd.DataFrame(rows)[evaluation.COMPARISON_COLUMNS]
    best = evaluation.choose_best_model(comparison)
    comparison.to_csv(config.MODEL_COMPARISON_FILE, index=False)
    log(f"      Best model (micro-F1 on test set): {best}")

    # 7. save everything ----------------------------------------------------
    log("[6/7] Saving models, metadata and reports ...")
    joblib.dump(vectorizer, config.VECTORIZER_FILE)
    joblib.dump(mlb, config.LABEL_BINARIZER_FILE)
    for name, model in models.items():
        joblib.dump(model, config.MODELS_DIR / config.MODEL_FILES[name])

    meta = {
        "best_model": best, "thresholds": thresholds, "genres": genres,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_total": len(df), "n_train": len(train_df), "n_test": len(test_df),
        "n_single": summary["n_single"], "n_multi": summary["n_multi"],
        "n_features": int(X_train.shape[1]), "random_state": random_state,
        "test_size": test_size, "tfidf_params": {k: str(v) for k, v in config.TFIDF_PARAMS.items()},
        "cv_micro_f1": cv_f1, "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
    }
    config.METADATA_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    evaluation.write_report(config.EVALUATION_REPORT_FILE, meta, comparison, details, best)
    split = pd.concat([train_df.assign(split="train"), test_df.assign(split="test")])
    split[["movie_id", "split"]].sort_values("movie_id").to_csv(
        config.RESULTS_DIR / "train_test_split.csv", index=False)

    # plots -----------------------------------------------------------------
    if make_plots:
        log("[7/7] Creating visualisations ...")
        visuals.plot_primary_genre_distribution(df)
        visuals.plot_description_lengths(df)
        visuals.plot_label_cardinality(df)
        visuals.plot_model_comparison(comparison)
        visuals.plot_precision_recall_f1(comparison)
        visuals.plot_per_label_f1(per_label, genres)
        visuals.plot_primary_confusions(primary_cms, genres)
        for name, d in details.items():
            visuals.plot_multilabel_confusions(name, d["mcm"], genres)
    log("Done. Launch the app with:  streamlit run app.py")
    return {"comparison": comparison, "best_model": best, "metadata": meta}
