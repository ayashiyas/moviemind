"""
Genre prediction for MovieMind.

`MovieMindPredictor` loads the saved vectorizer, label binarizer and models
(trained once by train.py) and turns a free-text description into genre scores.

Decision rule (multi-label):
    a genre is predicted when its score >= threshold.
If no genre reaches the threshold, the best-scoring genre is shown only when
its score is at least LOW_CONFIDENCE_SCORE (marked "low confidence");
otherwise MovieMind abstains instead of forcing a prediction.

Scores come from `predict_proba` of each One-vs-Rest classifier:
  * Logistic Regression -> model estimates (not guaranteed calibrated)
  * Naive Bayes         -> model estimates (usually over-confident)
  * SVM                 -> Platt-scaling calibrated scores (CalibratedClassifierCV)
They are estimates, not guaranteed probabilities.
"""
from __future__ import annotations

import json
import re

import joblib
import numpy as np

from . import config
from .preprocessing import preprocess_text


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def validate_input(text) -> tuple[bool, str]:
    """Check the raw user input. Returns (is_valid, message)."""
    if not isinstance(text, str) or not text.strip():
        return False, "Please enter a movie description to analyse."
    text = text.strip()
    if len(text) > config.MAX_CHARS:
        return False, f"The description is too long (max {config.MAX_CHARS} characters)."
    if len(text.split()) < config.MIN_WORDS:
        return False, (f"The description is too short. Please write at least "
                       f"{config.MIN_WORDS} words describing the story.")
    letters = sum(ch.isalpha() for ch in text)
    non_space = sum(not ch.isspace() for ch in text)
    if non_space == 0 or letters / non_space < 0.6:
        return False, "This does not look like a text description (too many symbols or numbers)."
    return True, ""


def apply_threshold(scores: np.ndarray, threshold: float, ensure_one: bool = True) -> np.ndarray:
    """
    Turn a (n_samples, n_labels) score matrix into a 0/1 prediction matrix.
    With ensure_one=True every row gets at least its top-scoring label
    (the standard protocol used for evaluation in train.py).
    """
    scores = np.atleast_2d(scores)
    pred = (scores >= threshold).astype(int)
    if ensure_one:
        empty = pred.sum(axis=1) == 0
        pred[empty, scores[empty].argmax(axis=1)] = 1
    return pred


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# --------------------------------------------------------------------------
# Predictor
# --------------------------------------------------------------------------
class MovieMindPredictor:
    """Loads all saved artifacts and predicts genres for new descriptions."""

    def __init__(self, models_dir=config.MODELS_DIR):
        self.models_dir = models_dir
        needed = [config.VECTORIZER_FILE, config.LABEL_BINARIZER_FILE] + \
                 [models_dir / f for f in config.MODEL_FILES.values()]
        missing = [p.name for p in needed if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Trained model files are missing: " + ", ".join(missing) +
                ". Run  python train.py  first.")
        self.vectorizer = joblib.load(config.VECTORIZER_FILE)
        self.mlb = joblib.load(config.LABEL_BINARIZER_FILE)
        self.models = {name: joblib.load(models_dir / fname)
                       for name, fname in config.MODEL_FILES.items()}
        self.genres = list(self.mlb.classes_)
        self.metadata = {}
        if config.METADATA_FILE.exists():
            self.metadata = json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))
        self.best_model = self.metadata.get("best_model", "Logistic Regression")
        self.thresholds = self.metadata.get("thresholds", {})

    # -- convenience -------------------------------------------------------
    @property
    def model_names(self) -> list[str]:
        return list(self.models)

    def default_threshold(self, model_name: str) -> float:
        return float(self.thresholds.get(model_name, config.DEFAULT_THRESHOLD))

    def vectorize(self, text: str):
        """Preprocess a raw description and return (clean_text, tfidf_vector)."""
        clean = preprocess_text(text)
        return clean, self.vectorizer.transform([clean])

    # -- main entry point --------------------------------------------------
    def predict(self, text, model_name: str | None = None, threshold: float | None = None) -> dict:
        """
        Predict genres for one description.

        Returns a dict with: status ('ok' | 'low_confidence' | 'invalid'),
        message, model, threshold, predicted (list), scores (dict, sorted),
        closest_genre, clean_text, vector, known_terms.
        """
        model_name = model_name or self.best_model
        if model_name not in self.models:
            raise ValueError(f"Unknown model '{model_name}'. Choose from {self.model_names}.")
        threshold = self.default_threshold(model_name) if threshold is None else float(threshold)

        result = {"status": "invalid", "message": "", "model": model_name,
                  "threshold": threshold, "predicted": [], "scores": {},
                  "closest_genre": None, "clean_text": "", "vector": None, "known_terms": 0}

        ok, message = validate_input(text)
        if not ok:
            result["message"] = message
            return result

        clean, x = self.vectorize(text)
        result["clean_text"], result["vector"] = clean, x
        result["known_terms"] = int(x.nnz)
        if not clean:
            result["message"] = "After removing stop-words nothing meaningful is left. Describe the plot in more detail."
            return result
        if x.nnz == 0:
            result["message"] = ("None of the words in this description appear in MovieMind's "
                                 "vocabulary, so no reliable prediction is possible.")
            return result

        scores = self.models[model_name].predict_proba(x)[0]
        ranked = sorted(zip(self.genres, scores), key=lambda gs: gs[1], reverse=True)
        result["scores"] = {g: float(s) for g, s in ranked}
        best_genre, best_score = ranked[0]
        result["closest_genre"] = best_genre

        predicted = [g for g, s in ranked if s >= threshold]
        if predicted:
            result["status"], result["predicted"] = "ok", predicted
            result["message"] = ""
            if x.nnz < config.MIN_KNOWN_TERMS:
                result["status"] = "low_confidence"
                result["message"] = ("Only a few words were recognised, so treat this prediction "
                                     "with caution. A longer description works better.")
        elif best_score >= config.LOW_CONFIDENCE_SCORE:
            result["status"], result["predicted"] = "low_confidence", [best_genre]
            result["message"] = (f"No genre reached the threshold ({threshold:.2f}). "
                                 f"{best_genre} is only the closest match - low confidence.")
        else:
            result["status"] = "low_confidence"
            result["message"] = ("The model is not confident about any genre for this text. "
                                 "Try describing the main plot, characters and conflict.")
        return result
