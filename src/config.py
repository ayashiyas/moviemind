"""
Central configuration for MovieMind.

Everything that you might want to tweak (TF-IDF settings, model
hyper-parameters, thresholds, paths) lives here, so no other module needs
to be edited to run an experiment.
All paths are relative to the project root, so the project can be moved.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

CORPUS_FILE = DATASET_DIR / "movie_corpus.csv"
ANNOTATIONS_FILE = DATASET_DIR / "corpus_annotations.csv"
GENRE_DISTRIBUTION_FILE = DATASET_DIR / "genre_distribution.csv"

MODEL_COMPARISON_FILE = RESULTS_DIR / "model_comparison.csv"
EVALUATION_REPORT_FILE = RESULTS_DIR / "evaluation_report.txt"
METADATA_FILE = MODELS_DIR / "model_metadata.json"

VECTORIZER_FILE = MODELS_DIR / "tfidf_vectorizer.pkl"
LABEL_BINARIZER_FILE = MODELS_DIR / "label_binarizer.pkl"

# Display name -> file name of the saved model
MODEL_FILES = {
    "Naive Bayes": "naive_bayes.pkl",
    "Logistic Regression": "logistic_regression.pkl",
    "SVM": "svm.pkl",
}
# Logistic Regression is used for explanations (it exposes coefficients)
EXPLANATION_MODEL = "Logistic Regression"

# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
GENRES = ["Action", "Comedy", "Romance", "Horror", "Sci-Fi", "Mystery"]
TEXT_COLUMN = "description"          # the ONLY text used as a feature
PRIMARY_COLUMN = "primary_genre"
GENRES_COLUMN = "genres"             # pipe-separated labels, e.g. "Horror|Mystery"
LABEL_SEPARATOR = "|"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# --------------------------------------------------------------------------
# TF-IDF
# --------------------------------------------------------------------------
TFIDF_PARAMS = {
    "ngram_range": (1, 2),     # unigrams + bigrams
    "max_features": 5000,      # cap on vocabulary size
    "min_df": 2,               # ignore terms that appear in < 2 training documents
    "max_df": 0.90,            # ignore terms that appear in > 90 % of documents
    "sublinear_tf": True,      # use 1 + log(tf) to dampen repeated words
    "norm": "l2",              # unit-length vectors -> cosine similarity = dot product
}

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
NB_ALPHA = 0.1        # Naive Bayes smoothing
LR_C = 10.0           # Logistic Regression inverse regularisation strength
SVM_C = 1.0           # LinearSVC regularisation strength
SVM_CALIBRATION_CV = 3  # inner folds used to calibrate SVM scores (Platt scaling)

CV_FOLDS = 5          # folds used (on the TRAINING set only) to tune thresholds

# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
THRESHOLD_GRID = [round(t, 2) for t in
                  [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]]
DEFAULT_THRESHOLD = 0.50       # fallback if no tuned threshold was saved
LOW_CONFIDENCE_SCORE = 0.30    # if no genre reaches the threshold AND the best
                               # score is below this, MovieMind abstains
MIN_WORDS = 5                  # shortest description accepted
MAX_CHARS = 5000               # longest description accepted
MIN_KNOWN_TERMS = 3            # fewer known terms -> "low confidence" warning

TOP_K_RECOMMENDATIONS = 5
TOP_N_TERMS = 5                # influential terms shown per predicted genre
