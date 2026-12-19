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

# --------------------------------------------------------------------------
# TMDB (The Movie Database) integration
# --------------------------------------------------------------------------
# Credentials are NEVER stored here. They are read from the environment
# variables TMDB_API_KEY (v3 key) or TMDB_READ_ACCESS_TOKEN (v4 bearer token),
# optionally loaded from a local .env file (see .env.example).
ASSETS_DIR = ROOT_DIR / "assets"
TMDB_LOGO_CANDIDATES = ["tmdb_logo.svg", "tmdb_logo.png"]   # official logo, added by you

TMDB_API_BASE = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w342"         # poster size
TMDB_TIMEOUT = (5, 10)           # (connect, read) seconds
TMDB_LANGUAGE = "en-US"
TMDB_MAX_PAGE = 500              # TMDB does not serve pages beyond 500
TMDB_MAX_QUERY_CHARS = 100
TMDB_CACHE_SECONDS = 3600        # in-memory cache only; nothing from TMDB is saved to disk

# Optional switch (default OFF): allow running MovieMind's classifier on TMDB
# descriptions. See README "TMDB terms" before enabling.
ANALYZE_TMDB_TEXT_ENV = "MOVIEMIND_ANALYZE_TMDB_TEXT"

# TMDB genre ids (the movie genre list is stable) -> names
TMDB_GENRE_NAMES = {
    28: "Action", 12: "Adventure", 16: "Animation", 35: "Comedy", 80: "Crime",
    99: "Documentary", 18: "Drama", 10751: "Family", 14: "Fantasy", 36: "History",
    27: "Horror", 10402: "Music", 9648: "Mystery", 10749: "Romance",
    878: "Science Fiction", 10770: "TV Movie", 53: "Thriller", 10752: "War", 37: "Western",
}
# The six genres MovieMind knows <-> their TMDB ids
TMDB_TO_MOVIEMIND = {28: "Action", 35: "Comedy", 10749: "Romance",
                     27: "Horror", 878: "Sci-Fi", 9648: "Mystery"}
MOVIEMIND_TO_TMDB = {name: gid for gid, name in TMDB_TO_MOVIEMIND.items()}

TMDB_SORT_OPTIONS = {
    "Most popular": "popularity.desc",
    "Highest rated": "vote_average.desc",
    "Newest first": "primary_release_date.desc",
}

# Wording required by TMDB's API terms of use
TMDB_ATTRIBUTION = ("This product uses TMDB and the TMDB APIs but is not endorsed, "
                    "certified, or otherwise approved by TMDB.")
