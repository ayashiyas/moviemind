# 🎬 MovieMind
### An NLP-Based Movie Genre Classification and Recommendation System

*Understand movies through Natural Language Processing.*

MovieMind reads a movie description, predicts its genres (several at once if needed), explains
**why**, and recommends similar movies from the project corpus. It uses classic NLP and machine
learning only (NLTK, TF-IDF, Naive Bayes, Logistic Regression, SVM, cosine similarity) and runs
locally with a Streamlit web interface. The core NLP features need no API key and no internet after the
first setup. **Optional:** connect a free TMDB account to search real movies, see posters, ratings and
release dates, and discover movies by genre (see [section 19](#19-tmdb-integration-real-movie-data)).

---

## Table of contents
1. [Project introduction](#1-project-introduction)
2. [Problem statement](#2-problem-statement)
3. [Project objectives](#3-project-objectives)
4. [Proposed solution](#4-proposed-solution)
5. [Technologies used](#5-technologies-used)
6. [Dataset description](#6-dataset-description)
7. [NLP workflow](#7-nlp-workflow)
8. [Text preprocessing](#8-text-preprocessing)
9. [TF-IDF](#9-tf-idf)
10. [Machine learning algorithms](#10-machine-learning-algorithms)
11. [Model evaluation methodology](#11-model-evaluation-methodology)
12. [Recommendation system](#12-recommendation-system)
13. [Project folder structure](#13-project-folder-structure)
14. [Installation instructions (Windows)](#14-installation-instructions-windows)
15. [How to train the models](#15-how-to-train-the-models)
16. [How to launch the application](#16-how-to-launch-the-application)
17. [Limitations](#17-limitations)
18. [Future improvements](#18-future-improvements)
19. [TMDB integration (real movie data)](#19-tmdb-integration-real-movie-data)

A plain-language walkthrough for your project review is in **[PROJECT_EXPLANATION.md](PROJECT_EXPLANATION.md)**.

---

## 1. Project introduction
Movie descriptions contain strong hints about genre ("alien", "ghost", "detective", "wedding").
MovieMind turns those hints into numbers and lets a machine learning model learn which words
belong to which genre. A movie can belong to several genres (e.g. Sci-Fi **and** Action), so the
task is **multi-label classification**.

## 2. Problem statement
Given a short free-text movie description, (a) predict which of six genres apply, (b) show how
sure the system is and which words drove the decision, and (c) find similar movies in a collection.

## 3. Project objectives
- Build a complete NLP pipeline: preprocessing → TF-IDF → classification → evaluation.
- Compare three models (Naive Bayes, Logistic Regression, SVM) fairly and select the best from real results.
- Support multi-label predictions with a configurable threshold and honest confidence handling.
- Explain predictions using the Logistic Regression coefficients.
- Recommend the five most similar movies with TF-IDF + cosine similarity.
- Deliver everything as a clean, modular project with a professional Streamlit interface.

## 4. Proposed solution
`train.py` runs once: it loads the corpus, preprocesses text, splits the data, fits TF-IDF on the
training set only, trains and evaluates the three models, and saves models, tables, reports and plots.
`app.py` then **only loads** the saved files, so it starts instantly.

## 5. Technologies used
| Purpose | Tool |
|---|---|
| Language | Python 3.10+ |
| Data handling | Pandas, NumPy |
| Text preprocessing | NLTK (RegexpTokenizer, stop-words, WordNet lemmatizer) |
| ML / NLP | Scikit-learn (TF-IDF, MultinomialNB, LogisticRegression, LinearSVC, One-vs-Rest, cosine similarity) |
| Visualisation | Matplotlib, Seaborn |
| Saving models | Joblib |
| Web interface | Streamlit |
| Real movie data (optional) | TMDB API via Requests, credentials via python-dotenv |

## 6. Dataset description
The corpus in `dataset/` was supplied by you and is **used unchanged**. The columns were inspected, not assumed:

| File | Content |
|---|---|
| `movie_corpus.csv` | 600 rows. Columns: `movie_id, title, description, primary_genre, genres, source_type, source_reference, language` |
| `corpus_annotations.csv` | `movie_id, primary_genre, secondary_genres, annotator, validation_status, annotation_notes` |
| `genre_distribution.csv` | counts of genres, label cardinality and story types |
| `README.md`, `corpus_quality_report.md` | your original documentation of the corpus |

- Genres: Action, Comedy, Romance, Horror, Sci-Fi, Mystery (100 movies each as primary genre).
- `genres` holds pipe-separated labels (`Horror|Mystery`), primary genre first. 523 movies are single-label, **77 are multi-label**.
- Descriptions are 45–61 words (mean 53).
- **Only `description` is used as input text.** `title`, `movie_id`, `source_*` and the annotation notes are never given to a model (no leakage). Titles are used only to display recommendations.
- `corpus_annotations.csv` is used for a consistency check when loading the data (it agrees with the corpus for all 600 rows).

> The corpus is synthetic and labelled by a single annotator (see your own `corpus_quality_report.md`). Scores therefore apply to this corpus and may not transfer to real movie synopses.

## 7. NLP workflow
```
movie_corpus.csv → preprocessing → stratified train/test split (80/20, seed 42)
                 → TF-IDF fitted on TRAIN only → 3 One-vs-Rest models
                 → threshold tuning (CV on TRAIN only) → evaluation on untouched TEST set
                 → best model + saved files → Streamlit app (predict, explain, recommend)
```

## 8. Text preprocessing
Implemented in `src/preprocessing.py` (light cleaning on purpose, because small words can carry genre meaning):

| Step | What it does | Why |
|---|---|---|
| Missing-value handling | `None`, NaN, non-text → empty string | prevents crashes |
| Lowercasing | "Ghost" → "ghost" | one form per word |
| Contraction expansion | "didn't" → "did not", "can't" → "can not" | **keeps negations** before punctuation is removed |
| Punctuation / digit / special-character removal | letters only; hyphens become spaces; extra spaces collapsed | noise removal |
| Tokenisation | NLTK `RegexpTokenizer` | splits into words |
| Stop-word removal | NLTK English list **minus** `no, nor, not, never, none, neither, without, cannot, against`; 1-letter tokens dropped | removes "the/of/and", keeps meaning-bearing words |
| Lemmatisation | WordNet (verb then noun): "investigating" → "investigate", "mysteries" → "mystery" | merges word forms |

The first run downloads three small NLTK data packages automatically (needs internet once).

## 9. TF-IDF
TF-IDF gives every word in a description a weight = **how often it appears in this description (TF)** ×
**how rare it is across all descriptions (IDF)**. Words found everywhere get low weight; distinctive
words ("alien", "haunted") get high weight. Each description becomes a vector, and the dot product of
two unit-length vectors is their cosine similarity, which is why one representation serves both classification and recommendation.

Settings (all in `src/config.py → TFIDF_PARAMS`):

| Setting | Value | Meaning |
|---|---|---|
| `ngram_range` | (1, 2) | single words and two-word phrases |
| `max_features` | 5000 | vocabulary cap |
| `min_df` | 2 | ignore words seen in fewer than 2 training documents |
| `max_df` | 0.90 | ignore words in more than 90 % of documents |
| `sublinear_tf` | True | uses 1 + log(tf) so repeated words do not dominate |

With these settings the training set produces **2,480** features. The vectorizer is fitted **only on the training split**.

## 10. Machine learning algorithms
All three are wrapped in **One-vs-Rest**: one yes/no classifier per genre, so any combination of genres can be predicted.

1. **Multinomial Naive Bayes** (`alpha=0.1`): applies Bayes' rule assuming words are independent. Fast, strong text baseline.
2. **Logistic Regression** (`C=10`): learns one weight per word per genre; the weights make it explainable.
3. **Linear SVM** (`LinearSVC`, `C=1`): maximum-margin boundary. LinearSVC outputs distances, not probabilities, so each genre classifier is wrapped in `CalibratedClassifierCV` (Platt/sigmoid scaling, 3 inner folds).

**Decision threshold.** A genre is predicted when its score ≥ threshold. One threshold per model is chosen by
5-fold cross-validation **on the training set only** (TF-IDF is re-fitted inside every fold). The slider in the app lets you change it.

**Explainability.** For Logistic Regression the score of a genre is `bias + Σ wⱼ·xⱼ`. For every word/bigram *j* in the user's text, `wⱼ·xⱼ` is its real contribution. MovieMind lists the strongest positive ones per predicted genre. If another model is selected, Logistic Regression is used as an **auxiliary explanation model** and the app says so.

**Confidence values** are model estimates, not guaranteed probabilities. Only the SVM scores are explicitly calibrated; Naive Bayes tends to be over-confident.

**Input handling.** Empty, too-short (< 5 words), too-long, symbol-only text and text with no known vocabulary are rejected with a helpful message. If no genre reaches the threshold and the best score is below 0.30, MovieMind abstains instead of guessing.

## 11. Model evaluation methodology
- Hold-out test set: 120 movies (20 %), stratified on primary genre, `random_state=42`.
- Metrics (all computed from real predictions in `src/evaluation.py`):
  - **Subset / exact-match accuracy**: the whole genre set must be right (strict).
  - **Primary-genre accuracy**: top-scoring genre = primary genre.
  - **Hamming loss**: share of wrong movie–genre decisions.
  - **Precision, recall, F1** – micro (pooled) and macro (average over genres), plus the per-genre classification report.
  - **Confusion matrices**: one 2×2 matrix per genre (the correct tool for multi-label data) and a 6×6 matrix for top genre vs primary genre.
- During evaluation every movie receives at least its top-scoring genre.
- **Best model** = highest micro-F1 on the test set (tie-break: macro-F1). Thresholds are tuned on training data, never on the test set.

**Results of the included run** (regenerated every time you run `python train.py`; full detail in `results/evaluation_report.txt`):

| Model | Threshold | Exact-match acc. | Primary-genre acc. | Hamming loss | F1 micro | F1 macro |
|---|---|---|---|---|---|---|
| Naive Bayes | 0.40 | 0.625 | 0.725 | 0.097 | 0.735 | 0.737 |
| Logistic Regression | 0.25 | 0.600 | 0.758 | 0.090 | 0.772 | 0.772 |
| **SVM** | 0.45 | 0.642 | 0.742 | 0.083 | **0.784** | **0.783** |

SVM is selected on micro-F1, but the test set has only 120 movies, so the gap between models is small and not statistically reliable.
These scores agree with the ~0.69 cross-validated accuracy in your own corpus quality report. Mystery, Horror and Sci-Fi share vocabulary and are the most confused genres.

## 12. Recommendation system
The user's text goes through the same preprocessing and the same TF-IDF vectorizer. Cosine similarity is computed against all 600 corpus descriptions; the top 5 are shown with title, genres, description and similarity (0–1). If the input is identical to a corpus record, that record is excluded. Recommendations always come from `dataset/movie_corpus.csv`.
(The vectorizer only *transforms* the corpus here; it was fitted on the training split, so nothing leaks into classification.)

## 13. Project folder structure
```
MovieMind/
├── app.py                  # Streamlit application (4 pages)
├── train.py                # trains, evaluates and saves everything
├── check_tmdb.py           # tests your TMDB credentials (never prints them)
├── .env.example            # template for your TMDB credentials (copy to .env)
├── requirements.txt
├── README.md
├── PROJECT_EXPLANATION.md  # simple explanation for your review
├── .gitignore
├── .streamlit/config.toml  # dark theme
├── dataset/                # your corpus (unchanged)
│   ├── movie_corpus.csv
│   ├── corpus_annotations.csv
│   ├── genre_distribution.csv
│   ├── README.md
│   └── corpus_quality_report.md
├── src/
│   ├── config.py           # all settings (paths, TF-IDF, thresholds, model parameters)
│   ├── preprocessing.py    # text cleaning pipeline
│   ├── corpus.py           # loading, split, summary
│   ├── training.py         # model building, threshold tuning, full pipeline
│   ├── prediction.py       # input validation + genre prediction
│   ├── tmdb.py             # TMDB client: search, popular, discover, error handling
│   ├── explanation.py      # Logistic Regression term contributions
│   ├── recommendation.py   # TF-IDF + cosine similarity recommender
│   ├── evaluation.py       # metrics, confusion matrices, report writer
│   └── visuals.py          # Matplotlib / Seaborn plots
├── models/                 # tfidf_vectorizer.pkl, naive_bayes.pkl, logistic_regression.pkl,
│                           # svm.pkl, label_binarizer.pkl, model_metadata.json
├── notebooks/              # 01_corpus_analysis … 04_model_evaluation (already executed)
├── assets/                 # put the official TMDB logo here (see assets/README.txt)
├── tests/                  # 47 automated tests (TMDB client + the Streamlit app)
└── results/
    ├── plots/              # all PNG charts
    ├── model_comparison.csv
    ├── evaluation_report.txt
    ├── classification_report_*.txt, per_genre_metrics_*.csv, train_test_split.csv
```

## 14. Installation instructions (Windows)
Install Python 3.10 or newer from python.org (tick **"Add Python to PATH"**). Open **PowerShell** (or Command Prompt) in the `MovieMind` folder.

```powershell
# 1. Create a virtual environment
python -m venv venv

# 2. Activate it
venv\Scripts\activate            # PowerShell and Command Prompt
#   If PowerShell blocks the script, run once:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```
You should see `(venv)` at the start of the prompt.

## 15. How to train the models
```powershell
# 4. Train all models, then generate reports and visualisations (one command, ~15 seconds)
python train.py
```
This creates the files in `models/` and `results/` (comparison table, evaluation report, classification reports, plots).
Optional flags: `--seed 7`, `--test-size 0.25`, `--no-plots`.

> The repository already contains trained models. **Run `python train.py` once on your own computer anyway**: pickled models should be loaded with the same scikit-learn version they were trained with, and retraining guarantees this. The app warns you if versions differ.

## 16. How to launch the application
```powershell
# 5. Start MovieMind (opens http://localhost:8501)
streamlit run app.py
```
Pages: **Movie Analyzer**, **Model Performance**, **Corpus Explorer**, **About MovieMind**.
Stop the server with `Ctrl + C`.

The app also has a **Discover Movies** page. It works after you add TMDB credentials (section 19).

Quick command-line check without the web app:
```powershell
python -c "from src.prediction import MovieMindPredictor as P; r = P().predict('A detective hunts an alien creature aboard a space station.'); print(r['predicted'], r['scores'])"
```

## 17. Limitations
- The corpus is **synthetic** (one AI author, one annotator, uniform style, 45–61 words). Models may learn the writing style, and results may not transfer to real synopses.
- Only 77 of 600 movies are multi-label; some pairs have very few examples, so multi-label performance is weakly measured.
- The test set (120 movies) is small, so model differences are uncertain.
- Bag-of-words ignores word order, sarcasm and deeper meaning.
- Explanations show correlations learned by the model, not causal reasons.
- Confidence scores are estimates; only SVM scores are explicitly calibrated.
- Words outside the training vocabulary are ignored.

## 18. Future improvements
- Add real movie synopses and human-validated labels (several annotators, agreement scores).
- Increase the number of multi-label examples and vary description length.
- Try word embeddings or transformer models and compare against TF-IDF.
- Add metadata (year, cast, rating) to the recommender; evaluate recommendations with user feedback.
- Tune hyper-parameters with nested cross-validation; add confidence calibration plots.
- Add more genres and a feedback button to collect corrected labels.

## 19. TMDB integration (real movie data)

### What was added
| Feature | Where |
|---|---|
| Real movie **search** by title | Discover Movies → Search |
| **Popular** movies | Discover Movies → Popular |
| **Discovery** by MovieMind's six genres (any/all), release year, minimum rating and sort order | Discover Movies → Discover |
| Real **posters, titles, descriptions, release dates, genres and ratings** (with placeholders when something is missing) | every TMDB movie card |
| **Real movies in the genres MovieMind predicted** | bottom of the Movie Analyzer results |
| TMDB attribution | sidebar, Discover page, About page |

Everything that existed before (TF-IDF classification, explanations, the corpus-based cosine-similarity recommendations, evaluation) is unchanged. Without TMDB credentials the whole app still works, and the Discover page shows setup help.

### Setup (Windows CMD)
1. Create a free account at themoviedb.org, then open **Settings → API** and request an API key (free, for non-commercial use). You will see an **API Key** (32 characters) and an **API Read Access Token** (a long text starting with `eyJ`). **Either one works.**
2. In the `MovieMind` folder:
```bat
copy .env.example .env
notepad .env
```
3. Paste the key after `TMDB_API_KEY=` **or** the token after `TMDB_READ_ACCESS_TOKEN=`. No quotes, no spaces. Save and close.
4. Test the credentials (this never prints them):
```bat
python check_tmdb.py
```
5. Start the app:
```bat
streamlit run app.py
```

Alternative without a file (valid for the current CMD window only): `set TMDB_API_KEY=your_key_here`.
The credentials are read **only from environment variables** (or the local `.env`); they are never written in the code.
On Streamlit Community Cloud, add them under **App settings → Secrets** (top-level entries are exposed to the app as environment variables).

### Security
- `.env` is listed in `.gitignore`, so `git add .` will not upload it. Check with `git status` before every commit: `.env` must never appear.
- Do not post screenshots that show your key or token. If one is ever exposed, generate a new one in TMDB (Settings → API) and delete the old one.
- Error messages never include the request URL, because the v3 key travels in the URL.

### Error handling
Missing poster → placeholder. Empty description → "No description available." Missing date or rating → "Release date unknown" / "No rating yet". No credentials, wrong credentials, no internet, time-out, rate limit (HTTP 429), TMDB server errors and unreadable responses each give a short message and the rest of the app keeps working. Short outages are retried automatically.

### TMDB terms (please read)
TMDB's API terms of use (themoviedb.org/api-terms-of-use, last updated 20 October 2023 as far as I could read them) say, in summary:
- **Non-commercial use only** without a written agreement with TMDB.
- **Attribution is required**: the notice below, with the official TMDB logo, in an About/Credits-type place.
- **Restrictions on machine learning / AI**: you must not use TMDB content "in connection with, including for training" an ML or AI based application, and must not train or validate models with TMDB content.
- Cached TMDB data must not be kept longer than six months.

How MovieMind is built around this:
- **No TMDB data is used to train, tune or evaluate any model.** Training uses only your own 600-movie corpus. A test (`NoTmdbInMlPipelineTests`) checks that the ML modules never import TMDB code.
- **MovieMind's classifier is not run on TMDB descriptions by default.** TMDB content is only displayed.
- The only link from the NLP part to TMDB goes the other way: the genres MovieMind predicts for *your own text* are used as a **search filter** to list real movies.
- Nothing from TMDB is saved to disk; results are cached in memory for one hour only.
- An **opt-in switch** exists for running the classifier on TMDB descriptions (adds an *Analyze with MovieMind* button and a genre comparison with TMDB's own genres). It is **off by default** because it may fall under the ML clause above. Turn it on only after you are comfortable with that (ideally after asking TMDB support): add `MOVIEMIND_ANALYZE_TMDB_TEXT=1` to `.env`.

The clause is broad and I could not confirm how TMDB interprets it for a project like this, so read the terms yourself and, if in doubt, ask TMDB via their support forum before publishing the app.

### Attribution
> This product uses TMDB and the TMDB APIs but is not endorsed, certified, or otherwise approved by TMDB.

TMDB also requires its **official logo**. Download an approved logo from themoviedb.org/about/logos-attribution and save it as `assets/tmdb_logo.svg` (or `.png`). MovieMind then shows it automatically next to the notice. The logo is not bundled here because it must come unmodified from TMDB.

### Running the automated tests
```bat
python -m unittest discover -s tests -v
```
The 47 tests use fake credentials and fake TMDB responses (no internet needed). They cover credential loading, request building, every error type, missing poster/description/date/rating, the Streamlit pages, and that credentials never leak into messages or source files. They do **not** prove that your real TMDB account works; use `python check_tmdb.py` for that.
