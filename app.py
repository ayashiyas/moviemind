"""
MovieMind - Understand movies through Natural Language Processing.

Run with:  streamlit run app.py
(Train first with:  python train.py)
"""
from __future__ import annotations

import html
import json
import random

import pandas as pd
import sklearn
import streamlit as st

from src import config
from src.corpus import corpus_summary, load_corpus
from src.explanation import explain_prediction
from src.prediction import MovieMindPredictor, slugify
from src.recommendation import Recommender
from src.visuals import GENRE_COLORS

st.set_page_config(page_title="MovieMind", page_icon="🎬", layout="wide",
                   initial_sidebar_state="expanded")

PAGES = ["🎬 Movie Analyzer", "📊 Model Performance", "🗂️ Corpus Explorer", "ℹ️ About MovieMind"]
PLOTS = config.PLOTS_DIR

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
CSS = """
<style>
:root { --bg:#0B0B14; --card:#151526; --card2:#1B1B33; --line:#2A2A40; --text:#E5E7EB;
        --muted:#9CA3AF; --purple:#8B5CF6; --blue:#3B82F6; }
.stApp { background: radial-gradient(1200px 500px at 10% -10%, #1d1440 0%, transparent 60%),
                     radial-gradient(900px 500px at 100% 0%, #10224a 0%, transparent 55%), var(--bg); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 1180px; }
h1,h2,h3 { letter-spacing: -0.01em; }
section[data-testid="stSidebar"] { background: #0F0F1E; border-right: 1px solid var(--line); }

.mm-hero { position:relative; padding: 2.2rem 2.4rem 2rem 3.4rem; border-radius: 18px;
  background: linear-gradient(120deg, #1a1236 0%, #14173a 55%, #0f2147 100%);
  border: 1px solid var(--line); margin-bottom: 1.4rem; overflow:hidden; }
.mm-hero:before { content:""; position:absolute; left:0; top:0; bottom:0; width:26px;
  background: repeating-linear-gradient(to bottom, transparent 0 10px, #0B0B14 10px 22px);
  border-right: 1px solid var(--line); opacity:.9; }
.mm-title { font-family: "Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;
  font-size: 3.1rem; font-weight: 700; line-height: 1.05; margin:0;
  background: linear-gradient(90deg,#C4B5FD,#8B5CF6 45%,#60A5FA); -webkit-background-clip:text;
  background-clip:text; color: transparent; }
.mm-sub { font-size:1.15rem; color:#C7CBEA; font-style: italic; margin:.35rem 0 .9rem 0; }
.mm-intro { color: var(--muted); max-width: 46rem; line-height:1.6; margin:0; }

.mm-card { background: var(--card); border:1px solid var(--line); border-radius:14px;
  padding: 1.1rem 1.25rem; margin-bottom: 1rem; }
.mm-card h4 { margin:0 0 .6rem 0; font-size:1.05rem; }
.mm-muted { color: var(--muted); font-size:.88rem; }
.mm-chip { display:inline-block; padding:.28rem .8rem; margin:.15rem .35rem .15rem 0; border-radius:999px;
  font-weight:600; font-size:.92rem; border:1px solid; }
.mm-chip.sm { padding:.1rem .55rem; font-size:.78rem; font-weight:600; }

.mm-bar-row { display:flex; align-items:center; gap:.7rem; margin:.45rem 0; }
.mm-bar-label { width:84px; font-size:.92rem; }
.mm-bar-track { position:relative; flex:1; height:12px; background:#0F0F1E; border-radius:8px; border:1px solid var(--line); }
.mm-bar-fill { height:100%; border-radius:8px; }
.mm-bar-thr { position:absolute; top:-4px; bottom:-4px; width:2px; background:#F9FAFB; opacity:.7; }
.mm-bar-val { width:52px; text-align:right; font-variant-numeric: tabular-nums; font-size:.9rem; }

.mm-term { display:flex; align-items:center; gap:.6rem; margin:.3rem 0; font-size:.92rem; }
.mm-term-name { width:46%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.mm-term-track { flex:1; height:8px; background:#0F0F1E; border-radius:6px; }
.mm-term-fill { height:100%; border-radius:6px; }

.mm-movie { background: var(--card2); border:1px solid var(--line); border-left:4px solid var(--purple);
  border-radius:12px; padding:.9rem 1.1rem; margin-bottom:.75rem; }
.mm-movie-head { display:flex; justify-content:space-between; align-items:baseline; gap:1rem; }
.mm-movie-title { font-family: "Iowan Old Style",Palatino,Georgia,serif; font-size:1.15rem; font-weight:700; }
.mm-sim { color:#A5B4FC; font-variant-numeric: tabular-nums; font-weight:600; white-space:nowrap; }
.mm-movie p { color:#CBD0E6; margin:.45rem 0 0 0; line-height:1.55; font-size:.94rem; }

.mm-stat { background: var(--card); border:1px solid var(--line); border-radius:14px; padding:1rem 1.2rem; }
.mm-stat .v { font-size:1.9rem; font-weight:700; color:#C4B5FD; line-height:1.1; }
.mm-stat .l { color: var(--muted); font-size:.88rem; }

.mm-best { background: linear-gradient(120deg,#2a1b5e,#17306b); border:1px solid #4c3a9a;
  border-radius:14px; padding:1.1rem 1.4rem; margin-bottom:1rem; }
.mm-best .n { font-family: Georgia,serif; font-size:1.7rem; font-weight:700; }

.mm-flow { display:flex; flex-wrap:wrap; gap:.5rem; align-items:center; margin:.4rem 0 1rem 0; }
.mm-flow span.s { background:var(--card2); border:1px solid var(--line); border-radius:10px; padding:.35rem .75rem; font-size:.9rem; }
.mm-flow span.a { color:var(--purple); }

div.stButton > button[kind="primary"] { background: linear-gradient(90deg,#7C3AED,#3B82F6); border:0; font-weight:600; }
textarea { font-size: 1rem !important; line-height:1.55 !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Small HTML helpers (all user / corpus text is escaped)
# --------------------------------------------------------------------------
def H(s: str) -> str:
    """Collapse whitespace so Markdown never mistakes indented HTML for a code block."""
    return " ".join(s.split())


def chip(genre: str, small: bool = False) -> str:
    c = GENRE_COLORS.get(genre, "#8B5CF6")
    return (f'<span class="mm-chip{" sm" if small else ""}" style="color:{c};'
            f'border-color:{c};background:{c}22">{html.escape(genre)}</span>')


def score_bars(scores: dict, threshold: float, predicted: list[str]) -> str:
    rows = []
    for genre, s in scores.items():
        c = GENRE_COLORS.get(genre, "#8B5CF6")
        opacity = 1.0 if genre in predicted else 0.4
        rows.append(
            f'<div class="mm-bar-row"><div class="mm-bar-label">{html.escape(genre)}</div>'
            f'<div class="mm-bar-track"><div class="mm-bar-fill" style="width:{s*100:.1f}%;background:{c};opacity:{opacity}"></div>'
            f'<div class="mm-bar-thr" style="left:{threshold*100:.1f}%"></div></div>'
            f'<div class="mm-bar-val">{s*100:.0f}%</div></div>')
    return H("".join(rows))


def term_bars(terms: list[dict], color: str) -> str:
    if not terms:
        return '<div class="mm-muted">No single word pushed this genre up noticeably.</div>'
    top = max(t["contribution"] for t in terms)
    rows = [f'<div class="mm-term"><div class="mm-term-name">{html.escape(t["term"])}</div>'
            f'<div class="mm-term-track"><div class="mm-term-fill" style="width:{t["contribution"]/top*100:.0f}%;background:{color}"></div></div></div>'
            for t in terms]
    return H("".join(rows))


def movie_card(row: pd.Series) -> str:
    genres = [g.strip() for g in str(row[config.GENRES_COLUMN]).split(",")]
    return H(
        f'<div class="mm-movie"><div class="mm-movie-head">'
        f'<span class="mm-movie-title">{html.escape(str(row["title"]))}</span>'
        f'<span class="mm-sim">similarity {row["similarity"]:.2f}</span></div>'
        f'<div style="margin-top:.35rem">{"".join(chip(g, True) for g in genres)}</div>'
        f'<p>{html.escape(str(row[config.TEXT_COLUMN]))}</p></div>')


def stat(value: str, label: str) -> str:
    return f'<div class="mm-stat"><div class="v">{value}</div><div class="l">{label}</div></div>'


def show_image(path, caption: str | None = None) -> None:
    """Display a saved plot (works on old and new Streamlit versions)."""
    if not path.exists():
        st.info(f"Plot `{path.name}` not found. Run `python train.py` to create it.")
        return
    try:
        st.image(str(path), caption=caption, width="stretch")
    except Exception:
        st.image(str(path), caption=caption, use_container_width=True)


# --------------------------------------------------------------------------
# Loading (cached, so models are read from disk once per session)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading MovieMind models ...")
def load_system():
    predictor = MovieMindPredictor()
    corpus = load_corpus()
    recommender = Recommender(predictor.vectorizer, corpus)
    return predictor, corpus, recommender


try:
    predictor, corpus_df, recommender = load_system()
except FileNotFoundError as err:
    st.error(f"{err}")
    st.code("python train.py", language="bash")
    st.stop()
except Exception as err:   # e.g. model pickled with a different scikit-learn version
    st.error(f"The saved models could not be loaded ({err}). Please retrain them on this "
             "computer with `python train.py`.")
    st.stop()

meta = predictor.metadata


# --------------------------------------------------------------------------
# Page 1: Movie Analyzer
# --------------------------------------------------------------------------
def page_analyzer() -> None:
    st.markdown(H("""
        <div class="mm-hero">
          <p class="mm-title">MovieMind</p>
          <p class="mm-sub">Understand movies through Natural Language Processing.</p>
          <p class="mm-intro">Paste a movie description. MovieMind predicts its genres, shows which words
          drove the prediction and finds the most similar movies in the corpus using TF-IDF and cosine similarity.</p>
        </div>"""), unsafe_allow_html=True)

    def load_sample() -> None:
        row = corpus_df.sample(1, random_state=random.randint(0, 10**6)).iloc[0]
        st.session_state["description_input"] = row[config.TEXT_COLUMN]
        st.session_state.pop("analyzed_text", None)

    st.text_area("Movie description", key="description_input", height=170,
                 placeholder="e.g. A retired detective is pulled back into a case when a message "
                             "from a missing colleague arrives on a spaceship drifting near Mars ...")

    with st.expander("⚙️ Analysis settings"):
        c1, c2 = st.columns(2)
        model_name = c1.selectbox("Classification model", predictor.model_names,
                                  index=predictor.model_names.index(predictor.best_model),
                                  help="The best model according to the test-set evaluation is pre-selected.")
        threshold = c2.slider("Genre threshold", 0.05, 0.95, predictor.default_threshold(model_name), 0.05,
                              key=f"thr_{slugify(model_name)}",
                              help="A genre is predicted when its score reaches this value. "
                                   "The default was tuned with cross-validation on the training set.")

    b1, b2, _ = st.columns([1.2, 1.6, 4])
    if b1.button("Analyze Movie", type="primary"):
        st.session_state["analyzed_text"] = st.session_state.get("description_input", "")
    b2.button("Try a corpus description", on_click=load_sample)

    if "analyzed_text" not in st.session_state:
        return

    text = st.session_state["analyzed_text"]
    result = predictor.predict(text, model_name, threshold)

    if result["status"] == "invalid":
        st.warning(result["message"])
        return

    # ---- predicted genres ------------------------------------------------
    st.markdown("### Predicted genres")
    if result["predicted"]:
        chips = "".join(chip(g) for g in result["predicted"])
        st.markdown(H(f'<div class="mm-card">{chips}<div class="mm-muted" style="margin-top:.5rem">'
                      f'Model: {html.escape(model_name)} &nbsp;·&nbsp; threshold {threshold:.2f}</div></div>'),
                    unsafe_allow_html=True)
    if result["status"] == "low_confidence":
        st.warning(result["message"])

    # ---- confidence ------------------------------------------------------
    if result["scores"]:
        st.markdown("### Confidence scores")
        note = ("SVM scores are calibrated with Platt scaling." if model_name == "SVM" else
                "These scores are not calibrated probabilities.")
        st.markdown(H(f'<div class="mm-card">{score_bars(result["scores"], threshold, result["predicted"])}'
                      f'<div class="mm-muted" style="margin-top:.7rem">Model estimates, not guaranteed probabilities. '
                      f'{note} The white line marks the threshold.</div></div>'), unsafe_allow_html=True)

    # ---- explanation -----------------------------------------------------
    if result["predicted"]:
        st.markdown("### Why these genres?")
        explanation = explain_prediction(
            result["vector"], result["predicted"], predictor.models[config.EXPLANATION_MODEL],
            predictor.genres, predictor.vectorizer.get_feature_names_out())
        cols = st.columns(min(len(result["predicted"]), 3))
        for i, genre in enumerate(result["predicted"]):
            with cols[i % len(cols)]:
                st.markdown(H(f'<div class="mm-card"><h4>{chip(genre)}</h4>'
                              f'{term_bars(explanation.get(genre, []), GENRE_COLORS.get(genre, "#8B5CF6"))}</div>'),
                            unsafe_allow_html=True)
        if model_name == config.EXPLANATION_MODEL:
            st.caption("Bars show coefficient × TF-IDF value of each word in your text for that genre "
                       "(Logistic Regression). Words are shown in their lemmatised form.")
        else:
            st.caption(f"{model_name} has no simple coefficient view, so Logistic Regression is used as an "
                       "auxiliary explanation model. Bars show coefficient × TF-IDF value of each word in your "
                       "text; they explain the Logistic Regression view of the text, which usually agrees with "
                       "but is not identical to the selected model.")

    # ---- recommendations -------------------------------------------------
    st.markdown("### Similar movies in the corpus")
    recs = recommender.recommend(result["vector"], result["clean_text"])
    if recs.empty:
        st.info("No similar movies were found for this description.")
    else:
        for _, row in recs.iterrows():
            st.markdown(movie_card(row), unsafe_allow_html=True)
        if recs.attrs.get("excluded_identical"):
            st.caption("The identical corpus record was left out of the recommendations.")

    with st.expander("See the preprocessed text and recognised terms"):
        st.write(f"**Preprocessed text:** {result['clean_text']}")
        st.write(f"**TF-IDF terms recognised:** {result['known_terms']}")


# --------------------------------------------------------------------------
# Page 2: Model Performance
# --------------------------------------------------------------------------
def page_performance() -> None:
    st.title("Model Performance")
    if not config.MODEL_COMPARISON_FILE.exists():
        st.error("No evaluation results found. Run `python train.py` first.")
        return
    comp = pd.read_csv(config.MODEL_COMPARISON_FILE)
    best = meta.get("best_model", comp.sort_values("F1 (micro)", ascending=False).iloc[0]["Model"])
    brow = comp[comp["Model"] == best].iloc[0]

    st.markdown(H(f'<div class="mm-best"><div class="mm-muted">Best model on the test set (highest micro-F1)</div>'
                  f'<div class="n">{html.escape(best)}</div>'
                  f'<div class="mm-muted">micro-F1 {brow["F1 (micro)"]:.3f} · macro-F1 {brow["F1 (macro)"]:.3f} · '
                  f'exact-match accuracy {brow["Subset Accuracy"]:.3f} · primary-genre accuracy {brow["Primary-Genre Accuracy"]:.3f}</div></div>'),
                unsafe_allow_html=True)
    st.caption(f"Evaluated on {meta.get('n_test', '?')} held-out movies (training set: {meta.get('n_train', '?')}). "
               "The corpus is synthetic and small, so differences of a few points between models are not reliable.")

    st.subheader("Comparison table")
    higher = [c for c in comp.columns if c not in ("Model", "Threshold", "Hamming Loss")]
    styled = (comp.style.format({c: "{:.3f}" for c in comp.columns if c != "Model"})
              .highlight_max(subset=higher, color="#4c3a9a")
              .highlight_min(subset=["Hamming Loss"], color="#4c3a9a"))
    st.dataframe(styled, hide_index=True)
    with st.expander("How to read these metrics"):
        st.markdown(
            "- **Subset (exact-match) accuracy**: the *whole* predicted genre set must equal the true set. Very strict for multi-label data.\n"
            "- **Primary-genre accuracy**: the top-scoring genre equals the movie's primary genre.\n"
            "- **Hamming loss**: share of individual movie–genre decisions that are wrong (lower is better).\n"
            "- **Micro** metrics pool all decisions; **macro** metrics average the six genres equally.\n"
            "- **Threshold**: tuned per model with cross-validation on the training set only. "
            "**CV F1** is the cross-validated micro-F1 on training data.")

    st.subheader("Charts")
    c1, c2 = st.columns(2)
    with c1:
        show_image(PLOTS / "model_performance_comparison.png")
    with c2:
        show_image(PLOTS / "per_genre_f1_heatmap.png")
    show_image(PLOTS / "precision_recall_f1_comparison.png")

    st.subheader("Classification reports and confusion matrices")
    tabs = st.tabs(list(config.MODEL_FILES))
    for tab, name in zip(tabs, config.MODEL_FILES):
        with tab:
            rep = config.RESULTS_DIR / f"classification_report_{slugify(name)}.txt"
            if rep.exists():
                st.code(rep.read_text(encoding="utf-8"), language="text")
            show_image(PLOTS / f"confusion_matrices_{slugify(name)}.png")
    st.subheader("Primary-genre confusion matrices")
    show_image(PLOTS / "primary_genre_confusion_matrices.png")

    if config.EVALUATION_REPORT_FILE.exists():
        with st.expander("Full evaluation report (results/evaluation_report.txt)"):
            st.code(config.EVALUATION_REPORT_FILE.read_text(encoding="utf-8"), language="text")


# --------------------------------------------------------------------------
# Page 3: Corpus Explorer
# --------------------------------------------------------------------------
def page_corpus() -> None:
    st.title("Corpus Explorer")
    s = corpus_summary(corpus_df)
    c = st.columns(4)
    c[0].markdown(stat(f"{s['n_movies']}", "movies in the corpus"), unsafe_allow_html=True)
    c[1].markdown(stat(f"{s['n_single']} / {s['n_multi']}", "single-label / multi-label"), unsafe_allow_html=True)
    c[2].markdown(stat(f"{s['avg_words']:.1f}", f"average words per description ({s['min_words']}–{s['max_words']})"),
                  unsafe_allow_html=True)
    c[3].markdown(stat("6", "genres"), unsafe_allow_html=True)
    st.write("")

    left, right = st.columns(2)
    with left:
        st.subheader("Movies per primary genre")
        show_image(PLOTS / "primary_genre_distribution.png")
        prim = s["primary_counts"].rename("Primary genre").to_frame()
        prim["All labels (primary + secondary)"] = s["label_occurrences"]
        st.dataframe(prim)
    with right:
        st.subheader("Description length")
        show_image(PLOTS / "description_length_distribution.png")
    st.subheader("Single-label vs multi-label")
    show_image(PLOTS / "single_vs_multi_label.png")

    st.subheader("Browse the corpus")
    f1, f2, f3 = st.columns([2, 2, 1.4])
    query = f1.text_input("Search title or description", placeholder="e.g. detective, island, robot")
    chosen = f2.multiselect("Genre filter", config.GENRES)
    mode = f3.radio("Filter on", ["Any label", "Primary genre"], horizontal=False)
    view = corpus_df
    if chosen:
        if mode == "Primary genre":
            view = view[view[config.PRIMARY_COLUMN].isin(chosen)]
        else:
            view = view[view["labels"].apply(lambda ls: any(g in ls for g in chosen))]
    if query.strip():
        q = query.strip()
        mask = (view["title"].str.contains(q, case=False, regex=False) |
                view[config.TEXT_COLUMN].str.contains(q, case=False, regex=False))
        view = view[mask]
    st.caption(f"{len(view)} movies match")
    table = view[["movie_id", "title", config.PRIMARY_COLUMN, config.GENRES_COLUMN, "word_count", config.TEXT_COLUMN]]
    table = table.rename(columns={config.PRIMARY_COLUMN: "primary genre", config.GENRES_COLUMN: "all genres",
                                  "word_count": "words", config.TEXT_COLUMN: "description"})
    st.dataframe(table, hide_index=True, height=360)

    st.subheader("Sample descriptions")
    if st.button("Show different samples") or "samples_seed" not in st.session_state:
        st.session_state["samples_seed"] = random.randint(0, 10**6)
    pool = view if len(view) >= 3 else corpus_df
    for _, row in pool.sample(min(3, len(pool)), random_state=st.session_state["samples_seed"]).iterrows():
        genres = [g.strip() for g in row[config.GENRES_COLUMN].split(config.LABEL_SEPARATOR)]
        st.markdown(H(f'<div class="mm-movie"><div class="mm-movie-head"><span class="mm-movie-title">{html.escape(row["title"])}</span>'
                      f'<span>{"".join(chip(g, True) for g in genres)}</span></div><p>{html.escape(row[config.TEXT_COLUMN])}</p></div>'),
                    unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Page 4: About
# --------------------------------------------------------------------------
def page_about() -> None:
    st.title("About MovieMind")
    st.markdown("**Objective.** Build an understandable NLP system that reads a movie description, predicts one or more "
                "genres (Action, Comedy, Romance, Horror, Sci-Fi, Mystery), explains the prediction and recommends similar "
                "movies from a corpus of 600 descriptions.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### What is NLP?")
        st.write("Natural Language Processing teaches computers to work with human language. Computers only understand "
                 "numbers, so text must first be cleaned and converted into numeric features before a model can learn from it.")
        st.markdown("#### What does TF-IDF do?")
        st.write("TF-IDF scores each word in a description. **Term frequency** rewards words used often in that description; "
                 "**inverse document frequency** lowers the weight of words that appear in many descriptions "
                 "(IDF = log(N / df), smoothed). A word like *ghost* is rare and informative, so it gets a high weight; "
                 "a word like *find* appears everywhere and gets a low weight. MovieMind uses unigrams and bigrams, "
                 "so phrases like *space station* are also features.")
        st.markdown("#### What does cosine similarity do?")
        st.write("Each description is a vector. Cosine similarity measures the angle between two vectors: 1 means they use "
                 "the same weighted words, 0 means they share none. The five movies with the highest similarity to your text "
                 "are recommended.")
    with c2:
        st.markdown("#### How do the classifiers work?")
        st.markdown(
            "- **Multinomial Naive Bayes** applies Bayes' rule and assumes words are independent given the genre. Fast and a strong text baseline.\n"
            "- **Logistic Regression** learns a weight for every word and turns the weighted sum into a score between 0 and 1. Its weights make it explainable.\n"
            "- **Linear SVM (LinearSVC)** finds the boundary that separates genres with the widest margin. Its raw scores are calibrated (Platt scaling) before being shown as confidence.\n\n"
            "Each model is wrapped in **One-vs-Rest**: one yes/no classifier per genre, so a movie can receive several genres.")
        st.markdown("#### Project workflow")
        steps = ["Corpus", "Preprocessing", "TF-IDF", "Train 3 models", "Evaluate", "Predict + explain", "Recommend"]
        st.markdown('<div class="mm-flow">' + '<span class="a">→</span>'.join(f'<span class="s">{s}</span>' for s in steps) + "</div>",
                    unsafe_allow_html=True)
        st.markdown("#### Technologies")
        st.write("Python · Pandas · NumPy · NLTK · Scikit-learn · Matplotlib · Seaborn · Joblib · Streamlit")

    st.markdown("#### Limitations and future improvements")
    l, r = st.columns(2)
    l.markdown(
        "- The corpus is **synthetic** (written by one AI model) and labelled by a single annotator; results will not transfer directly to real synopses.\n"
        "- Only 12.8 % of movies are multi-label, so multi-label behaviour is weakly tested.\n"
        "- Bag-of-words ignores word order and meaning (e.g. sarcasm).\n"
        "- Confidence values are model estimates, not guaranteed probabilities.")
    r.markdown(
        "- Add real movie synopses and human-validated labels.\n"
        "- Try word embeddings or transformer models for richer meaning.\n"
        "- Add metadata (year, cast, ratings) to the recommender.\n"
        "- Collect user feedback to improve labels over time.")


# --------------------------------------------------------------------------
# Navigation
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎬 MovieMind")
    st.caption("Understand movies through Natural Language Processing.")
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption(f"Best model: **{predictor.best_model}**")
    st.caption(f"Trained: {meta.get('trained_at', 'unknown')}")
    if meta.get("sklearn_version") and meta["sklearn_version"] != sklearn.__version__:
        st.warning(f"Models were trained with scikit-learn {meta['sklearn_version']} "
                   f"(installed: {sklearn.__version__}). Retrain with `python train.py` if you see problems.")

{PAGES[0]: page_analyzer, PAGES[1]: page_performance, PAGES[2]: page_corpus, PAGES[3]: page_about}[page]()
