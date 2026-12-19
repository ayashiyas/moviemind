"""
MovieMind - Understand movies through Natural Language Processing.

Run with:  streamlit run app.py
(Train first with:  python train.py)
"""
from __future__ import annotations

import base64
import html
import json
import random

import pandas as pd
import sklearn
import streamlit as st

from src import config, tmdb
from src.corpus import corpus_summary, load_corpus
from src.explanation import explain_prediction
from src.prediction import MovieMindPredictor, slugify, validate_input
from src.recommendation import Recommender
from src.visuals import GENRE_COLORS

st.set_page_config(page_title="MovieMind", page_icon="🎬", layout="wide",
                   initial_sidebar_state="expanded")

PAGES = ["🎬 Movie Analyzer", "🎞️ Discover Movies", "📊 Model Performance", "🗂️ Corpus Explorer", "ℹ️ About MovieMind"]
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

.mm-chip.muted { color:#9CA3AF; border-color:#2A2A40; background:#1B1B33; }
.mm-meta { color: var(--muted); font-size:.92rem; margin:.15rem 0 .35rem 0; }
.mm-star { color:#FACC15; font-weight:600; }
.mm-tmdb-overview { color:#CBD0E6; line-height:1.55; font-size:.94rem; margin:.5rem 0 .4rem 0; }
.mm-poster-ph { aspect-ratio: 2 / 3; display:flex; flex-direction:column; align-items:center; justify-content:center;
  border-radius:10px; border:1px dashed var(--line); background:#0F0F1E; color:var(--muted); font-size:1.6rem; }
.mm-poster-ph span { font-size:.78rem; margin-top:.3rem; }
.mm-attrib { color: var(--muted); font-size:.82rem; line-height:1.5; margin-top:1.2rem;
  padding-top:.8rem; border-top:1px solid var(--line); }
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
# TMDB helpers (real-movie data; credentials come from environment variables)
# --------------------------------------------------------------------------
TMDB_ANALYSIS = tmdb.analysis_of_tmdb_text_enabled()   # opt-in switch, default OFF (see README)


@st.cache_data(ttl=config.TMDB_CACHE_SECONDS, show_spinner=False)
def cached_search(query: str, page: int) -> dict:
    return tmdb.get_client().search_movies(query, page)


@st.cache_data(ttl=config.TMDB_CACHE_SECONDS, show_spinner=False)
def cached_popular(page: int) -> dict:
    return tmdb.get_client().popular_movies(page)


@st.cache_data(ttl=config.TMDB_CACHE_SECONDS, show_spinner=False)
def cached_discover(genres: tuple, match_all: bool, year: int, min_rating: float,
                    sort_by: str, page: int) -> dict:
    return tmdb.get_client().discover_movies(list(genres), match_all, year or None,
                                             min_rating, sort_by, page)


def show_tmdb_error(err: tmdb.TMDBError) -> None:
    """Friendly message for every kind of TMDB problem (the app keeps working)."""
    if err.kind == "not_configured":
        tmdb_setup_card()
    elif err.kind == "auth":
        st.error(f"{err.message} Run `python check_tmdb.py` to test your credentials.")
    elif err.kind in {"network", "timeout", "rate_limit", "server"}:
        st.warning(f"{err.message} The rest of MovieMind still works offline.")
    else:
        st.warning(err.message)


def tmdb_fetch(fn, *args):
    """Call a cached TMDB function; show a friendly message and return None on failure."""
    try:
        return fn(*args)
    except tmdb.TMDBError as err:
        show_tmdb_error(err)
        return None


def tmdb_setup_card() -> None:
    st.info("TMDB is not connected yet. MovieMind works fine without it; add your free TMDB "
            "credentials to unlock real movie search, popular movies, posters and discovery.")
    st.markdown("Create a `.env` file in the project folder (it is ignored by Git), then restart the app:")
    st.code("copy .env.example .env\nnotepad .env\nstreamlit run app.py", language="bat")
    st.caption("Put your TMDB API key or API Read Access Token after the `=` sign in `.env`. "
               "Never paste it into a Python file.")


def tmdb_logo_html() -> str:
    """Show the official TMDB logo if you saved it in assets/ (see README); otherwise nothing."""
    for name in config.TMDB_LOGO_CANDIDATES:
        path = config.ASSETS_DIR / name
        if path.exists():
            mime = "image/svg+xml" if name.endswith(".svg") else "image/png"
            data = base64.b64encode(path.read_bytes()).decode()
            return f'<img src="data:{mime};base64,{data}" alt="TMDB logo" style="height:22px;margin:.2rem 0">'
    return ""


def tmdb_attribution() -> None:
    st.markdown(H(f'<div class="mm-attrib">{tmdb_logo_html()}<br>{html.escape(config.TMDB_ATTRIBUTION)}</div>'),
                unsafe_allow_html=True)


def shorten(text: str, limit: int = 380) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(".,;:!? ") + "…"


def show_url_image(url: str, caption: str) -> None:
    try:
        st.image(url, caption=None, width="stretch")
    except Exception:
        st.image(url, use_container_width=True)


def send_to_analyzer(movie: dict) -> None:
    """Callback (only when the analysis switch is on): open the Analyzer with a TMDB description."""
    st.session_state["description_input"] = movie["overview"]
    st.session_state["analyzed_text"] = movie["overview"]
    st.session_state["source_movie"] = movie
    st.session_state["page"] = PAGES[0]


def tmdb_card(movie: dict, prefix: str) -> None:
    """One TMDB movie: poster (or placeholder), title, date, rating, genres, description."""
    with st.container(border=True):
        left, right = st.columns([1, 4])
        with left:
            if movie["poster_url"]:
                show_url_image(movie["poster_url"], movie["title"])
            else:
                st.markdown('<div class="mm-poster-ph">🎬<span>No poster</span></div>', unsafe_allow_html=True)
        with right:
            when = movie["year"] or "Release date unknown"
            if movie["rating"] is not None:
                rating = (f'<span class="mm-star">★ {movie["rating"]:.1f}</span> '
                          f'({movie["vote_count"]:,} votes)')
            else:
                rating = "No rating yet"
            chips = "".join(chip(g, True) for g in movie["moviemind_genres"])
            chips += "".join(f'<span class="mm-chip sm muted">{html.escape(g)}</span>'
                             for g in movie["other_genres"])
            overview = (html.escape(shorten(movie["overview"])) if movie["overview"]
                        else "<i>No description available.</i>")
            st.markdown(H(
                f'<div class="mm-movie-title">{html.escape(movie["title"])}</div>'
                f'<div class="mm-meta">{html.escape(str(when))} · {rating}</div>'
                f'<div>{chips}</div><p class="mm-tmdb-overview">{overview}</p>'), unsafe_allow_html=True)
            if TMDB_ANALYSIS:
                ok, _ = validate_input(movie["overview"])
                st.button("Analyze with MovieMind", key=f"{prefix}_analyze_{movie['id']}",
                          on_click=send_to_analyzer, args=(movie,), disabled=not ok,
                          help=None if ok else "This movie has no usable description to analyse.")


def render_tmdb_results(data: dict | None, prefix: str, limit: int | None = None) -> None:
    if data is None:
        return
    movies = data["results"][:limit] if limit else data["results"]
    if not movies:
        st.info("No movies found. Try different words or filters.")
        return
    st.caption(f"{data['total_results']:,} results · page {data['page']} of {data['total_pages']}")
    for movie in movies:
        tmdb_card(movie, prefix)


def source_banner(text: str, predicted: list[str]) -> None:
    """Shown only when a TMDB description was sent to the Analyzer (opt-in switch)."""
    movie = st.session_state.get("source_movie")
    if not movie or movie.get("overview") != text:
        return
    st.markdown("### Compared with TMDB's genres")
    left, right = st.columns([1, 5])
    with left:
        if movie["poster_url"]:
            show_url_image(movie["poster_url"], movie["title"])
    with right:
        theirs, mine = movie["moviemind_genres"], list(predicted)
        agree = [g for g in mine if g in theirs]
        only_tmdb = [g for g in theirs if g not in mine]
        only_mm = [g for g in mine if g not in theirs]
        fmt = lambda gs: "".join(chip(g, True) for g in gs) or '<span class="mm-muted">none</span>'
        st.markdown(H(
            f'<div class="mm-movie-title">{html.escape(movie["title"])} <span class="mm-meta">({html.escape(movie["year"] or "n/a")})</span></div>'
            f'<div class="mm-meta">TMDB lists (within MovieMind\'s six genres): {fmt(theirs)}</div>'
            f'<div class="mm-meta">Both agree: {fmt(agree)}</div>'
            f'<div class="mm-meta">Only TMDB: {fmt(only_tmdb)} &nbsp; Only MovieMind: {fmt(only_mm)}</div>'),
            unsafe_allow_html=True)
        if not theirs:
            st.caption("None of TMDB's genres for this movie are among MovieMind's six genres.")
    st.caption("TMDB's genres are shown only for comparison. They are never used to train or tune any model.")


def tmdb_genre_suggestions(predicted: list[str]) -> None:
    """Use MovieMind's predicted genres as a TMDB filter and show real movies in those genres."""
    st.markdown("### Real movies in these genres (TMDB)")
    if not tmdb.is_configured():
        st.info("Connect TMDB to see real movies in the predicted genres with posters and ratings. "
                "Open **Discover Movies** in the sidebar for the setup steps.")
        return
    genres = tuple(predicted[:2])
    data = tmdb_fetch(cached_discover, genres, True, 0, 0.0, "popularity.desc", 1)
    if data is not None and not data["results"] and len(genres) > 1:
        data = tmdb_fetch(cached_discover, genres, False, 0, 0.0, "popularity.desc", 1)
    render_tmdb_results(data, "sugg", limit=5)
    if data is not None and data["results"]:
        st.caption(f"Popular real movies in: {', '.join(genres)}. MovieMind's prediction is used as the search filter; "
                   "these are ranked by TMDB popularity, not by text similarity to your description.")
    tmdb_attribution()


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
        st.session_state.pop("source_movie", None)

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
        source = st.session_state.get("source_movie")
        if source and source.get("overview") != st.session_state["analyzed_text"]:
            st.session_state.pop("source_movie", None)      # the text was edited: no longer a TMDB movie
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
    source_banner(text, result["predicted"])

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

    if result["predicted"]:
        tmdb_genre_suggestions(result["predicted"])

    with st.expander("See the preprocessed text and recognised terms"):
        st.write(f"**Preprocessed text:** {result['clean_text']}")
        st.write(f"**TF-IDF terms recognised:** {result['known_terms']}")


# --------------------------------------------------------------------------
# Page 2: Discover Movies (TMDB)
# --------------------------------------------------------------------------
def page_discover() -> None:
    st.title("Discover Movies")
    st.caption("Real movies from TMDB: search by title, browse what is popular, or filter by MovieMind's six genres.")
    if not tmdb.is_configured():
        tmdb_setup_card()
        tmdb_attribution()
        return

    tab_search, tab_popular, tab_discover = st.tabs(["🔍 Search", "🔥 Popular", "🧭 Discover"])
    with tab_search:
        query = st.text_input("Movie title", key="tmdb_query", placeholder="e.g. Alien, Inception, Notting Hill")
        if query.strip():
            page_no = st.number_input("Page", 1, config.TMDB_MAX_PAGE, 1, key=f"tmdb_search_page_{query.strip()}")
            render_tmdb_results(tmdb_fetch(cached_search, query.strip(), int(page_no)), "search")
        else:
            st.info("Type a movie title to search TMDB.")
    with tab_popular:
        page_no = st.number_input("Page", 1, config.TMDB_MAX_PAGE, 1, key="tmdb_popular_page")
        render_tmdb_results(tmdb_fetch(cached_popular, int(page_no)), "popular")
    with tab_discover:
        c1, c2 = st.columns([3, 2])
        genres = c1.multiselect("Genres (MovieMind's six)", config.GENRES, key="tmdb_genres")
        mode = c2.radio("Match", ["Any selected genre", "All selected genres"], key="tmdb_mode")
        c3, c4, c5 = st.columns(3)
        year = c3.number_input("Release year (0 = any)", 0, 2100, 0, step=1, key="tmdb_year")
        min_rating = c4.slider("Minimum rating", 0.0, 9.0, 0.0, 0.5, key="tmdb_rating")
        sort_label = c5.selectbox("Sort by", list(config.TMDB_SORT_OPTIONS), key="tmdb_sort")
        page_no = st.number_input("Page", 1, config.TMDB_MAX_PAGE, 1, key="tmdb_discover_page")
        data = tmdb_fetch(cached_discover, tuple(genres), mode.startswith("All"), int(year),
                          float(min_rating), config.TMDB_SORT_OPTIONS[sort_label], int(page_no))
        render_tmdb_results(data, "discover")

    if not TMDB_ANALYSIS:
        st.caption("Descriptions from TMDB are shown for reading only. MovieMind's classifier is not run on them "
                   "by default (see the README section on TMDB terms).")
    tmdb_attribution()


# --------------------------------------------------------------------------
# Page 3: Model Performance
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
# Page 4: Corpus Explorer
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
# Page 5: About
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
        st.write("Python · Pandas · NumPy · NLTK · Scikit-learn · Matplotlib · Seaborn · Joblib · Streamlit · "
                 "Requests · python-dotenv · TMDB API (movie search, posters, ratings)")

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

    st.markdown("#### Credits and data sources")
    st.write("Movie classification, explanation and corpus recommendations use only the supplied 600-movie corpus. "
             "Real movie search, posters, ratings and release dates on the Discover page come from TMDB. "
             "No TMDB data is used to train or evaluate the models.")
    tmdb_attribution()


# --------------------------------------------------------------------------
# Navigation
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎬 MovieMind")
    st.caption("Understand movies through Natural Language Processing.")
    page = st.radio("Navigation", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    st.caption(f"Best model: **{predictor.best_model}**")
    st.caption(f"Trained: {meta.get('trained_at', 'unknown')}")
    if meta.get("sklearn_version") and meta["sklearn_version"] != sklearn.__version__:
        st.warning(f"Models were trained with scikit-learn {meta['sklearn_version']} "
                   f"(installed: {sklearn.__version__}). Retrain with `python train.py` if you see problems.")
    st.caption(config.TMDB_ATTRIBUTION)

# Streamlit forgets a text box's value while its page is not shown; re-assigning keeps it.
for _key in ("description_input", "tmdb_query"):
    if _key in st.session_state:
        st.session_state[_key] = st.session_state[_key]

{"🎬 Movie Analyzer": page_analyzer, "🎞️ Discover Movies": page_discover,
 "📊 Model Performance": page_performance, "🗂️ Corpus Explorer": page_corpus,
 "ℹ️ About MovieMind": page_about}[page]()
