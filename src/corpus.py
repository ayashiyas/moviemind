"""
Loading and preparing the MovieMind corpus.

Real schema of dataset/movie_corpus.csv (inspected, not assumed):
    movie_id, title, description, primary_genre, genres, source_type,
    source_reference, language
`genres` is pipe-separated ("Horror|Mystery"), primary genre first.
dataset/corpus_annotations.csv has movie_id, primary_genre, secondary_genres, ...

Only `description` is used as a text feature. Titles / IDs / source columns are
kept for display (e.g. recommendations) but are never given to a model.
"""
from __future__ import annotations

import warnings

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

from . import config
from .preprocessing import preprocess_series

REQUIRED_COLUMNS = ["movie_id", "title", config.TEXT_COLUMN,
                    config.PRIMARY_COLUMN, config.GENRES_COLUMN]


def load_corpus(path=config.CORPUS_FILE, annotations_path=config.ANNOTATIONS_FILE,
                add_clean_text: bool = True) -> pd.DataFrame:
    """
    Load movie_corpus.csv and add helper columns:
      labels          list of genres (from the `genres` column)
      n_labels        number of genres
      is_multi_label  True if more than one genre
      word_count      number of words in the description
      clean_text      preprocessed description (if add_clean_text)
    """
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Corpus file not found: {path}. Put movie_corpus.csv in the dataset/ folder."
        ) from exc

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"movie_corpus.csv is missing required columns: {missing}")

    # Basic validity: drop rows with an empty description or no genre.
    before = len(df)
    df[config.TEXT_COLUMN] = df[config.TEXT_COLUMN].fillna("").astype(str).str.strip()
    df = df[(df[config.TEXT_COLUMN] != "") & df[config.GENRES_COLUMN].notna()].copy()
    if len(df) < before:
        warnings.warn(f"Dropped {before - len(df)} rows with empty description/genres.")

    df["labels"] = df[config.GENRES_COLUMN].apply(
        lambda s: [g.strip() for g in str(s).split(config.LABEL_SEPARATOR) if g.strip()])
    unknown = {g for labels in df["labels"] for g in labels} - set(config.GENRES)
    if unknown:
        raise ValueError(f"Unknown genre labels in corpus: {sorted(unknown)}")

    df["n_labels"] = df["labels"].str.len()
    df["is_multi_label"] = df["n_labels"] > 1
    df["word_count"] = df[config.TEXT_COLUMN].str.split().str.len()
    df = df.reset_index(drop=True)

    _check_annotations(df, annotations_path)
    if add_clean_text:
        df["clean_text"] = preprocess_series(df[config.TEXT_COLUMN])
    return df


def _check_annotations(df: pd.DataFrame, annotations_path) -> None:
    """Basic consistency check against corpus_annotations.csv (warn only)."""
    try:
        ann = pd.read_csv(annotations_path)
    except FileNotFoundError:
        return
    if not {"movie_id", "primary_genre", "secondary_genres"} <= set(ann.columns):
        return
    ann = ann.set_index("movie_id")
    mismatches = 0
    for _, row in df.iterrows():
        if row["movie_id"] not in ann.index:
            mismatches += 1
            continue
        a = ann.loc[row["movie_id"]]
        sec = [] if str(a["secondary_genres"]).lower() == "none" else \
            [g.strip() for g in str(a["secondary_genres"]).split(config.LABEL_SEPARATOR)]
        if [a["primary_genre"]] + sec != row["labels"]:
            mismatches += 1
    if mismatches:
        warnings.warn(f"{mismatches} records differ between corpus and annotation file.")


def make_label_binarizer() -> MultiLabelBinarizer:
    """MultiLabelBinarizer with a FIXED genre order (so columns never move)."""
    return MultiLabelBinarizer(classes=config.GENRES)


def split_corpus(df: pd.DataFrame, test_size: float = config.TEST_SIZE,
                 random_state: int = config.RANDOM_STATE):
    """
    Reproducible train/test split, stratified on the primary genre so each
    genre has the same share in both sets.
    """
    return train_test_split(df, test_size=test_size, random_state=random_state,
                            stratify=df[config.PRIMARY_COLUMN])


def corpus_summary(df: pd.DataFrame) -> dict:
    """Numbers shown on the Corpus Explorer page (all computed from the data)."""
    primary = df[config.PRIMARY_COLUMN].value_counts().reindex(config.GENRES).fillna(0).astype(int)
    all_labels = df["labels"].explode().value_counts().reindex(config.GENRES).fillna(0).astype(int)
    return {
        "n_movies": int(len(df)),
        "primary_counts": primary,
        "label_occurrences": all_labels,
        "n_single": int((~df["is_multi_label"]).sum()),
        "n_multi": int(df["is_multi_label"].sum()),
        "avg_words": float(df["word_count"].mean()),
        "median_words": float(df["word_count"].median()),
        "min_words": int(df["word_count"].min()),
        "max_words": int(df["word_count"].max()),
    }
