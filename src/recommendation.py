"""
Content-based movie recommendation (TF-IDF + cosine similarity).

The user's description is converted to a TF-IDF vector (with the SAME
vectorizer used for classification) and compared with the vector of every
movie in the corpus. The five highest cosine similarities are returned.
Recommendations always come from dataset/movie_corpus.csv.
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from . import config


class Recommender:
    def __init__(self, vectorizer, corpus_df: pd.DataFrame):
        """
        corpus_df must contain `clean_text` (see corpus.load_corpus).
        The vectorizer is only TRANSFORMING here (it was fitted on the training
        split), so this index does not leak anything into classification.
        """
        self.df = corpus_df.reset_index(drop=True)
        self.matrix = vectorizer.transform(self.df["clean_text"])

    def recommend(self, x, clean_text: str, top_k: int = config.TOP_K_RECOMMENDATIONS) -> pd.DataFrame:
        """
        x          1 x n_features TF-IDF row of the user's description
        clean_text preprocessed description (used to skip the identical record)
        """
        sims = cosine_similarity(x, self.matrix).ravel()

        # If the input IS a corpus record, never recommend it to itself.
        same = (self.df["clean_text"] == clean_text).to_numpy()
        sims[same] = -1.0

        order = sims.argsort()[::-1]
        order = [i for i in order if sims[i] > 0][:top_k]   # ignore zero-similarity items
        out = self.df.iloc[order][["movie_id", "title", config.TEXT_COLUMN, config.GENRES_COLUMN]].copy()
        out["similarity"] = sims[order]
        out[config.GENRES_COLUMN] = out[config.GENRES_COLUMN].str.replace(
            config.LABEL_SEPARATOR, ", ", regex=False)
        out.attrs["excluded_identical"] = int(same.sum())
        return out.reset_index(drop=True)
