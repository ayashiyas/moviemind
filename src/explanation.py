"""
Prediction explanation for MovieMind.

For Logistic Regression every genre has its own binary classifier with one
coefficient w_j per TF-IDF feature j. The classifier's score before the
sigmoid is  b + sum_j(w_j * x_j).  So the term  w_j * x_j  is exactly how much
feature j (a word or bigram that is IN the user's text, x_j > 0) pushed that
genre's score up or down.  We rank these contributions and show the strongest
positive ones. These are the real numbers used by the model, not keywords
picked at random.

If the selected model is Naive Bayes or SVM (which have no easy coefficient
view), Logistic Regression is used as an auxiliary explanation model;
the app states this clearly.
"""
from __future__ import annotations

import numpy as np

from . import config


def explain_prediction(x, genres_to_explain: list[str], lr_model, genre_order: list[str],
                       feature_names: np.ndarray, top_n: int = config.TOP_N_TERMS) -> dict:
    """
    Parameters
    ----------
    x                 1 x n_features sparse TF-IDF row of the user's text
    genres_to_explain predicted genres to explain
    lr_model          fitted OneVsRestClassifier(LogisticRegression)
    genre_order       label order of the binarizer (same as lr_model.estimators_)
    feature_names     vectorizer.get_feature_names_out()

    Returns {genre: [ {term, contribution, tfidf, coefficient}, ... ]}
    sorted by contribution (strongest first). Only terms that push the genre
    UP are returned.
    """
    x = x.tocsr()
    cols, values = x.indices, x.data           # features present in this text
    explanation = {}
    for genre in genres_to_explain:
        if genre not in genre_order:
            continue
        coef = lr_model.estimators_[genre_order.index(genre)].coef_.ravel()
        contrib = coef[cols] * values
        order = np.argsort(contrib)[::-1]
        terms = [{"term": str(feature_names[cols[i]]),
                  "contribution": float(contrib[i]),
                  "tfidf": float(values[i]),
                  "coefficient": float(coef[cols[i]])}
                 for i in order[:top_n] if contrib[i] > 0]
        explanation[genre] = terms
    return explanation
