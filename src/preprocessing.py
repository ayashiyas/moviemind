"""
Text preprocessing for MovieMind.

Pipeline (each step is a small function so it can be explained / tested):

    raw text
      -> handle_missing      : None / NaN / non-string -> ""
      -> clean_text          : lowercase, expand contractions, strip punctuation,
                               digits and special characters, collapse spaces
      -> tokenize            : NLTK RegexpTokenizer
      -> remove_stopwords    : NLTK English stop-words, BUT negations are kept
      -> lemmatize_tokens    : NLTK WordNetLemmatizer
      -> " ".join(tokens)    : one clean string ready for TF-IDF

The cleaning is deliberately light: single words that look unimportant
("not", "never", "against") can still carry genre signal.
"""
from __future__ import annotations

import re
from functools import lru_cache

import nltk
from nltk.tokenize import RegexpTokenizer

# Words that NLTK lists as stop-words but that we KEEP because they carry
# meaning (negation / opposition). "never", "none", "without" and "cannot"
# are not in NLTK's list but are listed so the intent is explicit.
KEEP_WORDS = {"no", "nor", "not", "never", "none", "neither", "without",
              "cannot", "against"}

# Contractions are expanded BEFORE punctuation is removed, otherwise
# "don't" would become "don" + "t" and the negation would be lost.
_CONTRACTIONS = [
    (r"\bcan't\b", "can not"),
    (r"\bcannot\b", "can not"),
    (r"\bwon't\b", "will not"),
    (r"\bshan't\b", "shall not"),
    (r"n't\b", " not"),
    (r"'re\b", " are"),
    (r"'ve\b", " have"),
    (r"'ll\b", " will"),
    (r"'d\b", " would"),
    (r"'m\b", " am"),
    (r"'s\b", ""),          # possessive / "is": no information for genre
]

_TOKENIZER = RegexpTokenizer(r"[a-z]+")
_NLTK_RESOURCES = ["stopwords", "wordnet", "omw-1.4"]


def ensure_nltk_resources() -> None:
    """Download the NLTK data we need (only once, needs internet the first time)."""
    for name in _NLTK_RESOURCES:
        try:
            if name == "stopwords":
                from nltk.corpus import stopwords
                stopwords.words("english")
            elif name == "wordnet":
                from nltk.stem import WordNetLemmatizer
                WordNetLemmatizer().lemmatize("tests")
            else:
                nltk.data.find("corpora/omw-1.4.zip")
        except (LookupError, OSError):
            ok = nltk.download(name, quiet=True)
            if not ok and name != "omw-1.4":
                raise RuntimeError(
                    f"NLTK resource '{name}' could not be downloaded. Connect to "
                    f"the internet once and run:  python -m nltk.downloader {name}"
                )


@lru_cache(maxsize=1)
def _resources():
    """Load stop-words and the lemmatizer once."""
    ensure_nltk_resources()
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    stop = set(stopwords.words("english")) - KEEP_WORDS
    return stop, WordNetLemmatizer()


# --------------------------------------------------------------------------
# Individual steps
# --------------------------------------------------------------------------
def handle_missing(text) -> str:
    """Step 1: turn None / NaN / non-strings into an empty string."""
    if text is None or not isinstance(text, str):
        return ""
    return text


def clean_text(text: str) -> str:
    """Step 2: lowercase, expand contractions, remove punctuation/digits/specials."""
    text = handle_missing(text).lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")     # curly apostrophes
    for pattern, replacement in _CONTRACTIONS:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"[^a-z\s]", " ", text)       # keep letters only (hyphens -> space)
    return re.sub(r"\s+", " ", text).strip()    # collapse extra whitespace


def tokenize(text: str) -> list[str]:
    """Step 3: split into word tokens with NLTK's RegexpTokenizer."""
    return _TOKENIZER.tokenize(text)


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Step 4: drop common stop-words (negations are kept) and 1-letter tokens."""
    stop, _ = _resources()
    return [t for t in tokens if t not in stop and len(t) > 1]


@lru_cache(maxsize=50000)
def _lemma(word: str) -> str:
    _, lemmatizer = _resources()
    # verb first ("running" -> "run"), then noun ("mysteries" -> "mystery")
    return lemmatizer.lemmatize(lemmatizer.lemmatize(word, pos="v"), pos="n")


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    """Step 5: reduce each word to its dictionary form with WordNet."""
    return [_lemma(t) for t in tokens]


# --------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------
def preprocess_tokens(text) -> list[str]:
    """Run the whole pipeline and return the list of tokens."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return lemmatize_tokens(remove_stopwords(tokenize(cleaned)))


def preprocess_text(text) -> str:
    """Run the whole pipeline and return one clean string ('' if nothing is left)."""
    return " ".join(preprocess_tokens(text))


def preprocess_series(series):
    """Apply :func:`preprocess_text` to a pandas Series."""
    return series.apply(preprocess_text)
