"""
TMDB (The Movie Database) client for MovieMind.

What this module does
---------------------
* reads credentials from ENVIRONMENT VARIABLES only (never hard-coded)
* searches movies, lists popular movies, discovers movies by genre/year/rating
* turns TMDB's raw JSON into one tidy dict per movie (missing posters, empty
  descriptions, missing dates and missing ratings are handled)
* converts every failure (no credentials, bad key, no internet, time-out,
  rate limit, server error, odd response) into a TMDBError with a short,
  user-friendly message

Security notes
--------------
* Error messages never contain the request URL, because for the v3 API key
  the key travels in the query string and would leak into messages/logs.
* Exceptions from the `requests` library are replaced (`from None`) for the
  same reason.
* Credentials objects hide their values in repr().

Terms note: nothing from TMDB is used to train or evaluate any model, and
nothing from TMDB is written to disk by this project.
"""
from __future__ import annotations

import os
import re

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import config

try:                                    # optional: load a local .env file
    from dotenv import load_dotenv
except ImportError:                     # python-dotenv not installed -> use real env vars only
    load_dotenv = None

ENV_API_KEY = "TMDB_API_KEY"
ENV_TOKEN = "TMDB_READ_ACCESS_TOKEN"


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------
class TMDBError(Exception):
    """A TMDB problem with a machine-readable `kind` and a safe, readable `message`."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind          # not_configured | auth | not_found | rate_limit |
        self.message = message    # server | timeout | network | bad_response | bad_request


# --------------------------------------------------------------------------
# Credentials (environment variables only)
# --------------------------------------------------------------------------
class Credentials:
    """Holds a v3 API key and/or a v4 read-access token. Values are hidden in repr()."""

    def __init__(self, api_key: str | None = None, bearer_token: str | None = None):
        self.api_key = api_key or None
        self.bearer_token = bearer_token or None

    @property
    def configured(self) -> bool:
        return bool(self.api_key or self.bearer_token)

    @property
    def kind(self) -> str:
        if self.bearer_token:
            return "API Read Access Token"
        return "API Key (v3)" if self.api_key else "none"

    def __repr__(self) -> str:
        return f"Credentials(kind={self.kind!r}, value=<hidden>)"


def _clean(value: str | None) -> str:
    return (value or "").strip().strip('"').strip("'").strip()


def _looks_like_token(value: str) -> bool:
    """The v4 read-access token is a long JWT: three dot-separated parts."""
    return value.count(".") == 2 and len(value) > 40


def load_env_file() -> None:
    """Load <project>/.env into the environment (real environment variables win)."""
    if load_dotenv is not None:
        load_dotenv(config.ROOT_DIR / ".env", override=False)


def get_credentials(read_env_file: bool = True) -> Credentials:
    """
    Read credentials from the environment. Either variable works:
        TMDB_API_KEY              the 32-character v3 API key
        TMDB_READ_ACCESS_TOKEN    the long v4 token (starts with 'eyJ')
    If a token is pasted into TMDB_API_KEY (or a key into the token variable),
    the type is detected automatically.
    """
    if read_env_file:
        load_env_file()
    key = _clean(os.environ.get(ENV_API_KEY))
    token = _clean(os.environ.get(ENV_TOKEN))
    if key and _looks_like_token(key):          # token pasted into the key variable
        token, key = token or key, ""
    if token and not _looks_like_token(token):  # key pasted into the token variable
        key, token = key or token, ""
    return Credentials(api_key=key or None, bearer_token=token or None)


def is_configured() -> bool:
    return get_credentials().configured


def analysis_of_tmdb_text_enabled() -> bool:
    """True only if the user explicitly switched on MOVIEMIND_ANALYZE_TMDB_TEXT."""
    load_env_file()
    return os.environ.get(config.ANALYZE_TMDB_TEXT_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


# --------------------------------------------------------------------------
# Normalising TMDB movies
# --------------------------------------------------------------------------
_POSTER_PATH = re.compile(r"^/[A-Za-z0-9_.\-]+$")


def _to_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _to_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_movie(raw: dict) -> dict:
    """
    Convert one raw TMDB movie into the dict used by the app:
    id, title, overview, release_date, year, poster_url, rating, vote_count,
    genres (all TMDB genre names), moviemind_genres (only MovieMind's six),
    other_genres (the remaining TMDB genres, e.g. Drama).
    Missing pieces become None / "" / [] instead of raising errors.
    """
    raw = raw if isinstance(raw, dict) else {}
    title = str(raw.get("title") or raw.get("original_title") or "Untitled").strip() or "Untitled"
    overview = str(raw.get("overview") or "").strip()

    date = str(raw.get("release_date") or "").strip()
    year = date[:4] if re.match(r"^\d{4}", date) else None

    poster_path = raw.get("poster_path")
    poster_url = (config.TMDB_IMAGE_BASE + poster_path
                  if isinstance(poster_path, str) and _POSTER_PATH.match(poster_path) else None)

    vote_count = _to_int(raw.get("vote_count"))
    rating = round(_to_float(raw.get("vote_average")), 1) if vote_count > 0 else None

    ids = raw.get("genre_ids")
    if not isinstance(ids, list):
        ids = [g.get("id") for g in raw.get("genres", []) if isinstance(g, dict)]
    ids = [_to_int(i, -1) for i in ids]
    genres = [config.TMDB_GENRE_NAMES[i] for i in ids if i in config.TMDB_GENRE_NAMES]
    mm_genres = []
    for i in ids:
        name = config.TMDB_TO_MOVIEMIND.get(i)
        if name and name not in mm_genres:
            mm_genres.append(name)

    other = [config.TMDB_GENRE_NAMES[i] for i in ids
             if i in config.TMDB_GENRE_NAMES and i not in config.TMDB_TO_MOVIEMIND]

    return {"id": _to_int(raw.get("id"), -1), "title": title, "overview": overview,
            "release_date": date or None, "year": year, "poster_url": poster_url,
            "rating": rating, "vote_count": vote_count,
            "genres": genres, "moviemind_genres": mm_genres, "other_genres": other}


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------
_ERROR_BY_STATUS = {
    401: ("auth", "TMDB rejected the credentials. Check that your API key or read access token "
                  "is correct and has not been regenerated."),
    403: ("auth", "TMDB refused the request (access forbidden). Check your API credentials."),
    404: ("not_found", "TMDB could not find what was requested."),
    429: ("rate_limit", "TMDB rate limit reached. Please wait a moment and try again."),
}


class TMDBClient:
    """Small wrapper around the TMDB v3 REST API."""

    def __init__(self, credentials: Credentials | None = None, session=None, timeout=config.TMDB_TIMEOUT):
        self._credentials = credentials or get_credentials()
        if not self._credentials.configured:
            raise TMDBError("not_configured",
                            "TMDB is not configured. Set TMDB_API_KEY or TMDB_READ_ACCESS_TOKEN "
                            "(see the README).")
        self._timeout = timeout
        self._session = session or self._build_session()

    def __repr__(self) -> str:
        return f"TMDBClient(credentials={self._credentials!r})"

    @staticmethod
    def _build_session() -> requests.Session:
        """HTTP session that retries short outages (HTTP 429/5xx) politely."""
        retry = Retry(total=2, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET",), raise_on_status=False)
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=retry))
        session.headers.update({"Accept": "application/json",
                                "User-Agent": "MovieMind/1.0 (university NLP project)"})
        return session

    # ---- low-level request ------------------------------------------------
    def _get(self, path: str, params: dict | None = None) -> dict:
        params = dict(params or {})
        headers = {}
        if self._credentials.bearer_token:
            headers["Authorization"] = f"Bearer {self._credentials.bearer_token}"
        else:
            params["api_key"] = self._credentials.api_key
        try:
            response = self._session.get(config.TMDB_API_BASE + path, params=params,
                                         headers=headers, timeout=self._timeout)
        except requests.exceptions.Timeout:
            raise TMDBError("timeout", "TMDB took too long to answer. Please try again.") from None
        except requests.exceptions.ConnectionError:
            raise TMDBError("network", "Could not connect to TMDB. Check your internet connection "
                                       "and try again.") from None
        except requests.exceptions.RequestException:
            raise TMDBError("network", "The request to TMDB failed. Please try again.") from None

        status = response.status_code
        if status in _ERROR_BY_STATUS:
            kind, message = _ERROR_BY_STATUS[status]
            raise TMDBError(kind, message)
        if status >= 500:
            raise TMDBError("server", "TMDB is having problems right now. Please try again later.")
        if status != 200:
            raise TMDBError("bad_response", f"TMDB returned an unexpected status ({status}).")
        try:
            data = response.json()
        except ValueError:
            raise TMDBError("bad_response", "TMDB sent a response that could not be read.") from None
        if not isinstance(data, dict):
            raise TMDBError("bad_response", "TMDB sent a response in an unexpected format.")
        return data

    @staticmethod
    def _page(data: dict, page: int) -> dict:
        results = data.get("results")
        movies = [normalize_movie(r) for r in results] if isinstance(results, list) else []
        total_pages = min(_to_int(data.get("total_pages"), 1), config.TMDB_MAX_PAGE)
        return {"results": movies, "page": page, "total_pages": max(total_pages, 1),
                "total_results": _to_int(data.get("total_results"), len(movies))}

    @staticmethod
    def _clamp_page(page) -> int:
        return max(1, min(_to_int(page, 1), config.TMDB_MAX_PAGE))

    def _base_params(self, page: int) -> dict:
        return {"language": config.TMDB_LANGUAGE, "include_adult": "false", "page": page}

    # ---- public API ---------------------------------------------------------
    def search_movies(self, query: str, page: int = 1) -> dict:
        """Search movies by title. A blank query returns an empty page without calling TMDB."""
        page = self._clamp_page(page)
        query = (query or "").strip()[:config.TMDB_MAX_QUERY_CHARS]
        if not query:
            return {"results": [], "page": 1, "total_pages": 1, "total_results": 0}
        params = {**self._base_params(page), "query": query}
        return self._page(self._get("/search/movie", params), page)

    def popular_movies(self, page: int = 1) -> dict:
        page = self._clamp_page(page)
        return self._page(self._get("/movie/popular", self._base_params(page)), page)

    def discover_movies(self, genres: list[str] | None = None, match_all: bool = False,
                        year: int | None = None, min_rating: float = 0.0,
                        sort_by: str = "popularity.desc", page: int = 1) -> dict:
        """
        Discover movies. `genres` are MovieMind genre names (Action, Comedy, ...).
        match_all=True needs every genre, False needs any of them.
        """
        page = self._clamp_page(page)
        if sort_by not in config.TMDB_SORT_OPTIONS.values():
            raise TMDBError("bad_request", "Unknown sort option.")
        params = {**self._base_params(page), "sort_by": sort_by}
        ids = [config.MOVIEMIND_TO_TMDB[g] for g in (genres or []) if g in config.MOVIEMIND_TO_TMDB]
        if ids:
            params["with_genres"] = ("," if match_all else "|").join(str(i) for i in ids)
        if year:
            params["primary_release_year"] = _to_int(year)
        if min_rating and min_rating > 0:
            params["vote_average.gte"] = float(min_rating)
        if (min_rating and min_rating > 0) or sort_by == "vote_average.desc":
            params["vote_count.gte"] = 100      # avoid "10/10 from 2 votes" movies
        return self._page(self._get("/discover/movie", params), page)


# --------------------------------------------------------------------------
# Shared client (created once, only if credentials exist)
# --------------------------------------------------------------------------
_client: TMDBClient | None = None


def get_client() -> TMDBClient:
    """Return the shared client. Raises TMDBError('not_configured') when no credentials are set."""
    global _client
    if _client is None:
        _client = TMDBClient()
    return _client
