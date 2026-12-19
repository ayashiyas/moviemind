"""
Unit tests for src/tmdb.py.
No real network and no real credentials are used: HTTP is replaced by a fake session
and the credentials below are made-up placeholders.
Run from the project root:   python -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config, tmdb  # noqa: E402

FAKE_KEY = "0123456789abcdef0123456789abcdef"
FAKE_TOKEN = "eyJhbGciOiJIUzI1NiJ9." + "x" * 40 + "." + "y" * 20


class FakeResponse:
    def __init__(self, status=200, payload=None, bad_json=False):
        self.status_code, self._payload, self._bad = status, payload, bad_json

    def json(self):
        if self._bad:
            raise ValueError("not json")
        return self._payload


class FakeSession:
    """Records calls; returns a response or raises an exception."""

    def __init__(self, response=None, exc=None):
        self.response, self.exc, self.calls = response or FakeResponse(200, {}), exc, []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        if self.exc:
            raise self.exc
        return self.response


def client_with(session, key=FAKE_KEY, token=None):
    return tmdb.TMDBClient(tmdb.Credentials(api_key=key, bearer_token=token), session=session)


class CredentialTests(unittest.TestCase):
    def env(self, **values):
        return mock.patch.dict(os.environ, values, clear=True)

    def test_nothing_set(self):
        with self.env():
            self.assertFalse(tmdb.get_credentials(read_env_file=False).configured)

    def test_api_key_from_environment(self):
        with self.env(TMDB_API_KEY=FAKE_KEY):
            c = tmdb.get_credentials(read_env_file=False)
            self.assertEqual((c.api_key, c.bearer_token, c.kind), (FAKE_KEY, None, "API Key (v3)"))

    def test_token_from_environment(self):
        with self.env(TMDB_READ_ACCESS_TOKEN=FAKE_TOKEN):
            c = tmdb.get_credentials(read_env_file=False)
            self.assertEqual((c.bearer_token, c.api_key), (FAKE_TOKEN, None))

    def test_token_pasted_into_key_variable_is_detected(self):
        with self.env(TMDB_API_KEY=FAKE_TOKEN):
            c = tmdb.get_credentials(read_env_file=False)
            self.assertEqual(c.bearer_token, FAKE_TOKEN)
            self.assertIsNone(c.api_key)

    def test_key_pasted_into_token_variable_is_detected(self):
        with self.env(TMDB_READ_ACCESS_TOKEN=FAKE_KEY):
            c = tmdb.get_credentials(read_env_file=False)
            self.assertEqual(c.api_key, FAKE_KEY)
            self.assertIsNone(c.bearer_token)

    def test_quotes_and_spaces_are_stripped(self):
        with self.env(TMDB_API_KEY=f'  "{FAKE_KEY}"  '):
            self.assertEqual(tmdb.get_credentials(read_env_file=False).api_key, FAKE_KEY)

    def test_repr_hides_values(self):
        text = repr(tmdb.Credentials(api_key=FAKE_KEY, bearer_token=FAKE_TOKEN))
        self.assertNotIn(FAKE_KEY, text)
        self.assertNotIn(FAKE_TOKEN, text)

    def test_client_without_credentials_raises(self):
        with self.assertRaises(tmdb.TMDBError) as ctx:
            tmdb.TMDBClient(tmdb.Credentials())
        self.assertEqual(ctx.exception.kind, "not_configured")

    def test_dotenv_file_is_loaded_but_real_env_wins(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / ".env").write_text(f"TMDB_API_KEY={FAKE_KEY}\n")
            with self.env(), mock.patch.object(config, "ROOT_DIR", Path(d)):
                self.assertEqual(tmdb.get_credentials().api_key, FAKE_KEY)
            with self.env(TMDB_API_KEY="from_real_env_0000000000000000"), mock.patch.object(config, "ROOT_DIR", Path(d)):
                self.assertEqual(tmdb.get_credentials().api_key, "from_real_env_0000000000000000")

    def test_no_credentials_in_source_files(self):
        """Safety net: no key-like or token-like literal is hard-coded in the project's code."""
        import re
        pattern = re.compile(r"\b[0-9a-f]{32}\b|eyJ[A-Za-z0-9_\-]{20,}")
        root = Path(__file__).resolve().parent.parent
        offenders = []
        for path in list(root.glob("*.py")) + list((root / "src").glob("*.py")) + [root / ".env.example"]:
            if pattern.search(path.read_text(encoding="utf-8")):
                offenders.append(path.name)
        self.assertEqual(offenders, [])


class NormalizeTests(unittest.TestCase):
    def test_full_movie(self):
        m = tmdb.normalize_movie({"id": 7, "title": "Alien Night", "overview": " A crew. ",
                                  "release_date": "2021-05-04", "poster_path": "/abc123.jpg",
                                  "vote_average": 7.84, "vote_count": 120, "genre_ids": [878, 27, 18, 878]})
        self.assertEqual(m["year"], "2021")
        self.assertEqual(m["poster_url"], config.TMDB_IMAGE_BASE + "/abc123.jpg")
        self.assertEqual(m["rating"], 7.8)
        self.assertEqual(m["overview"], "A crew.")
        self.assertEqual(m["genres"], ["Science Fiction", "Horror", "Drama", "Science Fiction"])
        self.assertEqual(m["moviemind_genres"], ["Sci-Fi", "Horror"])

    def test_missing_poster_description_date_rating(self):
        m = tmdb.normalize_movie({"id": 1, "title": "Bare", "poster_path": None, "overview": None,
                                  "release_date": "", "vote_average": 0, "vote_count": 0})
        self.assertIsNone(m["poster_url"])
        self.assertEqual(m["overview"], "")
        self.assertIsNone(m["year"])
        self.assertIsNone(m["rating"])
        self.assertEqual(m["genres"], [])

    def test_untrusted_poster_path_is_rejected(self):
        m = tmdb.normalize_movie({"id": 1, "title": "X", "poster_path": '/a"><script>alert(1)</script>'})
        self.assertIsNone(m["poster_url"])

    def test_title_falls_back_to_original_then_untitled(self):
        self.assertEqual(tmdb.normalize_movie({"original_title": "Orig"})["title"], "Orig")
        self.assertEqual(tmdb.normalize_movie({})["title"], "Untitled")

    def test_garbage_input_does_not_crash(self):
        for raw in (None, "text", 5, [], {"genre_ids": "oops", "vote_count": "x", "id": "abc"}):
            self.assertIsInstance(tmdb.normalize_movie(raw), dict)

    def test_genres_from_details_style_list(self):
        m = tmdb.normalize_movie({"id": 2, "title": "D", "genres": [{"id": 9648, "name": "Mystery"}]})
        self.assertEqual(m["moviemind_genres"], ["Mystery"])


class ClientRequestTests(unittest.TestCase):
    def payload(self):
        return {"results": [{"id": 1, "title": "One"}], "total_pages": 3, "total_results": 55}

    def test_api_key_goes_in_query_and_token_in_header(self):
        s = FakeSession(FakeResponse(200, self.payload()))
        client_with(s, key=FAKE_KEY).popular_movies()
        self.assertEqual(s.calls[0]["params"]["api_key"], FAKE_KEY)
        self.assertNotIn("Authorization", s.calls[0]["headers"])

        s = FakeSession(FakeResponse(200, self.payload()))
        client_with(s, key=None, token=FAKE_TOKEN).popular_movies()
        self.assertEqual(s.calls[0]["headers"]["Authorization"], f"Bearer {FAKE_TOKEN}")
        self.assertNotIn("api_key", s.calls[0]["params"])

    def test_search_parses_page(self):
        s = FakeSession(FakeResponse(200, self.payload()))
        page = client_with(s).search_movies("  alien  ", page=2)
        self.assertEqual(s.calls[0]["params"]["query"], "alien")
        self.assertEqual((page["page"], page["total_pages"], page["total_results"]), (2, 3, 55))
        self.assertEqual(page["results"][0]["title"], "One")
        self.assertEqual(s.calls[0]["timeout"], config.TMDB_TIMEOUT)

    def test_blank_search_makes_no_request(self):
        s = FakeSession()
        self.assertEqual(client_with(s).search_movies("   ")["results"], [])
        self.assertEqual(s.calls, [])

    def test_pages_are_clamped(self):
        s = FakeSession(FakeResponse(200, self.payload()))
        c = client_with(s)
        c.popular_movies(page=-5)
        c.popular_movies(page=99999)
        self.assertEqual([call["params"]["page"] for call in s.calls], [1, config.TMDB_MAX_PAGE])

    def test_discover_parameters(self):
        s = FakeSession(FakeResponse(200, self.payload()))
        client_with(s).discover_movies(genres=["Sci-Fi", "Action"], match_all=True, year=2010,
                                       min_rating=7, sort_by="vote_average.desc")
        p = s.calls[0]["params"]
        self.assertEqual(p["with_genres"], "878,28")
        self.assertEqual(p["primary_release_year"], 2010)
        self.assertEqual(p["vote_average.gte"], 7.0)
        self.assertEqual(p["vote_count.gte"], 100)
        self.assertEqual(p["include_adult"], "false")

    def test_discover_any_uses_pipe_and_ignores_unknown_genres(self):
        s = FakeSession(FakeResponse(200, self.payload()))
        client_with(s).discover_movies(genres=["Horror", "Comedy", "Western"], match_all=False)
        self.assertEqual(s.calls[0]["params"]["with_genres"], "27|35")

    def test_discover_rejects_unknown_sort(self):
        with self.assertRaises(tmdb.TMDBError) as ctx:
            client_with(FakeSession()).discover_movies(sort_by="evil.desc")
        self.assertEqual(ctx.exception.kind, "bad_request")

    def test_missing_results_key_gives_empty_page(self):
        page = client_with(FakeSession(FakeResponse(200, {}))).popular_movies()
        self.assertEqual(page["results"], [])


class ClientErrorTests(unittest.TestCase):
    def kind(self, session):
        with self.assertRaises(tmdb.TMDBError) as ctx:
            client_with(session).popular_movies()
        return ctx.exception

    def test_http_status_mapping(self):
        for status, kind in [(401, "auth"), (403, "auth"), (404, "not_found"), (429, "rate_limit"),
                             (500, "server"), (503, "server"), (418, "bad_response")]:
            self.assertEqual(self.kind(FakeSession(FakeResponse(status, {}))).kind, kind, status)

    def test_network_problems(self):
        self.assertEqual(self.kind(FakeSession(exc=requests.exceptions.ConnectionError("x"))).kind, "network")
        self.assertEqual(self.kind(FakeSession(exc=requests.exceptions.Timeout("x"))).kind, "timeout")
        self.assertEqual(self.kind(FakeSession(exc=requests.exceptions.RequestException("x"))).kind, "network")

    def test_bad_json_and_wrong_shape(self):
        self.assertEqual(self.kind(FakeSession(FakeResponse(200, bad_json=True))).kind, "bad_response")
        self.assertEqual(self.kind(FakeSession(FakeResponse(200, ["list"]))).kind, "bad_response")

    def test_error_messages_never_contain_the_credential(self):
        leaky = requests.exceptions.ConnectionError(
            f"Max retries exceeded with url: /3/movie/popular?api_key={FAKE_KEY}")
        err = self.kind(FakeSession(exc=leaky))
        self.assertNotIn(FAKE_KEY, str(err))
        self.assertNotIn(FAKE_KEY, err.message)
        self.assertIsNone(err.__cause__)
        self.assertTrue(err.__suppress_context__)

    def test_client_repr_hides_credentials(self):
        self.assertNotIn(FAKE_KEY, repr(client_with(FakeSession())))


class AnalysisSwitchTests(unittest.TestCase):
    def test_default_off_and_on(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(tmdb, "load_env_file"):
            self.assertFalse(tmdb.analysis_of_tmdb_text_enabled())
        with mock.patch.dict(os.environ, {config.ANALYZE_TMDB_TEXT_ENV: "1"}, clear=True), \
                mock.patch.object(tmdb, "load_env_file"):
            self.assertTrue(tmdb.analysis_of_tmdb_text_enabled())


class NoTmdbInMlPipelineTests(unittest.TestCase):
    """TMDB content must never reach training / evaluation / the classifier code."""

    def test_ml_modules_do_not_import_tmdb(self):
        root = Path(__file__).resolve().parent.parent / "src"
        for name in ("training.py", "evaluation.py", "corpus.py", "prediction.py", "explanation.py",
                     "recommendation.py", "preprocessing.py", "visuals.py"):
            text = (root / name).read_text(encoding="utf-8")
            self.assertNotIn("tmdb", text.lower(), name)


if __name__ == "__main__":
    unittest.main()
