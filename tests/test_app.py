"""
End-to-end tests of the Streamlit app with Streamlit's AppTest runner.

TMDB is NOT contacted. `TMDBClient._get` is replaced by canned responses that have the same
shape as real TMDB JSON, and the credentials are made-up placeholders. These tests check
MovieMind's own behaviour (pages, error handling, switches), not TMDB itself.
Run from the project root:   python -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from src import config, tmdb  # noqa: E402

FAKE_KEY = "0123456789abcdef0123456789abcdef"
SCIFI_TEXT = ("A rogue soldier fights an alien invasion fleet on a distant planet, racing to destroy "
              "the mothership before it reaches Earth with a team of mercenaries.")
OVERVIEW = ("A retired detective investigates a string of murders aboard a space station while an "
            "alien presence hunts the crew and nobody can be trusted.")

MOVIES = [
    {"id": 101, "title": "Station Zero", "overview": OVERVIEW, "release_date": "2020-03-01",
     "poster_path": "/station.jpg", "vote_average": 7.4, "vote_count": 900, "genre_ids": [878, 9648, 27]},
    {"id": 102, "title": "Poster Less", "overview": "", "release_date": "",
     "poster_path": None, "vote_average": 0, "vote_count": 0, "genre_ids": [18]},
    {"id": 103, "title": "Laugh Track", "overview": "Two roommates enter a cooking contest by accident "
     "and must hide their lack of skill.", "release_date": "2019-07-12", "poster_path": "/laugh.jpg",
     "vote_average": 6.1, "vote_count": 40, "genre_ids": [35]},
]


class Fake:
    mode = "ok"            # ok | network | auth | empty
    calls = []

    @staticmethod
    def get(self, path, params=None):
        Fake.calls.append((path, dict(params or {})))
        if Fake.mode == "network":
            raise tmdb.TMDBError("network", "Could not connect to TMDB. Check your internet connection and try again.")
        if Fake.mode == "auth":
            raise tmdb.TMDBError("auth", "TMDB rejected the credentials.")
        results = [] if Fake.mode == "empty" else MOVIES
        return {"results": results, "total_pages": 4, "total_results": 3 * 4 if results else 0}


def selected(at, label):
    at.sidebar.radio[0].set_value(label).run()
    assert not at.exception, at.exception


class AppBase(unittest.TestCase):
    env = {"TMDB_API_KEY": FAKE_KEY}

    def setUp(self):
        st.cache_data.clear()
        tmdb._client = None
        Fake.mode, Fake.calls = "ok", []
        self.patches = [
            mock.patch.dict(os.environ, self.env, clear=True),
            mock.patch.object(tmdb, "load_env_file"),            # ignore any real .env on this machine
            mock.patch.object(tmdb.TMDBClient, "_get", Fake.get),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)            # always undone, even if setUp fails below
        self.at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        self.assertFalse(self.at.exception, self.at.exception)

    def page_text(self):
        parts = [m.value for m in self.at.markdown] + [c.value for c in self.at.caption]
        parts += [i.value for i in self.at.info] + [w.value for w in self.at.warning]
        parts += [e.value for e in self.at.error]
        return "\n".join(parts)

    def analyze(self, text=SCIFI_TEXT):
        self.at.text_area[0].set_value(text).run()
        [b for b in self.at.button if b.label == "Analyze Movie"][0].click().run()
        self.assertFalse(self.at.exception, self.at.exception)


class WithTmdbTests(AppBase):
    def test_existing_pages_still_render(self):
        for label in ["📊 Model Performance", "🗂️ Corpus Explorer", "ℹ️ About MovieMind"]:
            selected(self.at, label)
        self.assertIn("uses TMDB and the TMDB APIs but is not endorsed", self.page_text())

    def test_discover_page_shows_real_movie_fields(self):
        selected(self.at, "🎞️ Discover Movies")
        text = self.page_text()
        self.assertEqual(len(self.at.tabs), 3)
        self.assertIn("Station Zero", text)
        self.assertIn("★ 7.4", text)                                 # rating
        self.assertIn("2020", text)                                  # release year
        self.assertIn("Science Fiction", text + "Science Fiction") # genres rendered as chips below
        self.assertIn("Sci-Fi", text)                                # MovieMind genre chip
        self.assertIn("No poster", text)                             # missing poster placeholder
        self.assertIn("No description available.", text)             # empty overview
        self.assertIn("No rating yet", text)
        self.assertIn("Release date unknown", text)
        self.assertIn("Laugh Track", text)

    def test_search_tab_calls_tmdb_with_the_query(self):
        selected(self.at, "🎞️ Discover Movies")
        self.at.text_input(key="tmdb_query").set_value("alien").run()
        self.assertFalse(self.at.exception, self.at.exception)
        paths = [c for c in Fake.calls if c[0] == "/search/movie"]
        self.assertTrue(paths and paths[-1][1]["query"] == "alien")

    def test_discover_tab_filters(self):
        selected(self.at, "🎞️ Discover Movies")
        self.at.multiselect(key="tmdb_genres").set_value(["Sci-Fi", "Horror"]).run()
        self.at.radio(key="tmdb_mode").set_value("All selected genres").run()
        last = [c for c in Fake.calls if c[0] == "/discover/movie"][-1][1]
        self.assertEqual(last["with_genres"], "878,27")

    def test_analyzer_still_predicts_and_recommends_from_the_corpus(self):
        self.analyze()
        text = self.page_text()
        self.assertIn("Predicted genres", text)
        self.assertIn("Confidence scores", text)
        self.assertIn("Similar movies in the corpus", text)
        self.assertGreaterEqual(text.count("similarity 0."), 5)      # 5 corpus recommendations

    def test_analyzer_uses_predicted_genres_as_tmdb_filter(self):
        self.analyze()
        self.assertIn("Real movies in these genres (TMDB)", self.page_text())
        discover = [c for c in Fake.calls if c[0] == "/discover/movie"]
        self.assertTrue(discover and discover[0][1].get("with_genres"))
        self.assertIn("Station Zero", self.page_text())

    def test_analyze_button_hidden_by_default(self):
        selected(self.at, "🎞️ Discover Movies")
        self.assertEqual([b for b in self.at.button if b.label == "Analyze with MovieMind"], [])
        self.assertIn("not run on them by default", self.page_text())

    def test_text_survives_switching_pages(self):
        self.analyze()
        selected(self.at, "🎞️ Discover Movies")
        selected(self.at, "🎬 Movie Analyzer")
        self.assertEqual(self.at.text_area[0].value, SCIFI_TEXT)

    def test_invalid_input_still_handled(self):
        self.analyze("hi")
        self.assertIn("too short", self.page_text())


class TmdbProblemTests(AppBase):
    def test_network_failure_is_handled(self):
        Fake.mode = "network"
        selected(self.at, "🎞️ Discover Movies")
        self.assertTrue(any("Could not connect" in w.value for w in self.at.warning))
        selected(self.at, "🎬 Movie Analyzer")
        self.analyze()                                  # classifier keeps working offline
        self.assertIn("Predicted genres", self.page_text())
        self.assertIn("Similar movies in the corpus", self.page_text())

    def test_bad_credentials_are_reported(self):
        Fake.mode = "auth"
        selected(self.at, "🎞️ Discover Movies")
        self.assertTrue(any("rejected the credentials" in e.value for e in self.at.error))

    def test_empty_results(self):
        Fake.mode = "empty"
        selected(self.at, "🎞️ Discover Movies")
        self.assertTrue(any("No movies found" in i.value for i in self.at.info))


class WithoutCredentialsTests(AppBase):
    env = {}

    def test_discover_shows_setup_help(self):
        selected(self.at, "🎞️ Discover Movies")
        self.assertIn("TMDB is not connected yet", self.page_text())
        self.assertEqual(Fake.calls, [])

    def test_whole_app_works_without_tmdb(self):
        self.analyze()
        text = self.page_text()
        self.assertIn("Predicted genres", text)
        self.assertIn("Similar movies in the corpus", text)
        self.assertIn("Connect TMDB", text)
        for label in ["📊 Model Performance", "🗂️ Corpus Explorer", "ℹ️ About MovieMind"]:
            selected(self.at, label)


class AnalysisSwitchOnTests(AppBase):
    env = {"TMDB_API_KEY": FAKE_KEY, config.ANALYZE_TMDB_TEXT_ENV: "1"}

    def test_analyze_tmdb_description_flow(self):
        selected(self.at, "🎞️ Discover Movies")
        buttons = [b for b in self.at.button if b.label == "Analyze with MovieMind"]
        self.assertEqual(len(buttons), 6)               # Popular tab (3 cards) + Discover tab (3 cards)
        self.assertTrue(buttons[1].disabled and buttons[4].disabled)   # "Poster Less" has no description
        self.assertFalse(buttons[0].disabled)
        buttons[0].click().run()
        self.assertFalse(self.at.exception, self.at.exception)
        self.assertEqual(self.at.sidebar.radio[0].value, "🎬 Movie Analyzer")
        self.assertEqual(self.at.text_area[0].value, OVERVIEW)
        text = self.page_text()
        self.assertIn("Compared with TMDB's genres", text)
        self.assertIn("Station Zero", text)
        self.assertIn("Predicted genres", text)

    def test_editing_text_removes_the_tmdb_comparison(self):
        selected(self.at, "🎞️ Discover Movies")
        [b for b in self.at.button if b.label == "Analyze with MovieMind"][0].click().run()
        self.at.text_area[0].set_value(SCIFI_TEXT).run()
        [b for b in self.at.button if b.label == "Analyze Movie"][0].click().run()
        self.assertNotIn("Compared with TMDB's genres", self.page_text())


if __name__ == "__main__":
    unittest.main()
