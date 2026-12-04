import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.generate_similarity import build_recommendations
from scripts.train_model import build_model


class RecommendationTests(unittest.TestCase):
    def test_gapped_index_and_tied_scores(self):
        movies = pd.DataFrame({
            "movie_id": [40, 10, 20],
            "title": ["One", "Two", "Three"],
            "tags": ["space", "space", "adventure"],
        }, index=[0, 3, 6])
        self.assertEqual(build_recommendations(movies)["neighbors"], {
            40: [10, 20], 10: [40, 20], 20: [40, 10],
        })

    def test_shared_titles_keep_their_own_credits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            movies = pd.DataFrame({
                "id": [11, 22], "title": ["Batman", "Batman"],
                "overview": ["First story", "Second story"],
                "genres": ["[]", "[]"], "keywords": ["[]", "[]"],
            })
            credits = pd.DataFrame({
                "movie_id": [22, 11], "title": ["Batman", "Batman"],
                "cast": ['[{"name":"Adam West"}]', '[{"name":"Michael Keaton"}]'],
                "crew": ["[]", "[]"],
            })
            movies.to_csv(path / "movies.csv", index=False)
            credits.to_csv(path / "credits.csv", index=False)
            build_model(path / "movies.csv", path / "credits.csv", path)
            catalog = pd.DataFrame(pd.read_pickle(path / "movie_dict.pkl")).set_index("movie_id")
            self.assertEqual(catalog.at[11, "tags"], "first stori michaelkeaton")
            self.assertEqual(catalog.at[22, "tags"], "second stori adamwest")
            result = pd.read_pickle(path / "recommendations.pkl")
            self.assertEqual(result["neighbors"], {11: [22], 22: [11]})
