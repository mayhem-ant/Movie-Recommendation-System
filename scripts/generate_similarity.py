"""Build models/recommendations.pkl from the preprocessed movie catalog."""

import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize


def build_recommendations(movies):
    """Map each movie ID to up to five other IDs, breaking ties by catalog order."""
    if movies["movie_id"].isna().any() or not movies["movie_id"].is_unique:
        raise ValueError("Each catalog row needs a distinct TMDB movie ID.")
    ids = movies["movie_id"].to_numpy()
    titles = dict(zip(ids.tolist(), movies["title"]))
    if len(ids) < 2:
        return {"titles": titles, "neighbors": {i: [] for i in titles}}

    counts = CountVectorizer(max_features=5000, stop_words="english")
    vectors = normalize(counts.fit_transform(movies["tags"]))
    transposed = vectors.T
    neighbors = {}
    for start in range(0, len(ids), 64):
        # Normalized dot products give cosine similarity. Keep only one block in memory.
        scores = (vectors[start:start + 64] @ transposed).toarray()
        for offset, row in enumerate(scores):
            position = start + offset
            row[position] = -np.inf
            best = np.argsort(-row, kind="stable")[:min(5, len(ids) - 1)]
            neighbors[int(ids[position])] = ids[best].tolist()
    return {"titles": titles, "neighbors": neighbors}


def save_pickle(data, path):
    """Publish only complete artifacts, including when a build is interrupted."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            pickle.dump(data, tmp, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def main():
    models = Path(__file__).resolve().parents[1] / "models"
    movies = pd.DataFrame(pd.read_pickle(models / "movie_dict.pkl"))
    path = models / "recommendations.pkl"
    save_pickle(build_recommendations(movies), path)
    print(f"Saved recommendations for {len(movies):,} movies to {path}")


if __name__ == "__main__":
    main()
