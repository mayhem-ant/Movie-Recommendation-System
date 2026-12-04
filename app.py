"""
Movie Recommender System — Streamlit Web Application

A content-based movie recommendation engine that suggests similar movies
based on metadata (overview, genres, keywords, cast, crew) using cosine
similarity over bag-of-words vectors.

Usage:
    export TMDB_API_KEY="your_api_key_here"
    streamlit run app.py
"""

from collections import Counter
import os
import pickle
import time
from pathlib import Path

import requests
import streamlit as st
from dotenv import dotenv_values

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TMDB_API_KEY = os.getenv("TMDB_API_KEY")
if TMDB_API_KEY is None:
    TMDB_API_KEY = dotenv_values(Path(__file__).with_name(".env")).get("TMDB_API_KEY")
POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Movie Recommender System",
    page_icon="🎬",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Data loading (cached so it only runs once)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Load the titles and recommendations built from the same catalog."""
    path = os.path.join(os.path.dirname(__file__), "models", "recommendations.pkl")
    if not os.path.exists(path):
        st.error("Run `python scripts/generate_similarity.py` to build the recommendations.")
        st.stop()
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
@st.cache_data(ttl=86400, max_entries=5000, show_spinner=False)
def cached_poster_url(movie_id: int) -> str:
    """Cache successful TMDB poster URLs for one day."""
    url = f"https://api.themoviedb.org/3/movie/{movie_id}"
    for attempt in range(2):
        try:
            resp = requests.get(url, params={"api_key": TMDB_API_KEY}, timeout=5)
            resp.raise_for_status()
            break
        except (requests.Timeout, requests.ConnectionError):
            if attempt:
                raise
        except requests.HTTPError as error:
            if attempt or error.response.status_code not in (500, 502, 503, 504):
                raise
        time.sleep(0.25)

    poster_path = resp.json().get("poster_path")
    if not poster_path:
        # Streamlit caches returned values, so let the caller handle this miss.
        raise LookupError("TMDB returned no poster path")
    return f"{POSTER_BASE_URL}{poster_path}"


def fetch_poster(movie_id: int) -> str | None:
    if not TMDB_API_KEY:
        return None
    try:
        return cached_poster_url(movie_id)
    except (requests.RequestException, LookupError):
        return None


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
def main():
    data = load_data()
    titles = data["titles"]
    labels = {}
    title_counts = Counter(titles.values())
    for movie_id, title in titles.items():
        labels[movie_id] = f"{title} (TMDB {movie_id})" if title_counts[title] > 1 else title

    # --- Header ---
    st.title("🎬 Movie Recommender System")
    st.markdown(
        "Select a movie you like, and we'll suggest similar ones based on "
        "genres, keywords, cast, crew, and plot overview."
    )

    if not TMDB_API_KEY:
        st.warning(
            "⚠️ `TMDB_API_KEY` environment variable not set — "
            "posters will not be displayed. "
            "Get a free key at https://www.themoviedb.org/settings/api"
        )

    # --- Movie selection ---
    selected = st.selectbox("Pick a movie:", list(titles), format_func=labels.__getitem__)

    if st.button("🎯 Recommend") and selected is not None:
        with st.spinner("Finding similar movies …"):
            neighbors = data["neighbors"][selected]
            posters = [fetch_poster(movie_id) for movie_id in neighbors]

        if not neighbors:
            st.info("No other movies in the catalog.")
        cols = st.columns(len(neighbors)) if neighbors else []
        for col, movie_id, poster in zip(cols, neighbors, posters):
            with col:
                st.markdown(f"**{labels[movie_id]}**")
                if poster:
                    st.image(poster, width="stretch")
                else:
                    st.info("Poster not available")

    # --- Sidebar ---
    with st.sidebar:
        st.header("About")
        st.markdown(
            "This app uses **content-based filtering** to recommend movies. "
            "Movie metadata (overview, genres, keywords, cast, and crew) is "
            "combined into a single text feature, vectorised with a "
            "bag-of-words model, and compared via **cosine similarity**."
        )
        st.markdown("---")
        st.markdown(
            "**Tech stack:** Python · Streamlit · scikit-learn · TMDB API"
        )
        st.markdown(
            f"**Movies in database:** {len(titles):,}"
        )

        st.image(
            "https://www.themoviedb.org/assets/v4/logos/v2/"
            "blue_short-8e7b30f73a4020692ccca9c88bafe5dcb6f8a62a4c6bc55cd9ba82bb2cd95f6c.svg",
            width=110,
        )
        st.caption("This product uses the TMDB API but is not endorsed or certified by TMDB.")


if __name__ == "__main__":
    main()
