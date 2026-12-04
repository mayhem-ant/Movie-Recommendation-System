# 🎬 Movie Recommender System

A **content-based movie recommendation engine** built with Python and Streamlit.  
Select any movie from a database of ~4 800 titles and instantly get 5 similar suggestions — complete with TMDB poster art.

Maintained by [Hemant Yadav](https://github.com/mayhem-ant).

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.24+-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

- **Content-based filtering** — recommends movies by comparing metadata, not user ratings
- **Movie posters** from TMDB, with successful lookups cached for 24 hours
- **Fast similarity lookup** using five precomputed neighbors per TMDB movie ID
- **Clean Streamlit UI** with sidebar explainer and responsive layout

---

## 📸 Demo

<p align="center">
  <img src="screenshots/homepage.png" alt="App Homepage" width="700">
</p>
<p align="center"><em>Homepage — pick any movie from 4,800 movies</em></p>

<p align="center">
  <img src="screenshots/dark-knight.png" alt="Batman movie recommendations" width="700">
</p>
<p align="center"><em>Batman movie recommendations with posters from TMDB</em></p>

---

## 🏗️ How It Works

```
┌─────────────────────────────────────────────────────┐
│  Raw Data (TMDB 5 000)                              │
│  movies.csv + credits.csv                           │
└────────────────┬────────────────────────────────────┘
                 │  train_model.py
                 ▼
┌─────────────────────────────────────────────────────┐
│  Feature Engineering                                │
│  overview + genres + keywords + top-3 cast + dir.   │
│  → concatenated "tags" string per movie             │
│  → Porter stemming                                  │
└────────────────┬────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────┐
│  Vectorisation                                      │
│  CountVectorizer (bag-of-words, 5 000 features)     │
└────────────────┬────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────┐
│  Cosine similarity in blocks on sparse vectors       │
│  → recommendations.pkl (top five per movie ID)       │
└────────────────┬────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────┐
│  Streamlit App (app.py)                             │
│  User picks a movie → top-5 similar → show posters  │
└─────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer           | Technology                          |
| --------------- | ----------------------------------- |
| Frontend        | Streamlit                           |
| ML / NLP        | scikit-learn · NLTK (PorterStemmer) |
| Data handling   | Pandas · NumPy                      |
| Poster API      | TMDB (The Movie Database) v3        |
| Serialisation   | Python pickle                       |

---

## 📁 Project Structure

```
Movie-Recommendation-System/
├── app.py                      # Streamlit web app (entry point)
├── models/
│   ├── movie_dict.pkl          # Pre-processed movie data (movie_id, title, tags)
│   └── recommendations.pkl     # Titles and five neighbor IDs per film (generated)
├── scripts/
│   ├── generate_similarity.py  # Regenerate recommendations.pkl from movie_dict.pkl
│   └── train_model.py          # Full pipeline: raw CSVs → pickle artefacts
├── screenshots/                # App screenshots
├── requirements.txt            # Python dependencies
├── .env.example                # Template for TMDB API key
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- Optional for posters: a free [TMDB API key](https://www.themoviedb.org/settings/api).

### Installation

```bash
# 1. Clone the repo
git clone https://github.com/mayhem-ant/Movie-Recommendation-System.git
cd Movie-Recommendation-System

# 2. Create & activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Optional: enable movie posters
cp .env.example .env
# Set TMDB_API_KEY in .env beside app.py.
# An exported TMDB_API_KEY takes precedence over the file.

# 5. Build the five recommendations per movie (one-time)
python scripts/generate_similarity.py

# 6. Run the app
streamlit run app.py
```

The app will open at **http://localhost:8501**.

---

## 🔄 Re-training from Scratch

If you have the original Kaggle CSV files (`tmdb_5000_movies.csv`, `tmdb_5000_credits.csv`):

```bash
python scripts/train_model.py --movies tmdb_5000_movies.csv --credits tmdb_5000_credits.csv
```

This regenerates both `models/movie_dict.pkl` and `models/recommendations.pkl`.

---

## 🔮 Future Improvements

- [ ] Add collaborative filtering (user-rating based)
- [ ] Deploy to Streamlit Cloud / Heroku
- [ ] Show movie details (rating, release year, runtime)
- [ ] Search / autocomplete instead of dropdown

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

- **[TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)** on Kaggle
- **[The Movie Database (TMDB)](https://www.themoviedb.org/)** for the poster API

This product uses the TMDB API but is not endorsed or certified by TMDB.
