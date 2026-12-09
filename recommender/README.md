# CineMatch recommender: guide for the Streamlit app

`recommender.py` is everything the app needs to recommend movies. It uses only pandas, NumPy and
pyarrow (no Spark) and works with numpy ≥ 1.23 and pandas ≥ 1.5. The Databricks notebooks use the
same functions, so the app shows exactly the model we evaluated.

## 1. Get the files

The export notebook writes the model files to the Databricks volume. Download them into
`recommender/export/`. This folder is git-ignored, so the files are never committed:

```bash
databricks fs cp -r dbfs:/Volumes/workspace/cinematch/data/recommender recommender/export -p ucu
```

| File | Needed? | What it is |
|---|---|---|
| `movies.parquet` | yes | all 87,585 movies: `movieId, title, year` (NaN if unknown), `genres` (list), `pop_train` (number of train ratings), `is_long_tail` |
| `item_factors.parquet` | yes | ALS factors: `movieId, features` (one list of 64 floats per movie) |
| `popular_top.parquet` | optional | top 500 by `pop_train` (`movieId, rank, pop_train`): order used by `recommend_popular` |
| `als_params.json` | optional | `implicitPrefs, alpha, rank, regParam, maxIter, min_item_ratings, mmr_lambda, train_cutoff_utc`, available as the dict `art.info` |

Load everything with one call, `load_artifacts('recommender/export')`. It takes under a second.
Load once per app process, not on every rerun.

## 2. Usage

```python
import streamlit as st
import recommender as rec

art = st.cache_resource(rec.load_artifacts)('recommender/export')   # load once per process
hits = rec.search_movies(st.text_input('Search a movie'), n=20, artifacts=art)  # movieId, title, year, ...
picked = st.multiselect('Movies you like', hits['movieId'], format_func=lambda m: art.movies.at[m, 'title'])
lam = st.slider('Accuracy vs diversity (MMR lambda)', 0.0, 1.0, art.info.get('mmr_lambda', 1.0))
recs = rec.recommend_als(picked, n=10, mmr_lambda=None if lam == 1.0 else lam, artifacts=art)
recs_genres = rec.recommend_by_genres(picked, n=10, artifacts=art)    # content-based alternative
recs_popular = rec.recommend_popular(10, exclude_ids=picked, artifacts=art)  # baseline
st.dataframe(recs[['title', 'genres', 'score', 'is_long_tail', 'because']])
```

Always pass `artifacts=art`. Without it, the functions use whatever `load_artifacts` loaded last
in the module. That can be empty after Streamlit reloads `recommender.py` while `cache_resource`
still holds the old `art`. Keep the picked ids in `st.session_state` so they survive reruns when
the search box changes.

## 3. What the functions return

All three `recommend_*` functions return a DataFrame with the same columns:

| Column | Meaning |
|---|---|
| `movieId`, `title`, `genres` | the movie (`genres` is a list of strings) |
| `score` | ALS: preference (implicit ALS, roughly 0–1, higher = more likely liked; **not stars**). Genres: similarity 0–1. Popular: number of train ratings |
| `is_long_tail` | `True` if the movie is outside the most-rated "head", which holds 80% of train ratings. Good for a badge |
| `because` | title of the picked movie this one is most similar to, or `"popular"` |

Picked movies are never recommended back. If none of the picked movies is in the ALS model
(e.g. films released after the training cutoff), `recommend_als` falls back to popular movies with
`because == "popular"`. You can show a note when that happens.

Settings worth knowing:
- `recommend_als(picked, n=10, mmr_lambda=None, n_candidates=100)`: `mmr_lambda` between 0 and 1
  trades accuracy (1) for genre diversity (0). `None` means no re-ranking, the same as 1.0. The
  lambda the team chose is `art.info['mmr_lambda']`. The model settings (`implicitPrefs`, `alpha`,
  `regParam`, `min_item_ratings`) are read from `als_params.json` automatically. Only movies with
  at least `min_item_ratings` (20) train ratings are recommended, exactly like the evaluated model.
  Picks can be any movie in the model.
- Movies first rated after the training cutoff (`art.info['train_cutoff_utc']`) have no ALS
  factors and `pop_train == 0`, so only search and genre recommendations can show them.
- `search_movies(query, n=20)`: case-insensitive, every word must appear, most popular first.
  "the matrix" also finds "Matrix, The (1999)".
- With 3–5 picks the results are noticeably better than with 1.

## 4. Tests


```bash
pip install numpy pandas pyarrow pytest
python -m pytest recommender/tests -q
```

The tests use six hand-made movies whose expected numbers are written in the test file, so they
also show what each function does.
