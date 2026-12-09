"""CineMatch recommender (pandas/NumPy only), shared by the Streamlit app and the notebooks.

The model is Spark's implicit ALS: scores are preferences (roughly 0-1), not stars.
"""

import json
import os

import numpy as np
import pandas as pd

__version__ = '1.1.0'

NO_GENRES = '(no genres listed)'
POPULAR = 'popular'                # 'because' value of popularity results
RESULT_COLUMNS = ['movieId', 'title', 'genres', 'score', 'is_long_tail', 'because']
MIN_POPULARITY_FOR_GENRES = 20     # same candidate pool as the 'content_genres' model

# Used when neither an argument nor als_params.json (art.info) gives a value.
DEFAULT_SETTINGS = {'implicitPrefs': True, 'alpha': 10.0, 'regParam': 0.05, 'min_item_ratings': 20}


def _setting(value, art, key):
    if value is not None:
        return value
    if art is not None and art.info.get(key) is not None:
        return art.info[key]
    return DEFAULT_SETTINGS[key]


def _as_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in ('true', '1', 'yes')
    return bool(value)


def _genre_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        parts = value.split('|')
    else:
        try:
            parts = list(value)
        except TypeError:          # e.g. float NaN
            return []
    return [g for g in parts if isinstance(g, str) and g and g != NO_GENRES]


def _readable_title(title):
    # 'Matrix, The (1999)' -> 'The Matrix (1999)', so a search for 'the matrix' finds it.
    for article in ('The', 'A', 'An'):
        tail = f', {article} ('
        if tail in title:
            name, rest = title.split(tail, 1)
            return f'{article} {name} ({rest}'
    return title


class Artifacts:
    """Movie catalogue (title, genres, popularity, is_long_tail) and ALS item factors, in memory."""

    def __init__(self, movies, item_ids, item_factors, info=None, metrics=None, popular_ids=None):
        movies = movies.copy()
        if 'movieId' in movies.columns:
            movies = movies.set_index('movieId')
        if 'popularity' not in movies.columns and 'pop_train' in movies.columns:
            movies = movies.rename(columns={'pop_train': 'popularity'})
        missing = {'title', 'genres', 'popularity', 'is_long_tail'} - set(movies.columns)
        if missing:
            raise ValueError(f'movies is missing columns: {sorted(missing)}')
        movies.index = movies.index.astype('int64')
        movies['genres'] = [_genre_list(g) for g in movies['genres']]
        movies['is_long_tail'] = movies['is_long_tail'].astype(bool)
        self.movies = movies
        self.info = info or {}
        self.metrics = metrics

        item_ids = np.asarray(item_ids, dtype=np.int64)
        item_factors = np.asarray(item_factors, dtype=np.float64)
        if item_factors.ndim != 2:          # e.g. [] when a notebook needs no ALS model
            item_factors = np.zeros((0, 1))
        # V^T V over every trained movie (as in Spark), before dropping movies without metadata.
        self.gram = item_factors.T @ item_factors
        known = np.isin(item_ids, movies.index.to_numpy())
        self.item_ids = item_ids[known]
        self.item_factors = item_factors[known]
        self.row_of = {int(m): i for i, m in enumerate(self.item_ids)}
        self.item_popularity = movies['popularity'].reindex(self.item_ids).to_numpy(dtype=np.float64)

        titles = movies['title'].astype(str)
        self.search_text = (titles + ' ' + titles.map(_readable_title)).str.lower()
        by_popularity = movies.sort_values('popularity', ascending=False, kind='mergesort').index
        if popular_ids is None:
            self.popular_order = by_popularity
        else:   # the given order first, then every other movie by popularity
            first = list(dict.fromkeys(int(m) for m in popular_ids if int(m) in movies.index))
            seen = set(first)
            self.popular_order = pd.Index(first + [m for m in by_popularity if m not in seen])
        self.genre_names = sorted({g for gs in movies['genres'] for g in gs})
        column = {g: j for j, g in enumerate(self.genre_names)}
        self.genre_matrix = np.zeros((len(movies), len(self.genre_names)), dtype=np.float64)
        for i, gs in enumerate(movies['genres']):
            for g in gs:
                self.genre_matrix[i, column[g]] = 1.0
        self.genre_norms = np.linalg.norm(self.genre_matrix, axis=1)


_ARTIFACTS = None   # set by load_artifacts(); used when no `artifacts=` is passed


def load_artifacts(folder):
    """Load the export files from `folder`, remember them for later calls and return Artifacts."""
    global _ARTIFACTS

    def path(name):
        return os.path.join(folder, name)

    movies = pd.read_parquet(path('movies.parquet'))
    factors = pd.read_parquet(path('item_factors.parquet'))
    if len(factors):
        item_factors = np.array([np.asarray(f, dtype=np.float64) for f in factors['features']])
    else:
        item_factors = np.zeros((0, 1))

    popular_ids = None
    if os.path.exists(path('popular_top.parquet')):
        popular = pd.read_parquet(path('popular_top.parquet'))
        popular_ids = popular.sort_values('rank', kind='mergesort')['movieId'].tolist()

    info = {}
    for name in ('als_params.json', 'model_info.json'):
        if os.path.exists(path(name)):
            with open(path(name), encoding='utf-8') as f:
                info = json.load(f)
            break

    metrics = pd.read_csv(path('metrics.csv')) if os.path.exists(path('metrics.csv')) else None

    _ARTIFACTS = Artifacts(movies, factors['movieId'].to_numpy(), item_factors,
                           info=info, metrics=metrics, popular_ids=popular_ids)
    return _ARTIFACTS


def _get(artifacts):
    art = artifacts if artifacts is not None else _ARTIFACTS
    if art is None:
        raise RuntimeError('No artifacts loaded: call load_artifacts(folder) first.')
    return art


def _result_frame(movies, ids, scores, because):
    ids = [int(m) for m in ids]
    rows = movies.loc[ids]
    return pd.DataFrame({
        'movieId': ids,
        'title': rows['title'].to_numpy(),
        'genres': rows['genres'].to_numpy(),
        'score': np.asarray(scores, dtype=np.float64),
        'is_long_tail': rows['is_long_tail'].to_numpy(dtype=bool),
        'because': list(because),
    }, columns=RESULT_COLUMNS)


def search_movies(query, n=20, artifacts=None):
    """Movies whose title contains every word of `query` (case-insensitive), most popular first."""
    art = _get(artifacts)
    mask = np.ones(len(art.movies), dtype=bool)
    for word in str(query).lower().split():
        mask &= art.search_text.str.contains(word, regex=False).to_numpy()
    found = art.movies[mask].sort_values('popularity', ascending=False, kind='mergesort')
    columns = ['movieId', 'title'] + (['year'] if 'year' in art.movies.columns else [])
    columns += ['genres', 'popularity', 'is_long_tail']
    return found.head(n).reset_index()[columns]


def recommend_popular(n=10, exclude_ids=(), artifacts=None):
    """The n most popular movies (most train ratings), skipping exclude_ids; score = popularity."""
    art = _get(artifacts)
    exclude = {int(m) for m in exclude_ids}
    ids = [m for m in art.popular_order[:n + len(exclude)] if m not in exclude][:n]
    scores = art.movies.loc[ids, 'popularity'].to_numpy()
    return _result_frame(art.movies, ids, scores, [POPULAR] * len(ids))


def jaccard(a, b):
    """Jaccard similarity of two genre collections; 0 when both are empty."""
    a, b = set(a), set(b)
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def recommend_by_genres(picked_ids, n=10, min_popularity=MIN_POPULARITY_FOR_GENRES,
                        exclude_ids=(), artifacts=None):
    """Content-based top-n: cosine between the picks' genre profile and each movie's genres."""
    art = _get(artifacts)
    movies, genre_matrix = art.movies, art.genre_matrix
    excluded = list(picked_ids) + list(exclude_ids)
    picked = list(dict.fromkeys(int(m) for m in picked_ids if int(m) in movies.index))
    picked_pos = movies.index.get_indexer(picked)
    picked_genres = genre_matrix[picked_pos]
    # Profile = for each genre, the share of picked movies that have it.
    profile = picked_genres.mean(axis=0) if picked else np.zeros(genre_matrix.shape[1])
    if not profile.any():
        return recommend_popular(n, exclude_ids=excluded, artifacts=art)

    norms = art.genre_norms * np.linalg.norm(profile)
    scores = genre_matrix @ profile / np.where(norms == 0, 1.0, norms)
    popularity = movies['popularity'].to_numpy(dtype=np.float64)
    ok = (scores > 0) & (popularity >= min_popularity)
    excluded_pos = movies.index.get_indexer([int(m) for m in excluded])
    ok[excluded_pos[excluded_pos >= 0]] = False
    candidates = np.flatnonzero(ok)
    if len(candidates) == 0:
        return recommend_popular(n, exclude_ids=excluded, artifacts=art)
    # np.lexsort sorts by the LAST key first: score, then popularity (both descending)
    top = candidates[np.lexsort((-popularity[candidates], -scores[candidates]))][:n]

    # because = the picked movie with the highest Jaccard genre similarity
    top_genres = genre_matrix[top]
    inter = top_genres @ picked_genres.T
    union = top_genres.sum(axis=1)[:, None] + picked_genres.sum(axis=1)[None, :] - inter
    closest = (inter / np.where(union == 0, 1.0, union)).argmax(axis=1)
    picked_titles = movies['title'].iloc[picked_pos].tolist()
    because = [picked_titles[j] for j in closest]
    return _result_frame(movies, movies.index[top], scores[top], because)


def fold_in_user(picked_ids, rating=5.0, reg_param=None, alpha=None, item_ids=None,
                 item_factors=None, artifacts=None, implicit_prefs=None):
    """ALS user vector for a new user from picked movies (Spark's user step); None if none is known."""
    if item_factors is None:
        art = _get(artifacts)
        item_factors, row_of, gram = art.item_factors, art.row_of, art.gram
    else:
        art = artifacts                      # only used for its settings (may be None)
        item_factors = np.asarray(item_factors, dtype=np.float64)
        if item_ids is None:
            item_ids = np.arange(len(item_factors))
        row_of = {int(m): i for i, m in enumerate(item_ids)}
        gram = None
    implicit = _as_bool(_setting(implicit_prefs, art, 'implicitPrefs'))
    reg_param = float(_setting(reg_param, art, 'regParam'))
    alpha = float(_setting(alpha, art, 'alpha'))

    picked_ids = [int(m) for m in picked_ids]
    ratings = np.broadcast_to(np.asarray(rating, dtype=np.float64), (len(picked_ids),))
    rating_of = {}                                   # first occurrence of a movie wins
    for m, r in zip(picked_ids, ratings):
        if m in row_of and m not in rating_of:
            rating_of[m] = r
    if not rating_of:
        return None

    vf = item_factors[[row_of[m] for m in rating_of]]
    r = np.array(list(rating_of.values()))
    k = vf.shape[1]
    if implicit:
        # Spark's implicit step, c1_i = alpha * |r_i|:
        #   A = V^T V (all items) + sum_i c1_i v_i v_i^T + reg_param * #(r_i > 0) * I
        #   b = sum over r_i > 0 of (1 + c1_i) v_i;   u = solve(A, b)
        if gram is None:
            gram = item_factors.T @ item_factors
        c1 = alpha * np.abs(r)
        positive = r > 0
        a = gram + (vf.T * c1) @ vf + reg_param * positive.sum() * np.eye(k)
        b = vf.T @ np.where(positive, 1.0 + c1, 0.0)
    else:
        # Explicit: (Vf^T Vf + reg_param * len(picked) * I) u = Vf^T r
        a = vf.T @ vf + reg_param * len(r) * np.eye(k)
        b = vf.T @ r
    return np.linalg.solve(a, b)


def _minmax(values):
    values = np.asarray(values, dtype=np.float64)
    low, high = values.min(), values.max()
    if high == low:
        return np.ones_like(values)
    return (values - low) / (high - low)


def mmr_rerank(candidate_ids, scores, genres, lam, n=10):
    """MMR re-ranking: lam trades score (1) for genre diversity (0); returns the chosen ids."""
    candidate_ids = list(candidate_ids)
    if not candidate_ids:
        return []
    if isinstance(genres, (dict, pd.Series)):
        genres = [genres[c] for c in candidate_ids]
    genre_sets = [set(_genre_list(g)) for g in genres]
    if len(genre_sets) != len(candidate_ids) or len(scores) != len(candidate_ids):
        raise ValueError('candidate_ids, scores and genres must have the same length')

    # Greedy: next = argmax lam * minmax(score) - (1 - lam) * max Jaccard to the chosen ones;
    # ties -> higher score, then earlier candidate (so lam = 1 is plain top-n).
    rel = _minmax(scores)
    remaining = list(range(len(candidate_ids)))
    max_sim = np.zeros(len(candidate_ids))
    chosen = []
    while remaining and len(chosen) < n:
        best = max(remaining, key=lambda i: (lam * rel[i] - (1 - lam) * max_sim[i], rel[i], -i))
        chosen.append(best)
        remaining.remove(best)
        for i in remaining:
            max_sim[i] = max(max_sim[i], jaccard(genre_sets[i], genre_sets[best]))
    return [candidate_ids[i] for i in chosen]


def _closest_picked(result_vectors, picked_vectors):
    def unit(m):
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1.0, norms)
    return (unit(result_vectors) @ unit(picked_vectors).T).argmax(axis=1)


def recommend_als(picked_ids, n=10, mmr_lambda=None, n_candidates=100, rating=5.0,
                  reg_param=None, alpha=None, exclude_ids=(), min_popularity=None, artifacts=None):
    """Personalised ALS top-n for picked movies (fold-in, optional MMR); popular movies if none is known."""
    art = _get(artifacts)
    excluded = [int(m) for m in picked_ids] + [int(m) for m in exclude_ids]
    u = fold_in_user(picked_ids, rating=rating, reg_param=reg_param, alpha=alpha, artifacts=art)
    if u is None:
        return recommend_popular(n, exclude_ids=excluded, artifacts=art)

    # Only movies with >= min_item_ratings train ratings are recommended (as in the evaluated
    # model); picks may be any movie with factors.
    min_popularity = float(_setting(min_popularity, art, 'min_item_ratings'))
    allowed = art.item_popularity >= min_popularity
    allowed[[art.row_of[m] for m in excluded if m in art.row_of]] = False
    candidates = np.flatnonzero(allowed)
    if len(candidates) == 0:
        return recommend_popular(n, exclude_ids=excluded, artifacts=art)

    scores = art.item_factors @ u
    n_keep = min(max(n_candidates, n), len(candidates))
    if len(candidates) > n_keep:
        # Keep every candidate scoring at least the n_keep-th best (ties included), sort only those.
        threshold = np.partition(scores[candidates], len(candidates) - n_keep)[len(candidates) - n_keep]
        candidates = candidates[scores[candidates] >= threshold]
    # np.lexsort sorts by the LAST key first: score, then popularity (both descending)
    order = np.lexsort((-art.item_popularity[candidates], -scores[candidates]))
    top_rows = candidates[order][:n_keep]
    picked_rows = sorted({art.row_of[int(m)] for m in picked_ids if int(m) in art.row_of})

    if mmr_lambda is None:
        rows = top_rows[:n]
    else:
        cand_genres = art.movies['genres'].reindex(art.item_ids[top_rows]).tolist()
        rows = np.asarray(mmr_rerank(top_rows, scores[top_rows], cand_genres, mmr_lambda, n),
                          dtype=np.int64)

    # because = the picked movie closest to each result (cosine in factor space)
    closest = _closest_picked(art.item_factors[rows], art.item_factors[picked_rows])
    picked_titles = art.movies['title'].reindex(art.item_ids[picked_rows]).tolist()
    because = [picked_titles[j] for j in closest]
    return _result_frame(art.movies, art.item_ids[rows], scores[rows], because)
