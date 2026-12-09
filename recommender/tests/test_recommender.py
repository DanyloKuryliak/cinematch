"""Tests for recommender.py on tiny hand-made data (6 movies with factors, rank 2).

    movieId  factors      genres          popularity
    10       [1.0,  0.0]  Action          100
    20       [0.0,  1.0]  Comedy           90
    30       [1.0,  1.0]  Action|Comedy    80
    40       [2.0,  0.5]  Action           70
    50       [0.0,  1.5]  Comedy|Romance   60
    60       [1.0, -1.0]  Drama            50
    70       (no factors) Horror          110

V^T V = [[7, 1], [1, 5.5]]. Implicit fold-in of 10 and 20 (rating 5, alpha 10, reg 0.05):
A = V^T V + 50 I + 0.1 I = [[57.1, 1], [1, 55.6]], b = [51, 51], u = [0.8774, 0.9015].
Explicit fold-in of the same picks: u = [5/1.1, 5/1.1].
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import recommender as rec  # noqa: E402

IDS = [10, 20, 30, 40, 50, 60]
V = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.5], [0.0, 1.5], [1.0, -1.0]])
A_HAND = np.array([[57.1, 1.0], [1.0, 55.6]])
U_HAND = np.linalg.solve(A_HAND, [51.0, 51.0])


@pytest.fixture
def art():
    movies = pd.DataFrame({
        'movieId': [10, 20, 30, 40, 50, 60, 70],
        'title': ['Alpha (2000)', 'Bravo (2001)', 'Matrix, The (1999)', 'Delta (2003)',
                  'Echo (2004)', 'Foxtrot (2005)', 'Golf (2006)'],
        'genres': [['Action'], ['Comedy'], ['Action', 'Comedy'], ['Action'],
                   ['Comedy', 'Romance'], ['Drama'], ['Horror']],
        'popularity': [100, 90, 80, 70, 60, 50, 110],
        'is_long_tail': [False, False, False, True, True, True, False],
    }).set_index('movieId')
    info = {'implicitPrefs': True, 'alpha': 10.0, 'regParam': 0.05, 'min_item_ratings': 20}
    return rec.Artifacts(movies, IDS, V, info=info)


def test_gram_matrix_is_cached(art):
    np.testing.assert_allclose(art.gram, [[7.0, 1.0], [1.0, 5.5]])


def test_implicit_fold_in_matches_hand_computation(art):
    u = rec.fold_in_user([10, 20], rating=5.0, artifacts=art)
    np.testing.assert_allclose(u, U_HAND)
    np.testing.assert_allclose(u, [0.87738, 0.90149], atol=1e-5)


def test_implicit_fold_in_equals_manual_numpy_solve_plain_arrays():
    picked, r = [30, 40, 60], np.array([4.0, 5.0, 3.0])
    vf = V[[2, 3, 5]]
    c1 = 2.0 * r
    a = V.T @ V + (vf.T * c1) @ vf + 0.1 * 3 * np.eye(2)
    b = vf.T @ (1 + c1)
    u = rec.fold_in_user(picked, rating=r, reg_param=0.1, alpha=2.0, item_ids=IDS, item_factors=V)
    np.testing.assert_allclose(u, np.linalg.solve(a, b))


def test_implicit_fold_in_reads_settings_from_info(art):
    art.info = {'implicitPrefs': 'True', 'alpha': 2.0, 'regParam': 0.1}
    expected = rec.fold_in_user([10, 20], alpha=2.0, reg_param=0.1, item_ids=IDS, item_factors=V)
    np.testing.assert_allclose(rec.fold_in_user([10, 20], artifacts=art), expected)
    # arguments beat info
    np.testing.assert_allclose(rec.fold_in_user([10, 20], alpha=10.0, reg_param=0.05, artifacts=art), U_HAND)


def test_implicit_fold_in_nonpositive_rating_adds_confidence_only():
    # Spark: rating <= 0 -> nothing in b, confidence alpha*|r| in A, not counted for reg.
    u = rec.fold_in_user([10, 20], rating=np.array([5.0, -1.0]), reg_param=0.05, alpha=10.0,
                         item_ids=IDS, item_factors=V)
    a = V.T @ V + np.diag([50.0, 10.0]) + 0.05 * 1 * np.eye(2)
    np.testing.assert_allclose(u, np.linalg.solve(a, [51.0, 0.0]))


def test_explicit_fold_in_when_implicit_prefs_false(art):
    np.testing.assert_allclose(rec.fold_in_user([10, 20], implicit_prefs=False, artifacts=art),
                               [5 / 1.1, 5 / 1.1])
    picked, r = [30, 40, 60], np.array([4.0, 5.0, 3.0])
    vf = V[[2, 3, 5]]
    expected = np.linalg.solve(vf.T @ vf + 0.1 * 3 * np.eye(2), vf.T @ r)
    u = rec.fold_in_user(picked, rating=r, reg_param=0.1, implicit_prefs=False, item_ids=IDS, item_factors=V)
    np.testing.assert_allclose(u, expected)


def test_full_history_fold_in_reproduces_als_user_factors():
    """Small implicit ALS trained like Spark (users solved last); fold-in must reproduce each user."""
    rng = np.random.default_rng(1)
    n_users, n_items, k, alpha, reg = 40, 30, 4, 10.0, 0.05
    ratings = np.where(rng.random((n_users, n_items)) < 0.3, rng.integers(1, 11, (n_users, n_items)) / 2, 0.0)
    users, items = rng.normal(size=(n_users, k)) * 0.1, rng.normal(size=(n_items, k)) * 0.1

    def half_step(fixed, r_matrix):
        out = np.zeros((r_matrix.shape[0], k))
        for row, r in enumerate(r_matrix):
            seen = r > 0
            vf, c1 = fixed[seen], alpha * r[seen]
            a = fixed.T @ fixed + (vf.T * c1) @ vf + reg * seen.sum() * np.eye(k)
            out[row] = np.linalg.solve(a, vf.T @ (1 + c1))
        return out

    for _ in range(5):
        items = half_step(users, ratings.T)
        users = half_step(items, ratings)

    for user in range(n_users):
        seen = np.flatnonzero(ratings[user])
        u = rec.fold_in_user(seen + 100, rating=ratings[user, seen], reg_param=reg, alpha=alpha,
                             item_ids=np.arange(n_items) + 100, item_factors=items)
        np.testing.assert_allclose(u, users[user], rtol=1e-8, atol=1e-10)


def test_fold_in_ignores_unknown_movies_and_returns_none_if_all_unknown(art):
    u_known = rec.fold_in_user([10, 20], artifacts=art)
    u_mixed = rec.fold_in_user([10, 999, 20, 10], artifacts=art)
    np.testing.assert_allclose(u_mixed, u_known)
    assert rec.fold_in_user([999, 70], artifacts=art) is None


def test_mmr_lambda_one_equals_plain_top_n():
    rng = np.random.default_rng(0)
    ids = list(range(100, 120))
    scores = rng.normal(size=20)
    genres = [['Action'] if i % 2 else ['Comedy'] for i in range(20)]
    expected = [ids[i] for i in np.argsort(-scores)[:5]]
    assert rec.mmr_rerank(ids, scores, genres, lam=1.0, n=5) == expected


def test_mmr_lambda_zero_avoids_genre_duplicates():
    ids = [1, 2, 3, 4]
    scores = [4.0, 3.0, 2.0, 1.0]
    genres = ['Action', 'Action', 'Comedy', 'Drama']
    assert rec.mmr_rerank(ids, scores, genres, lam=1.0, n=3) == [1, 2, 3]
    assert rec.mmr_rerank(ids, scores, genres, lam=0.0, n=3) == [1, 3, 4]


def test_mmr_accepts_genre_mapping_and_handles_short_lists():
    genres = {1: ['Action'], 2: ['Action'], 3: ['Comedy']}
    assert rec.mmr_rerank([1, 2, 3], [3, 2, 1], genres, lam=0.0, n=10) == [1, 3, 2]
    assert rec.mmr_rerank([], [], [], lam=0.5) == []


def test_recommend_als_order_scores_and_because(art):
    out = rec.recommend_als([10, 20], n=4, artifacts=art)
    assert list(out.columns) == rec.RESULT_COLUMNS
    assert out['movieId'].tolist() == [40, 30, 50, 60]
    np.testing.assert_allclose(out['score'], V[[3, 2, 4, 5]] @ U_HAND)
    np.testing.assert_allclose(out['score'], [2.2055, 1.7789, 1.3522, -0.0241], atol=1e-4)
    assert out.loc[0, 'because'] == 'Alpha (2000)'
    assert out.loc[2, 'because'] == 'Bravo (2001)'
    assert out['is_long_tail'].tolist() == [True, False, True, True]


def test_recommend_als_with_mmr_diversifies(art):
    # lam=0: the second pick shares no genre with 40 (Action) -> 50 instead of 30.
    assert rec.recommend_als([10, 20], n=2, artifacts=art)['movieId'].tolist() == [40, 30]
    out = rec.recommend_als([10, 20], n=2, mmr_lambda=0.0, artifacts=art)
    assert out['movieId'].tolist() == [40, 50]


def test_recommend_als_exclude_ids(art):
    out = rec.recommend_als([10, 20], n=4, exclude_ids=[40, 99999], artifacts=art)
    assert out['movieId'].tolist() == [30, 50, 60]
    np.testing.assert_allclose(out['score'], V[[2, 4, 5]] @ U_HAND)


def test_recommend_als_min_popularity(art):
    assert rec.recommend_als([10, 20], n=4, min_popularity=65, artifacts=art)['movieId'].tolist() == [40, 30]
    art.info['min_item_ratings'] = 75
    assert rec.recommend_als([10, 20], n=4, artifacts=art)['movieId'].tolist() == [30]
    # picks may be below the threshold
    assert set(rec.recommend_als([60], n=4, artifacts=art)['movieId']) == {10, 20, 30}


def test_recommend_als_ties_go_to_the_more_popular_movie(art):
    # 80 = copy of 30 (same score), less popular
    extra = pd.DataFrame({'title': ['Twin (2007)'], 'genres': [['Action', 'Comedy']],
                          'popularity': [75], 'is_long_tail': [True]}, index=[80])
    movies = pd.concat([art.movies, extra])
    tied = rec.Artifacts(movies, IDS + [80], np.vstack([V, V[2]]), info=art.info)
    assert rec.recommend_als([10, 20], n=3, artifacts=tied)['movieId'].tolist() == [40, 30, 80]
    # tie exactly at the cut
    assert rec.recommend_als([10, 20], n=2, n_candidates=2, artifacts=tied)['movieId'].tolist() == [40, 30]


@pytest.mark.parametrize('lam', [None, 0.0, 0.5, 1.0])
def test_picked_movies_are_never_returned(art, lam):
    picked = [10, 30, 60]
    out = rec.recommend_als(picked, n=10, mmr_lambda=lam, artifacts=art)
    assert not set(out['movieId']) & set(picked)
    assert set(out['movieId']) == {20, 40, 50}
    assert not set(rec.recommend_by_genres(picked, n=10, artifacts=art)['movieId']) & set(picked)
    assert not set(rec.recommend_popular(10, exclude_ids=picked, artifacts=art)['movieId']) & set(picked)


def test_popularity_fallback_when_no_picked_movie_in_model(art):
    out = rec.recommend_als([999, 70], n=3, artifacts=art)  # 70 has no factors
    assert out['movieId'].tolist() == [10, 20, 30]
    assert (out['because'] == 'popular').all()
    assert out['score'].tolist() == [100, 90, 80]


def test_recommend_popular(art):
    out = rec.recommend_popular(2, exclude_ids=[70], artifacts=art)
    assert out['movieId'].tolist() == [10, 20]
    assert list(out.columns) == rec.RESULT_COLUMNS


def test_recommend_by_genres(art):
    out = rec.recommend_by_genres([10], n=3, artifacts=art)
    # cosine to profile {Action: 1}: 40 -> 1, 30 -> 1/sqrt(2), others 0 (dropped)
    assert out['movieId'].tolist() == [40, 30]
    np.testing.assert_allclose(out['score'], [1.0, 1 / np.sqrt(2)])
    assert (out['because'] == 'Alpha (2000)').all()


def test_recommend_by_genres_because_and_popularity_tiebreak(art):
    # profile {Action: .5, Comedy: .5}: 30 -> 1.0, 40 -> 0.707, 50 -> 0.5
    out = rec.recommend_by_genres([10, 20], n=3, artifacts=art)
    assert out['movieId'].tolist() == [30, 40, 50]
    np.testing.assert_allclose(out['score'], [1.0, 1 / np.sqrt(2), 0.5])
    # because: highest Jaccard; 30 ties between both picks -> first picked
    assert out['because'].tolist() == ['Alpha (2000)', 'Alpha (2000)', 'Bravo (2001)']
    out = rec.recommend_by_genres([10, 20], n=3, min_popularity=75, artifacts=art)
    assert out['movieId'].tolist() == [30]


def test_recommend_by_genres_exclude_ids(art):
    out = rec.recommend_by_genres([10, 20], n=3, exclude_ids=[30, 99999], artifacts=art)
    assert out['movieId'].tolist() == [40, 50]
    # nothing left -> popularity fallback, still skipping excluded movies
    out = rec.recommend_by_genres([10], n=2, exclude_ids=[30, 40], artifacts=art)
    assert out['movieId'].tolist() == [70, 20] and (out['because'] == 'popular').all()


def test_search_movies(art):
    assert rec.search_movies('the matrix', artifacts=art)['movieId'].tolist() == [30]
    assert rec.search_movies('MATRIX', artifacts=art)['movieId'].tolist() == [30]
    assert rec.search_movies('(200', n=3, artifacts=art)['movieId'].tolist() == [70, 10, 20]
    assert rec.search_movies('zzz', artifacts=art).empty


def _write_export(folder, art, plan_format=False):
    """Write `art` as export files: current format, or the older one (popularity, model_info.json)."""
    movies = art.movies.reset_index()
    if plan_format:
        movies.to_parquet(folder / 'movies.parquet', index=False)
        (folder / 'model_info.json').write_text('{"rank": 2, "regParam": 0.05}')
    else:
        movies = movies.rename(columns={'popularity': 'pop_train'})
        movies['year'] = movies['title'].str[-5:-1].astype('float64')
        movies.loc[movies['movieId'] == 60, 'year'] = np.nan
        movies.to_parquet(folder / 'movies.parquet', index=False)
        # not the pop_train order, to check that this file is used
        pd.DataFrame({'movieId': [20, 10], 'rank': [1, 2], 'pop_train': [90, 100]}).to_parquet(
            folder / 'popular_top.parquet', index=False)
        (folder / 'als_params.json').write_text(
            '{"implicitPrefs": true, "alpha": 10.0, "rank": 2, "regParam": 0.05, "maxIter": 10,'
            ' "min_item_ratings": 20, "mmr_lambda": 0.7, "train_cutoff_utc": "2020-11-05 19:34:23"}')
    pd.DataFrame({'movieId': IDS,
                  'features': [np.asarray(v, dtype=np.float32) for v in V]}).to_parquet(
        folder / 'item_factors.parquet', index=False)


def test_load_artifacts_agreed_format(tmp_path, art, monkeypatch):
    monkeypatch.setattr(rec, '_ARTIFACTS', None)
    _write_export(tmp_path, art)
    loaded = rec.load_artifacts(str(tmp_path))

    np.testing.assert_allclose(loaded.item_factors, V)
    assert loaded.item_ids.tolist() == IDS
    assert loaded.movies.loc[30, 'genres'] == ['Action', 'Comedy']
    assert loaded.movies.loc[70, 'popularity'] == 110
    assert loaded.info['mmr_lambda'] == 0.7
    assert loaded.metrics is None
    pd.testing.assert_frame_equal(rec.recommend_als([10, 20], n=4),
                                  rec.recommend_als([10, 20], n=4, artifacts=art))
    assert rec.search_movies('matrix').loc[0, 'year'] == 1999
    # popular_top order first, then the rest by popularity
    assert rec.recommend_popular(4)['movieId'].tolist() == [20, 10, 70, 30]


def test_recommend_als_takes_reg_param_and_alpha_from_als_params(art):
    art.info.update(regParam=0.5, alpha=2.0)
    # A = V^T V + 10 I + 1 I, b = 11 * [1, 1]
    u = np.linalg.solve([[18.0, 1.0], [1.0, 16.5]], [11.0, 11.0])
    assert rec.recommend_als([10, 20], n=1, artifacts=art).loc[0, 'score'] == pytest.approx(V[3] @ u)
    # arguments win over info
    out = rec.recommend_als([10, 20], n=1, reg_param=0.05, alpha=10.0, artifacts=art)
    assert out.loc[0, 'score'] == pytest.approx(V[3] @ U_HAND)


def test_load_artifacts_older_file_names(tmp_path, art, monkeypatch):
    """Older export: 'popularity' column, model_info.json, no popular_top / year."""
    monkeypatch.setattr(rec, '_ARTIFACTS', None)
    _write_export(tmp_path, art, plan_format=True)
    loaded = rec.load_artifacts(str(tmp_path))
    assert loaded.info['rank'] == 2
    assert rec.recommend_popular(3)['movieId'].tolist() == [70, 10, 20]
    assert 'year' not in rec.search_movies('matrix').columns


def test_functions_need_loaded_artifacts_without_explicit_ones(monkeypatch):
    monkeypatch.setattr(rec, '_ARTIFACTS', None)
    with pytest.raises(RuntimeError):
        rec.recommend_popular(5)
