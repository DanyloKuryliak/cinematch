"""API tests on a tiny hand-made export (no Databricks files needed).

Run from the repository root:  .venv/bin/python -m pytest app/tests -q
"""

import json
import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import server

MOVIES = [
    # movieId, title, year, genres, pop_train, is_long_tail
    (1, 'Toy Story (1995)', 1995, ['Animation', 'Children', 'Comedy'], 900, False),
    (2, 'Matrix, The (1999)', 1999, ['Action', 'Sci-Fi'], 1000, False),
    (3, 'Spirited Away (Sen to Chihiro no kamikakushi) (2001)', 2001, ['Animation', 'Fantasy'], 500, False),
    (4, 'Alien (1979)', 1979, ['Horror', 'Sci-Fi'], 700, False),
    (5, 'Obscure Gem (2010)', 2010, ['Animation', 'Drama'], 40, True),
    (6, 'Late Release (2023)', 2023, ['Action'], 0, True),
]


@pytest.fixture(scope='module')
def client(tmp_path_factory):
    folder = tmp_path_factory.mktemp('export')
    movies = pd.DataFrame(MOVIES, columns=['movieId', 'title', 'year', 'genres', 'pop_train', 'is_long_tail'])
    movies['year'] = movies['year'].astype('Int64')
    movies.to_parquet(folder / 'movies.parquet', index=False)
    rng = np.random.default_rng(0)
    factors = rng.normal(size=(5, 4)).astype(np.float32)        # movie 6 has no factors
    pd.DataFrame({'movieId': [1, 2, 3, 4, 5], 'features': list(factors)}).to_parquet(
        folder / 'item_factors.parquet', index=False)
    pd.DataFrame({'movieId': [2, 1, 4, 3, 5], 'rank': [1, 2, 3, 4, 5], 'pop_train': [1000, 900, 700, 500, 40]}
                 ).to_parquet(folder / 'popular_top.parquet', index=False)
    (folder / 'als_params.json').write_text(json.dumps({
        'implicitPrefs': True, 'alpha': 10.0, 'rank': 4, 'regParam': 0.05, 'maxIter': 10,
        'min_item_ratings': 20, 'mmr_lambda': 0.5, 'train_cutoff_utc': '2020-11-05 19:34:23'}))
    pd.DataFrame({'model': ['popularity', 'content_genres', 'als', 'als_mmr_l0.5', 'als_mmr_l1.0'],
                  'n_users': 10, 'recall_at_10': [0.02, 0.01, 0.04, 0.035, 0.04],
                  'ndcg_at_10': [0.08, 0.02, 0.1, 0.09, 0.1], 'ild': [0.7, 0.2, 0.7, 0.85, 0.7],
                  'long_tail_share': 0.1, 'coverage': 0.05}).to_csv(folder / 'metrics.csv', index=False)
    pd.DataFrame({'movieId': [1, 2], 'imdbId': ['0114709', '0133093'], 'tmdbId': [862, 603]}).to_csv(
        folder / 'links.csv', index=False)
    saved = {k: os.environ.pop(k) for k in ('TMDB_API_KEY', 'TMDB_TOKEN') if k in os.environ}
    server.load_state(folder)
    server.S.poster_cache = {}          # ignore the real app/.cache
    try:
        with TestClient(server.app) as c:
            yield c
    finally:
        os.environ.update(saved)


def test_split_title():
    assert server.split_title('Matrix, The (1999)') == ('The Matrix', None)
    assert server.split_title('Spirited Away (Sen to Chihiro no kamikakushi) (2001)') == (
        'Spirited Away', 'Sen to Chihiro no kamikakushi')
    assert server.split_title("Amelie (Fabuleux destin d'Amélie Poulain, Le) (2001)") == (
        'Amelie', "Le Fabuleux destin d'Amélie Poulain")
    assert server.split_title('Up (2009)') == ('Up', None)


def test_meta(client):
    meta = client.get('/api/meta').json()
    assert meta['mmr_lambda'] == 0.5
    assert {g['id'] for g in meta['genres']} >= {'Animation', 'Sci-Fi'}
    assert {m['id'] for m in meta['models']} == {'als', 'genres', 'popular'}
    assert meta['posters_enabled'] is False


def test_search_finds_readable_title_and_links(client):
    hits = client.get('/api/search', params={'q': 'the matrix'}).json()
    assert hits[0]['id'] == 2 and hits[0]['title'] == 'The Matrix'
    assert hits[0]['imdb_id'] == '0133093' and hits[0]['tmdb_id'] == 603
    assert client.get('/api/search', params={'q': ''}).json()[0]['id'] == 2   # empty query = popular


def test_recommend_als_never_returns_picks(client):
    r = client.post('/api/recommend', json={'picked': [1, 3], 'model': 'als'}).json()
    ids = [i['id'] for i in r['items']]
    assert ids and not {1, 3} & set(ids)
    assert r['fallback_to_popular'] is False
    assert all(i['because']['id'] in (1, 3) for i in r['items'])
    assert [i['rank'] for i in r['items']] == list(range(1, len(ids) + 1))
    assert 6 not in ids   # no factors -> never recommended by ALS


def test_recommend_genres_explains_with_shared_genres(client):
    r = client.post('/api/recommend', json={'picked': [1], 'model': 'genres'}).json()
    first = r['items'][0]
    assert 'Animation' in first['shared_genres'] and first['because']['id'] == 1


def test_popular_baseline(client):
    r = client.post('/api/recommend', json={'picked': [2], 'model': 'popular'}).json()
    assert [i['id'] for i in r['items']][:2] == [1, 4]
    assert all(i['because'] is None for i in r['items'])


def test_filters(client):
    body = {'picked': [1], 'model': 'genres', 'filters': {'hidden_gems': True}}
    assert [i['id'] for i in client.post('/api/recommend', json=body).json()['items']] == [5]
    body = {'picked': [2], 'model': 'popular', 'filters': {'genres': ['Horror']}}
    assert [i['id'] for i in client.post('/api/recommend', json=body).json()['items']] == [4]
    body = {'picked': [2], 'model': 'popular', 'filters': {'year_from': 1995, 'year_to': 2000}}
    assert {i['id'] for i in client.post('/api/recommend', json=body).json()['items']} == {1}


def test_unknown_movie_falls_back_to_popular(client):
    r = client.post('/api/recommend', json={'picked': [6], 'model': 'als'}).json()
    assert r['fallback_to_popular'] is True and r['picked_without_model'] == [6]


def test_validation(client):
    assert client.post('/api/recommend', json={'picked': []}).status_code == 422
    assert client.post('/api/recommend', json={'picked': [999]}).status_code == 422
    assert client.post('/api/recommend', json={'picked': [1], 'mmr_lambda': 2}).status_code == 422
    assert client.get('/api/movies', params={'ids': '1,x'}).status_code == 422


def test_compare_and_metrics(client):
    c = client.post('/api/compare', json={'picked': [1, 4]}).json()
    assert set(c) == {'als', 'genres', 'popular', 'overlap'}
    m = client.get('/api/metrics').json()
    assert [r['id'] for r in m['models']] == ['popularity', 'content_genres', 'als', 'als_mmr_l0.5']
    assert [p['lambda'] for p in m['mmr_curve']] == [1.0, 0.5]


def test_posters_without_key(client, monkeypatch):
    monkeypatch.delenv('TMDB_API_KEY', raising=False)
    monkeypatch.delenv('TMDB_TOKEN', raising=False)
    assert client.post('/api/posters', json={'ids': [1, 2]}).json() == {'1': None, '2': None}
