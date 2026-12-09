"""CineMatch web API: a thin FastAPI layer over the team's recommender (recommender/recommender.py).

The recommendations come from the same functions the Recommendation Engine evaluated; this file only
adds filters, readable titles, posters and JSON. Run from the repository root:

    .venv/bin/uvicorn app.server:app --port 8000
"""

import asyncio
import json
import os
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'recommender'))
import recommender as rec  # noqa: E402  (team module, imported from recommender/)

def _load_dotenv(path):
    """Read KEY=value lines from .env (git-ignored) without overriding real environment variables."""
    if not path.exists():
        return
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            key, value = line.split('=', 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / '.env')

EXPORT_DIR = Path(os.environ.get('CINEMATCH_EXPORT', ROOT / 'recommender' / 'export'))
WEB_DIST = ROOT / 'app' / 'web' / 'dist'
CACHE_DIR = ROOT / 'app' / '.cache'

GENRES_UK = {
    'Action': 'Бойовик', 'Adventure': 'Пригоди', 'Animation': 'Анімація', 'Children': 'Дитячий',
    'Comedy': 'Комедія', 'Crime': 'Кримінал', 'Documentary': 'Документальний', 'Drama': 'Драма',
    'Fantasy': 'Фентезі', 'Film-Noir': 'Нуар', 'Horror': 'Жахи', 'IMAX': 'IMAX', 'Musical': 'Мюзикл',
    'Mystery': 'Детектив', 'Romance': 'Романтика', 'Sci-Fi': 'Фантастика', 'Thriller': 'Трилер',
    'War': 'Воєнний', 'Western': 'Вестерн',
}

# Example taste profiles for a quick start. Ids are MovieLens movieIds.
PERSONAS = [
    {'id': 'horror', 'name': 'Фанат жахів', 'tagline': 'The Shining, Alien, Get Out…',
     'movies': [1258, 1214, 2288, 168250, 183869]},
    {'id': 'animation', 'name': 'Любитель анімації', 'tagline': 'Spirited Away, Toy Story, Up…',
     'movies': [5618, 1, 68954, 5971, 60069]},
    {'id': 'arthouse', 'name': 'Поціновувач артхаусу', 'tagline': 'Mulholland Drive, Amélie…',
     'movies': [4144, 4848, 6711, 7361, 4973]},
    {'id': 'blockbuster', 'name': 'Фанат блокбастерів', 'tagline': 'The Dark Knight, Inception…',
     'movies': [58559, 79132, 2571, 109487, 122882]},
]

MODEL_INFO = {
    'popular': {'label': 'Популярне', 'metric_key': 'popularity',
                'about': 'Найпопулярніші фільми — однакові для всіх. Базовий варіант для порівняння.'},
    'genres': {'label': 'Схожі жанри', 'metric_key': 'content_genres',
               'about': 'Фільми з таким самим набором жанрів, як у ваших улюблених.'},
    'als': {'label': 'Схожі глядачі', 'metric_key': 'als_mmr_l0.5',
            'about': 'Що ще люблять люди зі схожим на ваш смаком (машинне навчання, ALS). '
                     'Найточніший спосіб.'},
}

_ARTICLES = ('The', 'A', 'An', 'Le', 'La', 'Les', "L'", 'Il', 'El', 'Die', 'Der', 'Das', 'Los', 'Las')
_YEAR_RE = re.compile(r'\s*\((\d{4})(?:[-–]\d{0,4})?\)\s*$')
_ALT_RE = re.compile(r'^(.*\S)\s+\(([^()]+)\)$')


def _fix_article(name):
    for article in _ARTICLES:
        tail = f', {article}'
        if name.endswith(tail):
            head = name[: -len(tail)]
            return f'{article}{"" if article.endswith(chr(39)) else " "}{head}'
    return name


def split_title(raw):
    """'Spirited Away (Sen to Chihiro no kamikakushi) (2001)' -> ('Spirited Away', 'Sen to ...')."""
    name = _YEAR_RE.sub('', str(raw)).strip()
    original = None
    match = _ALT_RE.match(name)
    if match and not match.group(2).lower().startswith(('a.k.a', 'aka')):
        name, original = match.group(1), _fix_article(match.group(2).strip())
    elif match:
        name = match.group(1)
    return _fix_article(name), original


class State:
    art: rec.Artifacts = None
    links: pd.DataFrame = None
    poster_cache: dict = {}
    years: np.ndarray = None


S = State()


def load_state(export_dir=EXPORT_DIR):
    S.art = rec.load_artifacts(str(export_dir))
    links_path = Path(export_dir) / 'links.csv'
    if links_path.exists():
        links = pd.read_csv(links_path, dtype={'imdbId': str})
        S.links = links.set_index('movieId')
    else:
        S.links = pd.DataFrame(columns=['imdbId', 'tmdbId'])
    movies = S.art.movies
    if 'year' in movies.columns:
        S.years = pd.to_numeric(movies['year'], errors='coerce').to_numpy(dtype=np.float64)
    else:
        S.years = np.full(len(movies), np.nan)
    cache_file = CACHE_DIR / 'posters.json'
    if cache_file.exists():
        S.poster_cache = {int(k): v for k, v in json.loads(cache_file.read_text()).items()}


@asynccontextmanager
async def lifespan(_app):
    if S.art is None:
        load_state()
    yield


app = FastAPI(title='CineMatch API', lifespan=lifespan)


def movie_json(movie_id):
    movie_id = int(movie_id)
    row = S.art.movies.loc[movie_id]
    title, original = split_title(row['title'])
    year = row['year'] if 'year' in row.index else None
    year = None if year is None or pd.isna(year) else int(year)
    link = S.links.loc[movie_id] if movie_id in S.links.index else None
    tmdb = None if link is None or pd.isna(link['tmdbId']) else int(link['tmdbId'])
    imdb = None if link is None or pd.isna(link['imdbId']) else str(link['imdbId'])
    return {
        'id': movie_id, 'title': title, 'original_title': original, 'raw_title': str(row['title']),
        'year': year, 'genres': list(row['genres']), 'popularity': int(row['popularity']),
        'is_long_tail': bool(row['is_long_tail']), 'in_model': movie_id in S.art.row_of,
        'tmdb_id': tmdb, 'imdb_id': imdb,
    }


def _check_ids(ids):
    known = [int(m) for m in ids if int(m) in S.art.movies.index]
    return list(dict.fromkeys(known))


class Filters(BaseModel):
    genres: list[str] = Field(default_factory=list)
    year_from: int | None = None
    year_to: int | None = None
    hidden_gems: bool = False


class RecommendRequest(BaseModel):
    picked: list[int] = Field(min_length=1, max_length=10)
    model: Literal['als', 'genres', 'popular'] = 'als'
    mmr_lambda: float | None = Field(default=None, ge=0.0, le=1.0)
    n: int = Field(default=10, ge=1, le=30)
    filters: Filters = Field(default_factory=Filters)


class CompareRequest(BaseModel):
    picked: list[int] = Field(min_length=1, max_length=10)
    mmr_lambda: float | None = Field(default=None, ge=0.0, le=1.0)
    n: int = Field(default=10, ge=1, le=30)
    filters: Filters = Field(default_factory=Filters)


def excluded_by_filters(filters: Filters):
    """Movie ids the filters rule out; passed as exclude_ids so the team's functions stay unchanged."""
    movies = S.art.movies
    keep = np.ones(len(movies), dtype=bool)
    if filters.genres:
        wanted = [g for g in filters.genres if g in S.art.genre_names]
        if wanted:
            cols = [S.art.genre_names.index(g) for g in wanted]
            keep &= S.art.genre_matrix[:, cols].sum(axis=1) > 0
    if filters.year_from is not None:
        keep &= np.nan_to_num(S.years, nan=-1) >= filters.year_from
    if filters.year_to is not None:
        keep &= np.nan_to_num(S.years, nan=1e9) <= filters.year_to
    if filters.hidden_gems:
        keep &= movies['is_long_tail'].to_numpy(dtype=bool)
    return movies.index[~keep].tolist()


def run_model(model, picked, mmr_lambda, n, filters):
    exclude = excluded_by_filters(filters)
    art = S.art
    if model == 'als':
        lam = art.info.get('mmr_lambda') if mmr_lambda is None else mmr_lambda
        lam = None if lam is None or lam >= 1.0 else float(lam)
        frame = rec.recommend_als(picked, n=n, mmr_lambda=lam, exclude_ids=exclude, artifacts=art)
    elif model == 'genres':
        frame = rec.recommend_by_genres(picked, n=n, exclude_ids=exclude, artifacts=art)
    else:
        frame = rec.recommend_popular(n, exclude_ids=list(picked) + exclude, artifacts=art)

    by_title = {str(art.movies.at[m, 'title']): m for m in picked}
    picked_genres = {m: set(art.movies.at[m, 'genres']) for m in picked}
    fallback = model == 'als' and not any(m in art.row_of for m in picked)
    top_score = float(frame['score'].max()) if len(frame) else 1.0
    items = []
    for rank, row in enumerate(frame.itertuples(index=False), start=1):
        because_id = by_title.get(row.because)
        movie = movie_json(row.movieId)
        shared = sorted(set(row.genres) & picked_genres[because_id]) if because_id else []
        items.append({
            **movie, 'rank': rank, 'score': float(row.score),
            'relative_score': float(row.score) / top_score if top_score > 0 else 0.0,
            'because': None if because_id is None else {
                'id': because_id, 'title': split_title(art.movies.at[because_id, 'title'])[0]},
            'shared_genres': shared,
        })
    return {
        'model': model, 'items': items, 'fallback_to_popular': fallback,
        'picked_without_model': [m for m in picked if m not in art.row_of],
        'mmr_lambda': (art.info.get('mmr_lambda') if mmr_lambda is None else mmr_lambda)
        if model == 'als' else None,
    }


@app.get('/api/health')
def health():
    return {'ok': S.art is not None, 'movies': len(S.art.movies), 'recommender': rec.__version__}


@app.get('/api/meta')
def meta():
    art = S.art
    years = S.years[~np.isnan(S.years)]
    personas = [{**p, 'movies': [movie_json(m) for m in _check_ids(p['movies'])]} for p in PERSONAS]
    return {
        'genres': [{'id': g, 'label': GENRES_UK.get(g, g)} for g in art.genre_names],
        'year_min': int(years.min()), 'year_max': int(years.max()),
        'mmr_lambda': art.info.get('mmr_lambda'), 'train_cutoff': art.info.get('train_cutoff_utc'),
        'model_settings': {k: art.info.get(k) for k in ('rank', 'alpha', 'regParam', 'maxIter',
                                                         'min_item_ratings', 'implicitPrefs')},
        'counts': {'movies': len(art.movies), 'movies_in_model': len(art.item_ids),
                   'ratings': 32_000_204, 'users': 200_948, 'tags': 2_000_072},
        'models': [{'id': k, **v} for k, v in MODEL_INFO.items()],
        'personas': personas,
        'posters_enabled': bool(_tmdb_auth()),
    }


@app.get('/api/search')
def search(q: str = Query('', max_length=100), n: int = Query(12, ge=1, le=50)):
    if not q.strip():
        ids = list(S.art.popular_order[:n])
    else:
        ids = rec.search_movies(q, n=n, artifacts=S.art)['movieId'].tolist()
    return [movie_json(m) for m in ids]


@app.get('/api/movies')
def movies(ids: str = Query(..., max_length=500)):
    try:
        wanted = [int(x) for x in ids.split(',') if x.strip()]
    except ValueError as exc:
        raise HTTPException(422, 'ids must be comma-separated integers') from exc
    return [movie_json(m) for m in _check_ids(wanted)]


@app.post('/api/recommend')
def recommend(req: RecommendRequest):
    picked = _check_ids(req.picked)
    if not picked:
        raise HTTPException(422, 'none of the picked movies is in the catalogue')
    return run_model(req.model, picked, req.mmr_lambda, req.n, req.filters)


@app.post('/api/compare')
def compare(req: CompareRequest):
    picked = _check_ids(req.picked)
    if not picked:
        raise HTTPException(422, 'none of the picked movies is in the catalogue')
    results = {m: run_model(m, picked, req.mmr_lambda, req.n, req.filters) for m in MODEL_INFO}
    ids = {m: {i['id'] for i in r['items']} for m, r in results.items()}
    return {**results, 'overlap': {
        'als_genres': len(ids['als'] & ids['genres']), 'als_popular': len(ids['als'] & ids['popular']),
        'genres_popular': len(ids['genres'] & ids['popular'])}}


METRIC_LABELS = {
    'popularity': 'Popularity', 'content_genres': 'Content (жанри)', 'als_explicit': 'Explicit ALS',
    'als': 'Implicit ALS', 'als_mmr_l0.5': 'Implicit ALS + MMR (λ=0.5)',
}


@app.get('/api/metrics')
def metrics():
    table = S.art.metrics
    if table is None:
        return {'models': [], 'mmr_curve': []}
    rows = table.set_index('model')
    cols = ['recall_at_10', 'ndcg_at_10', 'ild', 'long_tail_share', 'coverage', 'n_users']
    models = [{'id': k, 'label': v, **{c: float(rows.at[k, c]) for c in cols}}
              for k, v in METRIC_LABELS.items() if k in rows.index]
    curve = []
    for k in rows.index:
        if str(k).startswith('als_mmr_l'):
            curve.append({'lambda': float(str(k).removeprefix('als_mmr_l')),
                          'ndcg_at_10': float(rows.at[k, 'ndcg_at_10']), 'ild': float(rows.at[k, 'ild'])})
    return {'models': models, 'mmr_curve': sorted(curve, key=lambda r: -r['lambda'])}


# ---------- posters (optional: needs a TMDB key in TMDB_API_KEY or a v4 token in TMDB_TOKEN) ----------

def _tmdb_auth():
    if os.environ.get('TMDB_TOKEN'):
        return {'headers': {'Authorization': f'Bearer {os.environ["TMDB_TOKEN"]}'}, 'params': {}}
    if os.environ.get('TMDB_API_KEY'):
        return {'headers': {}, 'params': {'api_key': os.environ['TMDB_API_KEY']}}
    return None


class PosterRequest(BaseModel):
    ids: list[int] = Field(max_length=60)


@app.post('/api/posters')
async def posters(req: PosterRequest):
    auth = _tmdb_auth()
    out = {}
    todo = []
    for m in _check_ids(req.ids):
        if m in S.poster_cache:
            out[m] = S.poster_cache[m]
        elif auth:
            todo.append(m)
        else:
            out[m] = None
    if todo:
        import httpx
        async with httpx.AsyncClient(timeout=6.0) as client:
            async def one(m):
                tmdb = movie_json(m)['tmdb_id']
                if tmdb is None:
                    return m, None
                try:
                    r = await client.get(f'https://api.themoviedb.org/3/movie/{tmdb}',
                                         headers=auth['headers'], params=auth['params'])
                except httpx.HTTPError:
                    return m, 'retry'
                if r.status_code != 200:
                    return m, None if r.status_code == 404 else 'retry'
                path = r.json().get('poster_path')
                return m, f'https://image.tmdb.org/t/p/w500{path}' if path else None
            for m, url in await asyncio.gather(*(one(m) for m in todo)):
                if url == 'retry':
                    out[m] = None
                    continue
                out[m] = S.poster_cache[m] = url
        CACHE_DIR.mkdir(exist_ok=True)
        (CACHE_DIR / 'posters.json').write_text(json.dumps(S.poster_cache))
    return {str(k): v for k, v in out.items()}


# ---------- built frontend (npm run build in app/web) ----------

if WEB_DIST.exists():
    app.mount('/assets', StaticFiles(directory=WEB_DIST / 'assets'), name='assets')

    @app.get('/{path:path}', include_in_schema=False)
    def spa(path: str):
        file = (WEB_DIST / path).resolve()
        if path and file.is_file() and WEB_DIST in file.parents:
            return FileResponse(file)
        return FileResponse(WEB_DIST / 'index.html')
