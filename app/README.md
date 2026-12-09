# CineMatch web app

A cinema-themed web app for the CineMatch recommender. The backend is FastAPI, a thin layer over
`recommender/recommender.py`: it calls the team's functions unchanged and only adds filters,
readable titles, posters and JSON. The frontend is React + Vite + Motion and is drawn entirely in
CSS/SVG (curtains, marquee bulbs, generated posters), with fonts bundled locally.

## Run

From the repository root:

```bash
python3 -m venv .venv && .venv/bin/pip install -r app/requirements.txt
(cd app/web && npm install && npm run build)
.venv/bin/uvicorn app.server:app --port 8000
```

Open <http://127.0.0.1:8000>. The server reads the model files from `recommender/export/`
(override with `CINEMATCH_EXPORT=/path`). It needs `movies.parquet`, `item_factors.parquet`,
`popular_top.parquet` and `als_params.json`; `metrics.csv` and `links.csv` are optional. The
files come from the Databricks volume (see the root README) and are never committed.

**Development** (hot reload): run uvicorn with `--reload` and, in `app/web`, `npm run dev`. Vite
serves the frontend on port 5173 and proxies `/api` to port 8000.

**Posters (optional).** Get a free API key at themoviedb.org and put it in a `.env` file in the
repository root (`TMDB_API_KEY=...`, or `TMDB_TOKEN=...` for a v4 read token). The server reads
it at start-up; `.env` is git-ignored, so the key is never committed. Each teammate uses their own key. Poster URLs are cached in `app/.cache/`. Without a key every film gets a generated
poster in the colours of its main genre.

## Tests

```bash
.venv/bin/python -m pytest app/tests recommender/tests -q
```

`app/tests` builds a six-movie export in a temporary folder, so it needs no Databricks files.

## API

| Endpoint | What it returns |
|---|---|
| `GET /api/meta` | genres (with Ukrainian labels), year range, model descriptions, ready-made programmes, dataset counts |
| `GET /api/search?q=` | up to 12 movies whose title contains every word (empty query = most popular) |
| `GET /api/movies?ids=1,2` | movies by id |
| `POST /api/recommend` | `{picked, model: als\|genres\|popular, mmr_lambda, filters}` → top 10 with `because`, `shared_genres`, `score` |
| `POST /api/compare` | the three models for the same picks, plus their overlap |
| `GET /api/metrics` | offline metrics from `metrics.csv` and the MMR λ curve |
| `POST /api/posters` | TMDB poster URLs (null without a key) |

Filters (genres, `year_from`, `year_to`, `hidden_gems`) are passed to the recommender as
`exclude_ids`, so ALS and MMR still run on exactly the evaluated code path.

## Demo script (about 3 minutes)

1. **Hero.** The curtains open and the question from the pitch appears: can 32 million ratings
   beat a list of popular films?
2. **Favourites.** Search for `amelie` to show that the search understands "Amelie (Fabuleux
   destin…)" and "Matrix, The". Then click the **«Поціновувач артхаусу»** example: five films are added to the favourites.
3. **Recommend.** Keep **«Схожі глядачі»** (implicit ALS + MMR λ 0.5) and press **«Показати рекомендації»**.
   Open a card: the details explain "because you liked X" and shows the shared genres.
4. **Diversity dial.** Move λ to 1.0 (pure ALS) and back to see how MMR mixes genres.
5. **Filters.** Turn on **«Тільки приховані перлини»** to show long-tail films.
6. **Compare.** Press **«Порівняти три алгоритми»**: popularity, genres and ALS side by side, with
   Recall@10 and NDCG@10 from the evaluation.
7. **New films.** Search for *The Batman* (2022) and add it: it came out after the training
   cutoff, so the app says the model does not know it and uses the other favourites.
8. **How it works.** The pipeline, the verdict (ALS +44% Recall@10 and +21% NDCG@10 over
   popularity), the MMR trade-off chart, facts from the EDA and the limitations.

## Notes and limitations

- The app shows what the model knows: films rated before 5 November 2020, recommending only
  those with at least 20 training ratings.
- `score` is an implicit-ALS preference, not stars. The card bar shows it relative to the top film.
- The data are subject to the GroupLens terms (research and education, no redistribution), so
  the app is meant to run locally and the export files stay out of Git.
