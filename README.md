# CineMatch

MovieLens 32M data engineering pipeline for a film recommendation project. Analytics, recommendation models and application development are separate team workstreams.

## Status

The full pipeline and an independent validation notebook completed successfully on Databricks on 20 November 2026. Analytics, models, and the application remain to be developed by their respective workstreams.

| Dataset | Bronze rows | Silver rows | Removed |
| --- | ---: | ---: | ---: |
| Movies | 87,585 | 87,585 | 0 |
| Ratings | 32,000,204 | 32,000,204 | 0 |
| Tags | 2,000,072 | 2,000,072 | 0 |
| Links | 87,585 | 87,585 | 0 |

The validation checked official counts for movies, ratings and tags; movie key uniqueness; required rating and tag fields, rating range and increments; referential integrity; interaction counts; and read-back counts for each Parquet export. Row-count reconciliation does not establish byte-for-byte equality between Silver and exports. See [validation](databricks/validate.py).

## Architecture

The Databricks notebook downloads the official MovieLens 32M archive, verifies the four files against the published MD5 checksums, and stages the CSV files in a Unity Catalog volume, writes raw Delta tables (`bronze_*`), cleans and validates them (`silver_*`), and generates Delta analytical tables (`gold_*`). Re-running replaces the outputs table by table; a failed run can leave a mixture of old and new outputs, so use the outputs only after a successful run. Gold movie statistics describe the entire dataset and must not be used as training features or popularity baselines without first restricting ratings to the training period.

Silver preserves original Unix timestamps and adds UTC timestamps. Exact duplicate rows and records with invalid required fields or unknown movie IDs are removed; conflicting movie or link records stop the pipeline. The quality report reconciles source and cleaned row counts but combines rejected and duplicate rows. `imdbId` is stored as text to preserve leading zeros. Ratings and tags may include repeated user/movie pairs when their other fields differ.

Exports are Spark Parquet **directories** at `exports/movies.parquet`, `exports/ratings.parquet`, and `exports/tags.parquet` in the volume. They can contain multiple part files and should be read as datasets. Source data and outputs are not committed to Git.

## Run

Import `databricks/pipeline.py` and `databricks/validate.py` as Databricks notebooks and run on a compatible compute with outbound access to GroupLens and Unity Catalog permissions to create a schema, managed volume and tables. Set notebook widgets `catalog` and `schema` to an authorized namespace; defaults are `workspace` and `cinematch`. The identity executing the notebook owns its created objects, so arrange project-scoped access before team use. The notebooks use the Python standard library and PySpark provided by Databricks; see `requirements.txt`. A complete run downloads the full dataset and can incur compute and storage charges. Verify the run, row counts, access and exports before relying on the results. If compute lacks outbound access, stage the official archive through an approved route and adapt ingestion.

The dataset is provided by [GroupLens](https://grouplens.org/datasets/movielens/32m/); consult the [dataset README and terms](https://files.grouplens.org/datasets/movielens/ml-32m-README.html) before redistribution. Cite Harper and Konstan, *The MovieLens Datasets: History and Context*, DOI [10.1145/2827872](https://doi.org/10.1145/2827872).

## Team workspace

The project namespace is `workspace.cinematch`, with volume `workspace.cinematch.data`. The shared notebooks are `/Shared/CineMatch/pipeline` and `/Shared/CineMatch/validate`; the saved job is `CineMatch - MovieLens data pipeline`. The validation task runs after the pipeline task. Run it from the Databricks Jobs UI or, using an authenticated profile:

```bash
databricks jobs run-now 373620772051605 -p ucu
```

To reproduce the saved job in another workspace, import both notebooks at the paths in `databricks/job.json`, then run `databricks jobs create --json @databricks/job.json -p <profile>`. Adjust paths and notebook widget defaults for the target workspace.

The schema includes `bronze_movies`, `bronze_ratings`, `bronze_tags`, `bronze_links`, their `silver_` equivalents, and `gold_movie_stats`, `gold_movie_genres`, `gold_interactions`, and `gold_quality_report` after a successful run. Movie statistics use all timestamps and are intended for descriptive analysis only. Define train/validation/test cutoffs before fitting or evaluating recommendation models.

## Limitations

Source records are processed as a batch, and the pipeline downloads the full archive on each run. Outputs are overwritten sequentially; failed or concurrent runs can expose incomplete or mixed versions. The saved job permits one run at a time, but manually started notebooks require coordination. Quality counts combine rejected and duplicate records rather than reporting each reason. Team access is scoped to the project schema and includes modifying tables and volume files. Dataset exports remain subject to GroupLens research and redistribution conditions, including restrictions on commercial use.

## Recommendation Engine

This part of the project builds and compares recommendation models on the Gold tables and prepares the model files for the Streamlit app. The code is in `recommender/`.

### Approach

The ratings are split by time. The oldest 90% of ratings, everything before 5 November 2020, are the training set, and the newest 10% are the test set. This way the model never sees the future. A movie counts as relevant if the user rated it 4 or higher in the test period. The evaluation uses 7,660 users who have at least 5 training ratings, at least 5 liked training movies and at least one liked test movie. 64% of the test users had no training history at all, so they are not in the evaluation.

Four models are compared: popularity (the most rated movies in training), content-based (genre similarity to the movies the user liked), explicit ALS and implicit ALS from Spark ML. Both ALS models use fixed settings (rank 64, regParam 0.05, 10 iterations, alpha 10 for implicit), and nothing was tuned. Every model recommends 10 movies and never recommends a movie the user already rated. Popularity and the long tail are computed from training ratings only.

### Main result

| Model | Recall@10 | NDCG@10 | ILD | Long-tail share |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 0.025 | 0.084 | 0.790 | 0% |
| Content (genres) | 0.005 | 0.017 | 0.187 | 58% |
| Explicit ALS | 0.010 | 0.022 | 0.761 | 96% |
| Implicit ALS | 0.036 | 0.102 | 0.732 | 16% |
| Implicit ALS + MMR (λ = 0.5) | 0.036 | 0.099 | 0.866 | 15% |

ILD is the average genre difference between the movies in one list (1 minus Jaccard similarity). Long-tail share is the part of the recommended movies outside the head, which holds 80% of training ratings.

Implicit ALS is the best model. It beats popularity by 44% on Recall@10 and 21% on NDCG@10. Explicit ALS was the first attempt. It predicted ratings well (test RMSE 0.828), but 96% of its recommendations were obscure long-tail movies with high predicted stars, so it lost even to popularity. Implicit ALS treats every rating as a sign that the user watched the movie, and that is much closer to what the test measures.

### MMR re-ranking

On top of ALS, the lists are re-ranked with MMR (Maximal Marginal Relevance). ALS gives 100 candidates per user, and MMR builds the top 10 one movie at a time. At each step it picks the movie with the best mix of ALS score and genre difference from the movies already chosen. λ = 1 is plain ALS, and a smaller λ gives more variety. The tested values are λ = 1.0, 0.9, 0.8, 0.7, 0.5 and 0.3.

The demo uses λ = 0.5. It raises ILD by 18% (from 0.732 to 0.866) and costs only 2.7% of NDCG@10. λ = 0.3 gives even more variety but loses 8.1% of NDCG@10, so 0.5 is the safer choice. MMR does not increase the long-tail share much: it stays at 15 to 16% for every λ, because MMR changes the genre mix, not the popularity. The plots are [ILD vs NDCG@10](recommender/figures/ild_vs_ndcg.png) and [long-tail share vs NDCG@10](recommender/figures/long_tail_vs_ndcg.png).

### Measured vs demo

The evaluated model learns each user's vector from their whole training history. A new app user only picks a few movies, so the app uses fold-in: it solves the same ALS equation for one new user from the picked movies, with the movie vectors fixed. A check confirmed that fold-in from a full history gives back the same vector as Spark. Then the demo was simulated for the same 7,660 users:

| Scenario | Recall@10 | NDCG@10 | ILD | Long-tail share |
| --- | ---: | ---: | ---: | ---: |
| A. ALS, full history (measured) | 0.036 | 0.102 | 0.732 | 16% |
| B. Fold-in, 5 most recent liked movies | 0.039 | 0.100 | 0.722 | 13% |
| C. Fold-in, 5 most popular liked movies | 0.027 | 0.085 | 0.791 | 0% |
| D. B + MMR (λ = 0.5) | 0.037 | 0.095 | 0.870 | 16% |
| F. Popularity | 0.025 | 0.084 | 0.790 | 0% |

With 5 recent picks the demo is about as good as the full model. This is optimistic, because the most recent liked movies are close in time to the test period, while a real user picks whatever comes to mind. When the 5 picks are well-known films (C), the result is almost the same as popularity, so the demo is only as personal as the picks. With three hand-made personas, the horror and arthouse lists looked right, but the animation fan also got The Lord of the Rings and The Dark Knight, and every recommended movie was a head movie.

### Limitations

Ratings are not views. The data only shows movies people chose to rate, and implicit ALS treats even a 1-star rating as a weak positive signal. The demo simulation is artificial, because the picks come from each user's own history and not from real people using the app. No parameters were tuned. The model only knows movies rated before 5 November 2020, and it only recommends movies with at least 20 training ratings (20,090 movies), so new and very niche films never appear. The "because" explanation is just the picked movie closest in the ALS vector space, so it can look odd, for example The Dark Knight because you liked Up.

### How to run

The notebooks in `recommender/` run on Databricks serverless with environment version 6 (version 2 blocks `pyspark.ml`). They are imported with `python recommender/tools/deploy.py <notebook>` and run with `python recommender/tools/run.py <notebook>`, which sets the environment version. The order is 00_env_check, 01_split, 02_baselines, 03_als (once with `implicit_prefs=false` for explicit ALS and once with the default for implicit ALS), 04_mmr, 05_evaluate, 06_foldin_sim and 07_export. Running 01 again empties `rec_recs`, so all later notebooks must run again after it.

07 writes the app files (`movies.parquet`, `item_factors.parquet`, `popular_top.parquet`, `als_params.json`, `metrics.csv`) to `/Volumes/workspace/cinematch/data/recommender/`. Download them into `recommender/export/`, which is not committed:

```bash
databricks fs cp -r dbfs:/Volumes/workspace/cinematch/data/recommender recommender/export -p ucu
```

The app uses `recommender/recommender.py` (pandas and NumPy only). See [recommender/README.md](recommender/README.md) for how to use it.

### AI disclosure

Claude Code assisted with the recommender code and documentation. The code and results were reviewed and checked manually.

## CineMatch web app

The data product is a web app in `app/`: a FastAPI backend (`app/server.py`) that wraps `recommender/recommender.py` unchanged, and a React + Vite frontend (`app/web/`). We replaced the planned Streamlit interface with a custom frontend for a cinema-themed design; the models, metrics and data are exactly those of the Recommendation Engine.

A visitor picks 1–5 favourite films (3–5 recommended) and gets a top 10 from one of three models: popularity, genre-based content filtering, or implicit ALS with MMR (λ adjustable). Filters cover genres, release years and long-tail "hidden gems". Every recommendation explains itself ("because you liked X", shared genres), and a comparison view shows the three models side by side with their offline metrics. Example taste profiles (horror, animation, arthouse, blockbusters) make the demo quick.

```bash
python3 -m venv .venv && .venv/bin/pip install -r app/requirements.txt
databricks fs cp -r dbfs:/Volumes/workspace/cinematch/data/recommender recommender/export -p ucu
databricks fs cp dbfs:/Volumes/workspace/cinematch/data/raw/ml-32m/links.csv recommender/export/links.csv -p ucu
(cd app/web && npm install && npm run build)
.venv/bin/uvicorn app.server:app --port 8000      # open http://127.0.0.1:8000
```

`links.csv` is optional (IMDb/TMDB links and posters). Real posters appear if `TMDB_API_KEY` (or a v4 `TMDB_TOKEN`) is set; otherwise every film gets a generated poster. Tests: `.venv/bin/python -m pytest app/tests recommender/tests -q`. See [app/README.md](app/README.md) for development mode, the API and the demo script.

## AI disclosure

OpenAI Codex assisted with drafting the data pipeline and documentation. The team is responsible for reviewing, validating and understanding the submitted work.

Claude Code assisted with the web app (backend, frontend, tests and documentation); it was reviewed and tested by the Data Product workstream.
