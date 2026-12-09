# Databricks notebook source
# 07 - Export the evaluated model for the app (no refit) as single files in export_dir:
# movies.parquet, item_factors.parquet, popular_top.parquet, als_params.json.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

import json
import os
import numpy as np
import pandas as pd

dbutils.widgets.text('mmr_lambda', '')
mmr_lambda_text = dbutils.widgets.get('mmr_lambda').strip()
if not mmr_lambda_text:
    raise ValueError('Set the mmr_lambda widget to the lambda chosen from the 05 results (0..1).')
mmr_lambda = float(mmr_lambda_text)
if not 0.0 <= mmr_lambda <= 1.0:
    raise ValueError(f'mmr_lambda must be between 0 and 1, got {mmr_lambda}')

N_POPULAR = 500
tmp_dir = f'/Volumes/{catalog}/{schema}/data/recommender_tmp_07'
rec = import_recommender()
info = {'export_dir': export_dir, 'mmr_lambda': mmr_lambda}


def table_to_pandas(df, name):
    path = f'{tmp_dir}/{name}'
    df.write.mode('overwrite').parquet(path)
    return pd.read_parquet(path)


def key_value(table_name):
    return {r['key']: r['value'] for r in table(table_name).collect()}

# COMMAND ----------

# Settings come from what 03 actually trained (rec_als_info), checked against ALS_PARAMS.
als_info = key_value('rec_als_info')
split_info = key_value('rec_split_info')
params = {'implicitPrefs': als_info['implicitPrefs'] == 'True', 'alpha': float(als_info['alpha']),
          'rank': int(als_info['rank']), 'regParam': float(als_info['regParam']),
          'maxIter': int(als_info['maxIter'])}
if params != {key: ALS_PARAMS[key] for key in params}:
    raise ValueError(f'rec_als_info {params} differs from ALS_PARAMS {ALS_PARAMS}: rerun 03 first')
if not params['implicitPrefs']:
    raise ValueError('rec_als_info is not the implicit ALS model (the app uses implicit ALS)')
als_params = {**params, 'min_item_ratings': int(als_info['min_item_ratings']),
              'mmr_lambda': mmr_lambda, 'train_cutoff_utc': split_info['test_cutoff_utc']}
info['als_params'] = als_params
info['als_max_train_users'] = als_info.get('max_train_users')

# COMMAND ----------

# Movies without train ratings: pop_train = 0, long tail, no ALS factors.
pop = table('rec_movie_pop_train')
movies = table_to_pandas(
    table('rec_movie_genres')
    .join(table('silver_movies').select('movieId', 'title'), 'movieId', 'left')
    .join(pop.select('movieId', 'n_ratings', 'is_long_tail'), 'movieId', 'left')
    .select('movieId', 'title', 'genres',
            F.coalesce('n_ratings', F.lit(0)).alias('pop_train'),
            F.coalesce('is_long_tail', F.lit(True)).alias('is_long_tail')),
    'movies').sort_values('movieId', ignore_index=True)

movies['movieId'] = movies['movieId'].astype('int64')
movies['title'] = movies['title'].astype(str)
movies['year'] = pd.to_numeric(movies['title'].str.strip().str.extract(r'\((\d{4})\)$')[0]).astype('Int64')
movies['genres'] = [[str(g) for g in gs] for gs in movies['genres']]
movies['pop_train'] = movies['pop_train'].astype('int64')
movies['is_long_tail'] = movies['is_long_tail'].astype(bool)
movies = movies[['movieId', 'title', 'year', 'genres', 'pop_train', 'is_long_tail']]
info['movies'] = len(movies)
info['movies_without_year'] = int(movies['year'].isna().sum())
info['movies_without_train_ratings'] = int((movies['pop_train'] == 0).sum())

# COMMAND ----------

factors = table_to_pandas(table('rec_als_item_factors'), 'item_factors').sort_values('movieId', ignore_index=True)
factors = pd.DataFrame({'movieId': factors['movieId'].astype('int64'),
                        'features': [np.asarray(f, dtype=np.float32) for f in factors['features']]})
lengths = factors['features'].map(len)
if (lengths != params['rank']).any():
    raise ValueError(f'factor lengths {sorted(lengths.unique())} != rank {params["rank"]}')
not_in_catalog = ~factors['movieId'].isin(movies['movieId'])
if not_in_catalog.any():
    raise ValueError(f'{not_in_catalog.sum()} factor movies are not in the catalog')
info['item_factors'] = len(factors)
info['item_factors_expected'] = int(als_info['movies_with_factors'])

# COMMAND ----------

popular = (movies.merge(pop.select('movieId', 'pop_rank').where(F.col('pop_rank') <= N_POPULAR).toPandas(),
                        on='movieId')
           .sort_values('pop_rank'))
popular = pd.DataFrame({'movieId': popular['movieId'].astype('int64'),
                        'rank': popular['pop_rank'].astype('int64'),
                        'pop_train': popular['pop_train'].astype('int64')})
info['popular_top'] = len(popular)

# COMMAND ----------

os.makedirs(export_dir, exist_ok=True)
movies.to_parquet(f'{export_dir}/movies.parquet', index=False)
factors.to_parquet(f'{export_dir}/item_factors.parquet', index=False)
popular.to_parquet(f'{export_dir}/popular_top.parquet', index=False)
with open(f'{export_dir}/als_params.json', 'w', encoding='utf-8') as f:
    json.dump(als_params, f, indent=2)
info['files'] = {name: os.path.getsize(f'{export_dir}/{name}') for name in sorted(os.listdir(export_dir))}

# COMMAND ----------

art = rec.load_artifacts(export_dir)
info['loaded_movies'], info['loaded_factor_rows'] = len(art.movies), len(art.item_ids)

# Exported factors must reproduce the evaluated 'als' scores (user vector . movie vector), 20 users.
check_users = (table('rec_recs').where("model = 'als'").select('userId').distinct()
               .orderBy(F.xxhash64('userId', F.lit(SEED)), 'userId').limit(20))
stored = table_to_pandas(table('rec_recs').where("model = 'als'").join(check_users, 'userId')
                         .select('userId', 'movieId', 'score'), 'check_recs')
user_vectors = table_to_pandas(table('rec_als_user_factors').join(check_users, 'userId'), 'check_users')
user_vec = {u: np.asarray(f, dtype=np.float64) for u, f in zip(user_vectors['userId'], user_vectors['features'])}
recomputed = [float(user_vec[u] @ art.item_factors[art.row_of[int(m)]])
              for u, m in zip(stored['userId'], stored['movieId'])]
info['check_als_rows'] = len(stored)
info['check_als_max_abs_score_diff'] = float(np.max(np.abs(np.array(recomputed) - stored['score'].to_numpy())))
if len(stored) == 0 or info['check_als_max_abs_score_diff'] > 1e-3:
    raise ValueError(f"Exported factors do not reproduce the evaluated 'als' scores: {info}")

demo_picks = popular['movieId'].head(3).tolist()
demo = rec.recommend_als(demo_picks, n=10, mmr_lambda=mmr_lambda)
info['demo_picks'] = [art.movies.at[m, 'title'] for m in demo_picks]
info['demo_recommendations'] = [f"{r.title} (because: {r.because})" for r in demo.itertuples()]

dbutils.fs.rm(tmp_dir, True)
print(json.dumps(info, indent=2, default=str))
dbutils.notebook.exit(json.dumps(info, default=str))
