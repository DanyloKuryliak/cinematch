# Databricks notebook source
# 03 - Spark ALS (ALS_PARAMS in _common), trained once on train; candidates and top 10 per eval user.
# implicit_prefs=true  -> implicit ALS, model 'als', tables rec_als_*: rating = confidence strength
#                         (c = 1 + alpha * rating), score = preference.
# implicit_prefs=false -> explicit ALS, model 'als_explicit', tables rec_als_explicit_*. Kept for the
#                         report: good RMSE, but top-10s dominated by movies with very few ratings.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

import json
import os
import time
import numpy as np
import pandas as pd
from pyspark.ml.recommendation import ALS

dbutils.widgets.dropdown('implicit_prefs', 'true', ['true', 'false'])
dbutils.widgets.text('max_train_users', '0')   # 0 = all users; else eval users + a random sample
dbutils.widgets.text('n_candidates', '100')
dbutils.widgets.text('min_item_ratings', '20')

implicit = dbutils.widgets.get('implicit_prefs') == 'true'
max_train_users = int(dbutils.widgets.get('max_train_users'))
n_candidates = int(dbutils.widgets.get('n_candidates'))
min_item_ratings = int(dbutils.widgets.get('min_item_ratings'))

params = {**ALS_PARAMS, 'implicitPrefs': implicit}
model_name = 'als' if implicit else 'als_explicit'
prefix = 'rec_als' if implicit else 'rec_als_explicit'

tmp_dir = f'/Volumes/{catalog}/{schema}/data/recommender_tmp'
info = {**params, 'model': model_name, 'max_train_users': max_train_users,
        'min_item_ratings': min_item_ratings}
print(json.dumps(info, indent=2))

# COMMAND ----------

train_all = table('rec_ratings_split').where("split = 'train'").select('userId', 'movieId', 'rating')
eval_users = table('rec_eval_users').select('userId')

if max_train_users > 0:
    n_others = max(0, max_train_users - eval_users.count())
    others = (train_all.select('userId').distinct()
              .join(eval_users, 'userId', 'left_anti')
              .orderBy(F.xxhash64('userId', F.lit(SEED)), 'userId')
              .limit(n_others))
    keep_users = eval_users.unionByName(others)
    train = save(train_all.join(keep_users, 'userId', 'left_semi'), 'rec_als_train_sample')
else:
    train = train_all

info['train_rows_used'] = train.count()
info['train_users_used'] = train.select('userId').distinct().count()

# COMMAND ----------

als = ALS(userCol='userId', itemCol='movieId', ratingCol='rating',
          rank=params['rank'], regParam=params['regParam'], maxIter=params['maxIter'],
          implicitPrefs=implicit, alpha=params['alpha'],
          nonnegative=False, coldStartStrategy='drop', seed=SEED)
start = time.time()
model = als.fit(train)
info['fit_seconds'] = round(time.time() - start, 1)
print('ALS fit took', info['fit_seconds'], 's')

user_factors = save(model.userFactors.select(F.col('id').cast('int').alias('userId'),
                                             F.col('features').cast('array<float>')),
                    f'{prefix}_user_factors')
item_factors = save(model.itemFactors.select(F.col('id').cast('int').alias('movieId'),
                                             F.col('features').cast('array<float>')),
                    f'{prefix}_item_factors')
info['users_with_factors'] = user_factors.count()
info['movies_with_factors'] = item_factors.count()

# COMMAND ----------

# Scoring is done in NumPy from the factors: ALSModel.recommendForUserSubset fails on
# serverless + Unity Catalog.

def table_to_pandas(df, name):
    path = f'{tmp_dir}/{name}'
    df.write.mode('overwrite').parquet(path)
    return pd.read_parquet(path)


user_vectors = table_to_pandas(user_factors, 'user_factors')
movie_vectors = table_to_pandas(item_factors, 'item_factors')
user_ids = user_vectors['userId'].to_numpy()
movie_ids = movie_vectors['movieId'].to_numpy()
U_all = np.vstack(user_vectors['features'].to_numpy()).astype(np.float32)
V_all = np.vstack(movie_vectors['features'].to_numpy()).astype(np.float32)

# COMMAND ----------

# RMSE only for explicit ALS: implicit scores are preferences, not stars.
def rmse(ratings_pdf):
    u = pd.Index(user_ids).get_indexer(ratings_pdf['userId'])
    m = pd.Index(movie_ids).get_indexer(ratings_pdf['movieId'])
    known = (u >= 0) & (m >= 0)
    predicted = np.sum(U_all[u[known]] * V_all[m[known]], axis=1)
    error = ratings_pdf['rating'].to_numpy()[known] - predicted
    return round(float(np.sqrt(np.mean(error ** 2))), 4), int(known.sum())


if not implicit:
    train_sample = table_to_pandas(train.sample(fraction=0.01, seed=SEED), 'train_sample')
    test_eval = table_to_pandas(table('rec_ratings_split').where("split = 'test'")
                                .join(eval_users, 'userId').select('userId', 'movieId', 'rating'),
                                'test_eval')
    info['train_rmse_1pct'], info['train_rmse_rows'] = rmse(train_sample)
    info['test_rmse_eval_users'], info['test_rmse_rows'] = rmse(test_eval)
    print('RMSE train (1% sample):', info['train_rmse_1pct'],
          '| test (eval users):', info['test_rmse_eval_users'])

# COMMAND ----------

# All movies get vectors, but only movies with >= min_item_ratings train ratings are recommended:
# vectors of rarely rated movies are unreliable. The app (recommend_als) applies the same filter.
eval_ids = np.sort(table_to_pandas(eval_users, 'eval_users')['userId'].to_numpy())
eval_rows = pd.Index(user_ids).get_indexer(eval_ids)
if (eval_rows < 0).any():
    raise ValueError(f'{(eval_rows < 0).sum()} eval users have no ALS vector')
U_eval = U_all[eval_rows]
seen = table_to_pandas(train_all.join(eval_users, 'userId').select('userId', 'movieId'), 'eval_seen')

popularity = table_to_pandas(table('rec_movie_pop_train')
                             .select('movieId', 'n_ratings', 'mean_rating', 'is_long_tail'),
                             'popularity').set_index('movieId')
n_ratings = popularity['n_ratings'].reindex(movie_ids).fillna(0).to_numpy()
is_candidate = n_ratings >= min_item_ratings
cand_ids = movie_ids[is_candidate]
V_cand = V_all[is_candidate]
info['candidate_movies'] = int(is_candidate.sum())
print(f'{len(cand_ids)} of {len(movie_ids)} movies have >= {min_item_ratings} train ratings')

# Train (seen) pairs as (row in U_eval, column in V_cand), sorted by row.
seen_u = pd.Index(eval_ids).get_indexer(seen['userId'])
seen_i = pd.Index(cand_ids).get_indexer(seen['movieId'])
ok = (seen_u >= 0) & (seen_i >= 0)
seen_u, seen_i = seen_u[ok], seen_i[ok]
order = np.argsort(seen_u, kind='stable')
seen_u, seen_i = seen_u[order], seen_i[order]

parts = []
chunk = 500
for start in range(0, len(eval_ids), chunk):
    end = min(start + chunk, len(eval_ids))
    scores = U_eval[start:end] @ V_cand.T
    lo, hi = np.searchsorted(seen_u, [start, end])
    scores[seen_u[lo:hi] - start, seen_i[lo:hi]] = -np.inf
    top = np.argpartition(-scores, n_candidates, axis=1)[:, :n_candidates]
    top_scores = np.take_along_axis(scores, top, axis=1)
    best_first = np.argsort(-top_scores, axis=1, kind='stable')
    top = np.take_along_axis(top, best_first, axis=1)
    top_scores = np.take_along_axis(top_scores, best_first, axis=1)
    parts.append(pd.DataFrame({
        'userId': np.repeat(eval_ids[start:end], n_candidates),
        'rank': np.tile(np.arange(1, n_candidates + 1), end - start),
        'movieId': cand_ids[top.ravel()],
        'score': top_scores.ravel().astype(np.float64)}))

candidates_pdf = pd.concat(parts, ignore_index=True)
os.makedirs(tmp_dir, exist_ok=True)
candidates_pdf.to_parquet(f'{tmp_dir}/candidates.parquet', index=False)
candidates = save(spark.read.parquet(f'{tmp_dir}/candidates.parquet').select(
    F.col('userId').cast('int'), F.col('rank').cast('int'),
    F.col('movieId').cast('int'), F.col('score').cast('double')), f'{prefix}_candidates')
info['candidate_rows'] = candidates.count()
info['eval_users_with_candidates'] = candidates.select('userId').distinct().count()

# COMMAND ----------

info['rows_in_rec_recs'] = save_recs(candidates.where(F.col('rank') <= K), model_name).count()

# COMMAND ----------

# Popularity of the recommended movies across all eval users, and 2 example users.
titles = table_to_pandas(table('silver_movies').select('movieId', 'title'), 'titles').set_index('movieId')['title']
top10_all = candidates_pdf[candidates_pdf['rank'] <= K].join(popularity, on='movieId')
info['top10_median_train_ratings'] = float(top10_all['n_ratings'].median())
info['top10_share_under_100_ratings'] = round(float((top10_all['n_ratings'] < 100).mean()), 3)
info['top10_share_under_1000_ratings'] = round(float((top10_all['n_ratings'] < 1000).mean()), 3)
info['top10_long_tail_share'] = round(float(top10_all['is_long_tail'].mean()), 3)
info['top10_distinct_movies'] = int(top10_all['movieId'].nunique())
repeated = top10_all.groupby('movieId').size().sort_values(ascending=False).head(12)
info['top10_most_repeated'] = [
    f"{titles[m]} | in {n} users' top-10 | {int(popularity.at[m, 'n_ratings'])} train ratings, "
    f"mean {popularity.at[m, 'mean_rating']:.2f}" for m, n in repeated.items()]

example_users = np.random.default_rng(SEED).choice(eval_ids, size=2, replace=False)
info['examples'] = {}
for user in example_users:
    top10 = candidates_pdf[(candidates_pdf['userId'] == user) & (candidates_pdf['rank'] <= K)]
    info['examples'][str(user)] = [
        f"{row.rank:2d}. {titles[row.movieId]}  | score {row.score:.3f} | "
        f"{int(popularity.at[row.movieId, 'n_ratings'])} train ratings"
        for row in top10.itertuples()]

for key, value in info.items():
    print(key, ':', json.dumps(value, indent=2) if isinstance(value, (list, dict)) else value)

# COMMAND ----------

save(spark.createDataFrame([(k, json.dumps(v) if isinstance(v, (list, dict)) else str(v))
                            for k, v in info.items()], 'key string, value string'),
     f'{prefix}_info')
dbutils.fs.rm(tmp_dir, True)
dbutils.notebook.exit(json.dumps(info))
