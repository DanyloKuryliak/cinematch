# Databricks notebook source
# 04 - MMR re-ranking of the ALS candidates, lambda sweep (models als_mmr_l<lambda> in rec_recs).
# MMR builds each top 10 greedily: next movie = argmax of
#     lam * (ALS score scaled to 0..1) - (1 - lam) * (max genre Jaccard to the movies already chosen).
# lam = 1.0 reproduces the ALS top 10; smaller lam gives more genre variety.
# Uses recommender.mmr_rerank, the same function as the app; score = the ALS score of the movie.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

import json
import os
import time
import numpy as np
import pandas as pd

dbutils.widgets.text('lambdas', '1.0,0.9,0.8,0.7,0.5,0.3')
lambdas = [float(x) for x in dbutils.widgets.get('lambdas').split(',')]

rec = import_recommender()
tmp_dir = f'/Volumes/{catalog}/{schema}/data/recommender_tmp_04'
info = {'recommender_version': rec.__version__, 'lambdas': lambdas}


def model_name(lam):
    return f'als_mmr_l{lam:.1f}'


def table_to_pandas(df, name):
    path = f'{tmp_dir}/{name}'
    df.write.mode('overwrite').parquet(path)
    return pd.read_parquet(path)

# COMMAND ----------

# Sorted by ALS rank: mmr_rerank breaks ties towards the earlier candidate, so lam = 1.0 equals ALS.
candidates = table_to_pandas(table('rec_als_candidates')
                             .join(table('rec_movie_genres'), 'movieId', 'left')
                             .select('userId', 'rank', 'movieId', 'score', 'genres'), 'candidates')
candidates = candidates.sort_values(['userId', 'rank']).reset_index(drop=True)
candidates['genres'] = [list(g) if g is not None else [] for g in candidates['genres']]
info['candidate_rows'] = len(candidates)
info['users'] = int(candidates['userId'].nunique())
info['candidates_per_user_min_max'] = [int(n) for n in candidates.groupby('userId').size().agg(['min', 'max'])]
print(json.dumps(info, indent=2))

# COMMAND ----------

rows = []
start = time.time()
for i, (user, c) in enumerate(candidates.groupby('userId', sort=True)):
    ids = c['movieId'].tolist()
    scores = c['score'].to_numpy()
    genre_lists = c['genres'].tolist()
    score_of = dict(zip(ids, scores))
    for lam in lambdas:
        chosen = rec.mmr_rerank(ids, scores, genre_lists, lam, n=K)
        rows.append(pd.DataFrame({'model': model_name(lam), 'userId': user,
                                  'rank': np.arange(1, len(chosen) + 1),
                                  'movieId': chosen,
                                  'score': [float(score_of[m]) for m in chosen]}))
    if (i + 1) % 1000 == 0:
        print(f'{i + 1} / {info["users"]} users, {time.time() - start:.0f} s')
info['seconds_reranking'] = round(time.time() - start, 1)
mmr_pdf = pd.concat(rows, ignore_index=True)

# COMMAND ----------

# Check before saving: lambda = 1.0 must equal the ALS top 10.
if 1.0 in lambdas:
    als_top = table_to_pandas(table('rec_recs').where(F.col('model') == 'als')
                              .select('userId', 'rank', 'movieId'), 'als_top')
    info['lambda_1_compared_with'] = 'rec_recs als'
    if als_top.empty:
        als_top = candidates[candidates['rank'] <= K][['userId', 'rank', 'movieId']]
        info['lambda_1_compared_with'] = 'rec_als_candidates rank <= 10'
    l1 = mmr_pdf[mmr_pdf['model'] == model_name(1.0)][['userId', 'rank', 'movieId']]
    both = l1.merge(als_top, on=['userId', 'rank'], how='outer', suffixes=('_mmr', '_als'))
    info['lambda_1_mismatches'] = int((both['movieId_mmr'] != both['movieId_als']).sum())
    print('lambda = 1.0 vs ALS mismatching (user, rank) slots:', info['lambda_1_mismatches'])
    if info['lambda_1_mismatches'] > 0:
        raise AssertionError('MMR with lambda = 1.0 differs from ALS; nothing was saved.')

# COMMAND ----------

os.makedirs(tmp_dir, exist_ok=True)
mmr_pdf.to_parquet(f'{tmp_dir}/mmr.parquet', index=False)
mmr_sdf = spark.read.parquet(f'{tmp_dir}/mmr.parquet')
for lam in lambdas:
    name = model_name(lam)
    info[f'{name}_rows'] = save_recs(mmr_sdf.where(F.col('model') == name), name).count()

# COMMAND ----------

info['list_length_min_max'] = {m: [int(x) for x in g.groupby('userId').size().agg(['min', 'max'])]
                               for m, g in mmr_pdf.groupby('model')}
info['repeated_movie_in_a_list'] = int(mmr_pdf.duplicated(['model', 'userId', 'movieId']).sum())

example_user = int(np.random.default_rng(SEED).choice(candidates['userId'].unique()))
titles = table_to_pandas(table('silver_movies').select('movieId', 'title'), 'titles').set_index('movieId')['title']
genre_of = dict(zip(candidates['movieId'], candidates['genres']))
info['example_user'] = example_user
for lam in (max(lambdas), min(lambdas)):
    top = mmr_pdf[(mmr_pdf['model'] == model_name(lam)) & (mmr_pdf['userId'] == example_user)]
    info[f'example_{model_name(lam)}'] = [
        f"{r.rank:2d}. {titles.get(r.movieId, r.movieId)} [{'|'.join(genre_of[r.movieId])}] ALS score {r.score:.3f}"
        for r in top.itertuples()]

dbutils.fs.rm(tmp_dir, True)
print(json.dumps(info, indent=2))
dbutils.notebook.exit(json.dumps(info))
