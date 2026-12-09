# Databricks notebook source
# 02 - Baselines: popularity and content-based (genres), via the same recommender.py functions
# as the app. Unlike the app, the user's whole train history is excluded, not only the picks.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

import json
import os
import time
import numpy as np
import pandas as pd

rec = import_recommender()
tmp_dir = f'/Volumes/{catalog}/{schema}/data/recommender_tmp_02'
info = {'recommender_version': rec.__version__,
        'min_popularity_genres': rec.MIN_POPULARITY_FOR_GENRES}


def table_to_pandas(df, name):
    path = f'{tmp_dir}/{name}'
    df.write.mode('overwrite').parquet(path)
    return pd.read_parquet(path)

# COMMAND ----------

# Movies without train ratings: popularity 0 and long tail (as in the 07 export).
pop = table('rec_movie_pop_train')
movies_sdf = (table('rec_movie_genres')
              .join(table('silver_movies').select('movieId', 'title'), 'movieId', 'left')
              .join(pop.select('movieId', 'n_ratings', 'is_long_tail'), 'movieId', 'left')
              .select('movieId', 'title', 'genres',
                      F.coalesce('n_ratings', F.lit(0)).alias('popularity'),
                      F.coalesce('is_long_tail', F.lit(True)).alias('is_long_tail')))
movies = table_to_pandas(movies_sdf, 'movies').sort_values('movieId')  # ties by movieId, like pop_rank

art = rec.Artifacts(movies, item_ids=[], item_factors=np.zeros((0, 1)))
info['movies_in_catalog'] = len(art.movies)
info['movies_with_train_ratings'] = int((art.movies['popularity'] > 0).sum())
info['genre_candidates'] = int((art.movies['popularity'] >= rec.MIN_POPULARITY_FOR_GENRES).sum())

# COMMAND ----------

eval_users = table('rec_eval_users').select('userId')
history = table_to_pandas(table('rec_ratings_split')
                          .where("split = 'train'")
                          .join(eval_users, 'userId')
                          .select('userId', 'movieId', 'rating'), 'history')
seen_by_user = {u: g.to_numpy() for u, g in history.groupby('userId')['movieId']}
liked = history[history['rating'] >= RELEVANT_MIN]
liked_by_user = {u: g.to_numpy() for u, g in liked.groupby('userId')['movieId']}
eval_ids = sorted(seen_by_user)
info['eval_users'] = len(eval_ids)
info['eval_user_train_rows'] = len(history)

# COMMAND ----------

rows = []
start = time.time()
for i, user in enumerate(eval_ids):
    seen = seen_by_user[user]
    results = {
        'popularity': rec.recommend_popular(K, exclude_ids=seen, artifacts=art),
        'content_genres': rec.recommend_by_genres(liked_by_user.get(user, []), K,
                                                  exclude_ids=seen, artifacts=art),
    }
    for model, top in results.items():
        rows.append(pd.DataFrame({'model': model, 'userId': user,
                                  'rank': np.arange(1, len(top) + 1),
                                  'movieId': top['movieId'].to_numpy(),
                                  'score': top['score'].to_numpy(dtype=np.float64)}))
    if (i + 1) % 1000 == 0:
        print(f'{i + 1} / {len(eval_ids)} users, {time.time() - start:.0f} s')
info['seconds_recommending'] = round(time.time() - start, 1)
recs_pdf = pd.concat(rows, ignore_index=True)

# COMMAND ----------

os.makedirs(tmp_dir, exist_ok=True)
recs_pdf.to_parquet(f'{tmp_dir}/recs.parquet', index=False)
recs_sdf = spark.read.parquet(f'{tmp_dir}/recs.parquet')
for model in ['popularity', 'content_genres']:
    info[f'{model}_rows'] = save_recs(recs_sdf.where(F.col('model') == model), model).count()

# COMMAND ----------

# Checks: list lengths per model, no train movie recommended, one example user.
saved = table('rec_recs').where(F.col('model').isin('popularity', 'content_genres'))
per_model = (saved.groupBy('model', 'userId').agg(F.count('*').alias('n'))
             .groupBy('model').agg(F.count('*').alias('users'), F.avg('n').alias('avg_len'),
                                   F.min('n').alias('min_len'), F.max('n').alias('max_len')))
for r in per_model.collect():
    info[f"{r['model']}_users"] = r['users']
    info[f"{r['model']}_avg_list_length"] = round(r['avg_len'], 3)
    info[f"{r['model']}_min_max_list_length"] = [r['min_len'], r['max_len']]

train_pairs = table('rec_ratings_split').where("split = 'train'").select('userId', 'movieId')
info['recommended_movies_already_rated_in_train'] = saved.join(train_pairs, ['userId', 'movieId']).count()

example_user = int(np.random.default_rng(SEED).choice(eval_ids))
info['example_user'] = example_user
info['example_user_liked_train_movies'] = len(liked_by_user.get(example_user, []))
example = (saved.where(F.col('userId') == example_user)
           .join(table('silver_movies').select('movieId', 'title', 'genres'), 'movieId')
           .orderBy('model', 'rank').collect())
for model in ['popularity', 'content_genres']:
    info[f'example_{model}'] = [f"{r['rank']}. {r['title']} [{r['genres']}] score={r['score']:.3f}"
                                for r in example if r['model'] == model]

dbutils.fs.rm(tmp_dir, True)
print(json.dumps(info, indent=2))
dbutils.notebook.exit(json.dumps(info))
