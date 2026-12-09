# Databricks notebook source
# 01 - Temporal split, train-only popularity / long tail, evaluation users, empty rec_recs.
# gold_movie_stats is not used: it is computed on all timestamps (leakage).
# Re-running replaces rec_recs with an empty table.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

import json
import os
import pyspark
from pyspark.sql import Window

dbutils.widgets.text('test_fraction', '0.10')
dbutils.widgets.text('n_eval_users', '10000')
dbutils.widgets.text('min_train_ratings', '5')
dbutils.widgets.text('min_train_liked', '5')
dbutils.widgets.text('head_share', '0.80')

test_fraction = float(dbutils.widgets.get('test_fraction'))
n_eval_users = int(dbutils.widgets.get('n_eval_users'))
min_train_ratings = int(dbutils.widgets.get('min_train_ratings'))
min_train_liked = int(dbutils.widgets.get('min_train_liked'))  # 06 picks up to 5 liked movies per user
head_share = float(dbutils.widgets.get('head_share'))

info = {'pyspark_client': pyspark.__version__,
        'runtime': os.environ.get('DATABRICKS_RUNTIME_VERSION')}

# COMMAND ----------

# One rating per (user, movie): keep the latest; on equal timestamps the higher rating.
interactions = table('gold_interactions').select('userId', 'movieId', 'rating', 'timestamp')

latest_first = Window.partitionBy('userId', 'movieId').orderBy(F.desc('timestamp'), F.desc('rating'))
ratings = (interactions
           .withColumn('nr', F.row_number().over(latest_first))
           .where('nr = 1')
           .drop('nr'))

# COMMAND ----------

# Temporal split: one global cutoff at the 90% timestamp quantile; older = train, newer = test.
test_cut = (interactions
            .agg(F.percentile_approx('timestamp', 1 - test_fraction, 100000).alias('cut'))
            .first()['cut'])
info['test_cutoff_unix'] = int(test_cut)
info['test_cutoff_utc'] = str(spark.sql(f'SELECT timestamp_seconds({test_cut})').first()[0])
print('test period starts at', info['test_cutoff_utc'])

split = ratings.withColumn('split', F.when(F.col('timestamp') < test_cut, 'train').otherwise('test'))
split = save(split, 'rec_ratings_split')

info['rows_in_gold_interactions'] = interactions.count()
info['rows_after_dedup'] = split.count()
info['duplicate_pairs_removed'] = info['rows_in_gold_interactions'] - info['rows_after_dedup']
for row in split.groupBy('split').agg(F.count('*').alias('rows'),
                                      F.countDistinct('userId').alias('users'),
                                      F.countDistinct('movieId').alias('movies')).collect():
    info[f"{row['split']}_rows"] = row['rows']
    info[f"{row['split']}_users"] = row['users']
    info[f"{row['split']}_movies"] = row['movies']

# COMMAND ----------

train = split.where("split = 'train'")

pop = train.groupBy('movieId').agg(F.count('*').alias('n_ratings'),
                                    F.avg('rating').alias('mean_rating'))

# Head = the most rated movies that together hold head_share (80%) of train ratings; the rest is long tail.
by_popularity = Window.orderBy(F.desc('n_ratings'), F.asc('movieId'))
total_train = info['train_rows']
pop = (pop
       .withColumn('pop_rank', F.row_number().over(by_popularity))
       .withColumn('ratings_above', F.sum('n_ratings').over(by_popularity) - F.col('n_ratings'))
       .withColumn('is_long_tail', F.col('ratings_above') >= F.lit(head_share * total_train))
       .drop('ratings_above'))
pop = save(pop, 'rec_movie_pop_train')

info['movies_in_train'] = pop.count()
info['head_movies'] = pop.where('NOT is_long_tail').count()
info['long_tail_movies'] = pop.where('is_long_tail').count()

# COMMAND ----------

# Movies with "(no genres listed)" are not in gold_movie_genres and get an empty list.
genre_lists = (table('gold_movie_genres')
               .groupBy('movieId')
               .agg(F.array_sort(F.collect_set('genre')).alias('genres')))
movie_genres = (table('silver_movies').select('movieId')
                .join(genre_lists, 'movieId', 'left')
                .withColumn('genres', F.coalesce('genres', F.array().cast('array<string>'))))
movie_genres = save(movie_genres, 'rec_movie_genres')
info['movies_in_catalog'] = movie_genres.count()

# COMMAND ----------

# Eval users: >= 5 train ratings, >= 5 of them liked, and >= 1 liked test movie.
test = split.where("split = 'test'")
train_per_user = train.groupBy('userId').agg(
    F.count('*').alias('n_train'),
    F.sum(F.when(F.col('rating') >= RELEVANT_MIN, 1).otherwise(0)).alias('n_train_liked'))
liked_test_per_user = (test.where(F.col('rating') >= RELEVANT_MIN)
                       .groupBy('userId').agg(F.count('*').alias('n_test_relevant')))

test_users = test.select('userId').distinct()
info['test_users_total'] = test_users.count()
info['test_users_cold'] = test_users.join(train_per_user, 'userId', 'left_anti').count()
info['test_users_with_liked_test_movie'] = liked_test_per_user.count()

warm_users = (train_per_user
              .where((F.col('n_train') >= min_train_ratings) & (F.col('n_train_liked') >= min_train_liked))
              .join(liked_test_per_user, 'userId'))
info['test_users_warm'] = warm_users.count()

# Repeatable sample: order by a hash of (userId, SEED).
eval_users = (warm_users
              .orderBy(F.xxhash64('userId', F.lit(SEED)), 'userId')
              .limit(n_eval_users))
eval_users = save(eval_users, 'rec_eval_users')
info['eval_users'] = eval_users.count()

# COMMAND ----------

# Relevant test movies without train ratings are kept (no model can hit them; recall stays honest)
# and count as long tail.
relevant = (test.where(F.col('rating') >= RELEVANT_MIN)
            .join(eval_users.select('userId'), 'userId')
            .join(pop.select('movieId', 'is_long_tail', F.lit(True).alias('in_train')), 'movieId', 'left')
            .select('userId', 'movieId', 'rating',
                    F.coalesce('in_train', F.lit(False)).alias('in_train'),
                    F.coalesce('is_long_tail', F.lit(True)).alias('is_long_tail')))
relevant = save(relevant, 'rec_test_relevant')

info['relevant_pairs'] = relevant.count()
info['relevant_pairs_not_in_train'] = relevant.where('NOT in_train').count()
info['relevant_pairs_long_tail'] = relevant.where('is_long_tail').count()
info['eval_users_with_long_tail_relevant'] = (relevant.where('is_long_tail')
                                              .select('userId').distinct().count())

# COMMAND ----------

# Each model notebook overwrites only its own partition (save_recs).
spark.sql(f'''
    CREATE OR REPLACE TABLE {ns}.rec_recs (
        model STRING, userId INT, rank INT, movieId INT, score DOUBLE)
    USING DELTA
    PARTITIONED BY (model)
''')
info['rec_recs_rows'] = table('rec_recs').count()

# COMMAND ----------

info['settings'] = json.dumps({'test_fraction': test_fraction, 'n_eval_users': n_eval_users,
                               'min_train_ratings': min_train_ratings, 'min_train_liked': min_train_liked,
                               'head_share': head_share, 'seed': SEED})
save(spark.createDataFrame([(k, str(v)) for k, v in info.items()], 'key string, value string'),
     'rec_split_info')

print(json.dumps(info, indent=2))
dbutils.notebook.exit(json.dumps(info))
