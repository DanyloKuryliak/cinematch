# Databricks notebook source
# 00 - Environment check: permissions, Spark ALS on serverless, applyInPandas, recommender.py import.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

import json
import os
import sys
import time
import traceback

results = {}


def run_check(name, check_function):
    start = time.time()
    try:
        details = check_function()
        results[name] = {'ok': True, 'seconds': round(time.time() - start, 1), 'details': details}
    except Exception as error:
        results[name] = {'ok': False, 'seconds': round(time.time() - start, 1),
                         'error': f'{type(error).__name__}: {error}'[:1500],
                         'trace_tail': traceback.format_exc()[-1500:]}
    print(name, '->', json.dumps(results[name], indent=2, default=str))

# COMMAND ----------

def check_versions():
    import numpy, pandas, pyspark
    return {
        'python': sys.version.split()[0],
        'pyspark': pyspark.__version__,
        'spark': spark.version,
        'numpy': numpy.__version__,
        'pandas': pandas.__version__,
        'runtime': os.environ.get('DATABRICKS_RUNTIME_VERSION'),
        'spark_session_class': type(spark).__module__ + '.' + type(spark).__name__,
    }

run_check('versions', check_versions)

# COMMAND ----------

def check_read_inputs():
    return {name: table(name).count()
            for name in ('gold_interactions', 'silver_movies', 'gold_movie_genres')}

run_check('read_inputs', check_read_inputs)

# COMMAND ----------

def check_delta_write():
    saved = save(spark.range(5), 'rec_env_check')
    rows = saved.count()
    spark.sql(f'DROP TABLE IF EXISTS {ns}.rec_env_check')
    return {'rows_written_and_read_back': rows, 'dropped': True}

run_check('delta_write', check_delta_write)

# COMMAND ----------

def check_volume_write():
    os.makedirs(export_dir, exist_ok=True)
    path = f'{export_dir}/_env_check.txt'
    with open(path, 'w') as f:
        f.write('ok')
    with open(path) as f:
        text = f.read()
    os.remove(path)
    return {'export_dir': export_dir, 'read_back': text}

run_check('volume_write', check_volume_write)

# COMMAND ----------

# Expected to fail on serverless (Spark Connect has no sparkContext).
def check_spark_context():
    return {'default_parallelism': spark.sparkContext.defaultParallelism}

run_check('spark_context', check_spark_context)

# COMMAND ----------

from pyspark.ml.recommendation import ALS

ratings = table('gold_interactions').select('userId', 'movieId', 'rating')


def make_als(rank, max_iter):
    return ALS(userCol='userId', itemCol='movieId', ratingCol='rating',
               rank=rank, maxIter=max_iter, regParam=0.05,
               coldStartStrategy='drop', seed=SEED)


# Same steps as 03: fit, save the factors as a Delta table, score movies in NumPy.
import numpy as np

small = ratings.where('userId <= 1000')
small_model = None


def check_als_small():
    global small_model
    small_model = make_als(rank=8, max_iter=5).fit(small)
    saved = save(small_model.itemFactors, 'rec_env_check_factors')
    items = saved.toPandas()
    spark.sql(f'DROP TABLE IF EXISTS {ns}.rec_env_check_factors')
    user = small_model.userFactors.orderBy('id').limit(1).toPandas()
    scores = np.vstack(items['features']) @ np.asarray(user['features'][0])
    top3 = np.argsort(-scores)[:3]
    return {
        'train_rows': small.count(),
        'item_factors': len(items),
        'user_factors': small_model.userFactors.count(),
        'factor_length': len(items['features'][0]),
        'user': int(user['id'][0]),
        'top3_movieId_score': [(int(items['id'][i]), round(float(scores[i]), 3)) for i in top3],
    }

run_check('als_small', check_als_small)

# COMMAND ----------

# Expected to fail: ALSModel.recommendForUserSubset is blocked on serverless + Unity Catalog
# ("Spark higher-order functions are not supported"), so the notebooks score from the factors instead.
def check_recommend_for_user_subset():
    some_users = small.select('userId').distinct().orderBy('userId').limit(3)
    recs = small_model.recommendForUserSubset(some_users, 3).collect()
    return {'rows': len(recs)}

run_check('als_recommendForUserSubset_not_used', check_recommend_for_user_subset)

# COMMAND ----------

def check_als_timing():
    medium = ratings.where('userId <= 6000')
    rows = medium.count()
    start = time.time()
    model = make_als(rank=64, max_iter=10).fit(medium)
    fit_seconds = round(time.time() - start, 1)
    start = time.time()
    item_factors = model.itemFactors.toPandas()
    return {'train_rows': rows, 'fit_seconds': fit_seconds,
            'item_factors_rows': len(item_factors),
            'item_factors_to_pandas_seconds': round(time.time() - start, 1)}

run_check('als_timing_rank64', check_als_timing)

# COMMAND ----------

import pandas as pd


def count_rows(user_df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({'userId': [user_df['userId'].iloc[0]], 'n': [len(user_df)]})


def check_apply_in_pandas():
    out = (ratings.where('userId <= 5')
           .groupBy('userId').applyInPandas(count_rows, 'userId int, n long')
           .orderBy('userId').collect())
    return {'ratings_per_user': [(r['userId'], r['n']) for r in out]}

run_check('apply_in_pandas', check_apply_in_pandas)

# COMMAND ----------

def check_import_module():
    import recommender
    return {'cwd': os.getcwd(), 'module_file': recommender.__file__,
            'module_version': getattr(recommender, '__version__', None)}

run_check('import_recommender_py', check_import_module)

# COMMAND ----------

expected_failures = {'spark_context', 'als_recommendForUserSubset_not_used'}
summary = {'all_needed_ok': all(r['ok'] for name, r in results.items() if name not in expected_failures),
           'failed': [name for name, r in results.items() if not r['ok']],
           'results': results}
print(json.dumps(summary, indent=2, default=str))
dbutils.notebook.exit(json.dumps(summary, default=str))
