# Databricks notebook source
# Shared setup for the recommender notebooks (loaded with %run ./_common).

import importlib
import re
import sys
import numpy as np
import pandas as pd
from pyspark.sql import functions as F

# COMMAND ----------

dbutils.widgets.text('catalog', 'workspace')
dbutils.widgets.text('schema', 'cinematch')
catalog = dbutils.widgets.get('catalog')
schema = dbutils.widgets.get('schema')

for name in (catalog, schema):
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name):
        raise ValueError(f'Not a simple SQL name: {name}')

ns = f'`{catalog}`.`{schema}`'
export_dir = f'/Volumes/{catalog}/{schema}/data/recommender'

spark.conf.set('spark.sql.session.timeZone', 'UTC')

SEED = 42
K = 10
RELEVANT_MIN = 4.0   # test rating >= 4 = relevant

# Implicit ALS: rating = confidence strength (c = 1 + alpha * rating), score = preference.
# Explicit ALS is kept only as model 'als_explicit' (good RMSE, poor top-10s).
ALS_PARAMS = {'rank': 64, 'regParam': 0.05, 'maxIter': 10, 'implicitPrefs': True, 'alpha': 10.0}

WORKSPACE_DIR = '/Workspace/Shared/CineMatch/recommender'

# COMMAND ----------

def table(name):
    return spark.table(f'{ns}.{name}')


def save(df, name):
    """Overwrite a rec_* Delta table and return it read back (serverless: no .cache())."""
    if not name.startswith('rec_'):
        raise ValueError(f'Recommender tables must start with rec_: {name}')
    (df.write.format('delta').mode('overwrite')
       .option('overwriteSchema', 'true').saveAsTable(f'{ns}.{name}'))
    return table(name)


def save_recs(df, model_name):
    """Write one model's lists (userId, rank, movieId, score) into its own rec_recs partition."""
    if not re.fullmatch(r'[A-Za-z0-9_.]+', model_name):
        raise ValueError(f'Bad model name: {model_name}')
    rows = df.select(F.lit(model_name).alias('model'),
                     F.col('userId').cast('int'), F.col('rank').cast('int'),
                     F.col('movieId').cast('int'), F.col('score').cast('double'))
    (rows.write.format('delta').mode('overwrite')
         .option('replaceWhere', f"model = '{model_name}'")
         .saveAsTable(f'{ns}.rec_recs'))
    return table('rec_recs').where(F.col('model') == model_name)


def import_recommender():
    """(Re)import recommender.py from the workspace folder; driver only, not inside UDFs."""
    if WORKSPACE_DIR not in sys.path:
        sys.path.insert(0, WORKSPACE_DIR)
    import recommender
    return importlib.reload(recommender)


METRIC_COLUMNS = ['n_users', 'users_with_recs', 'recall_at_10', 'ndcg_at_10', 'coverage',
                  'long_tail_share', 'mean_popularity', 'ild', 'recall_at_10_long_tail',
                  'n_users_long_tail']


def evaluate_lists(recs, eval_ids, relevant, pop, genres):
    """METRIC_COLUMNS for one model's top-K lists (pandas inputs); same maths as 05_evaluate."""
    eval_ids = np.asarray(eval_ids)
    recs = recs[recs['userId'].isin(eval_ids) & recs['rank'].between(1, K)]
    recs = (recs.sort_values(['userId', 'rank'])
                .drop_duplicates(['userId', 'movieId'], keep='first')[['userId', 'rank', 'movieId']])
    relevant = relevant[relevant['userId'].isin(eval_ids)]

    recs = recs.merge(pop[['movieId', 'n_ratings', 'is_long_tail']]
                      .rename(columns={'is_long_tail': 'rec_long_tail'}), on='movieId', how='left')
    recs['n_ratings'] = recs['n_ratings'].fillna(0)
    recs['rec_long_tail'] = recs['rec_long_tail'].fillna(True).astype(bool)

    hits = relevant[['userId', 'movieId', 'is_long_tail']].rename(
        columns={'is_long_tail': 'rel_long_tail'}).assign(hit=1.0)
    recs = recs.merge(hits, on=['userId', 'movieId'], how='left')
    recs['hit'] = recs['hit'].fillna(0.0)
    recs['hit_long_tail'] = recs['hit'] * recs['rel_long_tail'].fillna(False).astype(float)
    recs['dcg'] = recs['hit'] / np.log2(recs['rank'] + 1)

    n_rel = relevant.groupby('userId').size().reindex(eval_ids, fill_value=0).to_numpy()
    n_rel_lt = (relevant[relevant['is_long_tail']].groupby('userId').size()
                .reindex(eval_ids, fill_value=0).to_numpy())
    ideal = np.concatenate([[0.0], np.cumsum(1 / np.log2(np.arange(2, K + 2)))])
    idcg = ideal[np.minimum(n_rel, K)]
    has_lt = n_rel_lt > 0

    per_user = recs.groupby('userId')[['hit', 'hit_long_tail', 'dcg']].sum().reindex(eval_ids, fill_value=0.0)
    recall = per_user['hit'].to_numpy() / np.maximum(n_rel, 1)
    ndcg = np.where(idcg > 0, per_user['dcg'].to_numpy() / np.where(idcg > 0, idcg, 1), 0.0)
    recall_lt = per_user['hit_long_tail'].to_numpy()[has_lt] / n_rel_lt[has_lt]

    genre_sets = dict(zip(genres['movieId'], genres['genres']))
    ild_per_user = []
    for _, ids in recs.groupby('userId')['movieId']:
        sets = [set(genre_sets.get(m, [])) for m in ids]
        pairs = [(a, b) for i, a in enumerate(sets) for b in sets[i + 1:]]
        if pairs:
            ild_per_user.append(np.mean([1 - (len(a & b) / len(a | b) if (a | b) else 0.0)
                                         for a, b in pairs]))

    return {
        'n_users': len(eval_ids),
        'users_with_recs': int(recs['userId'].nunique()),
        'recall_at_10': float(recall.mean()),
        'ndcg_at_10': float(ndcg.mean()),
        'coverage': recs['movieId'].nunique() / len(pop),
        'long_tail_share': float(recs['rec_long_tail'].mean()),
        'mean_popularity': float(recs['n_ratings'].mean()),
        'ild': float(np.mean(ild_per_user)) if ild_per_user else float('nan'),
        'recall_at_10_long_tail': float(recall_lt.mean()) if has_lt.any() else float('nan'),
        'n_users_long_tail': int(has_lt.sum()),
    }


print(f'Using {ns}; exports go to {export_dir}')
