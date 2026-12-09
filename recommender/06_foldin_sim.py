# Databricks notebook source
# 06 - Measured vs demo: ALS with the full history vs the app's fold-in from a few picked movies.
# Scenarios per eval user (all exclude the user's train movies; B-F call the app functions):
#   A full-history ALS (rec_recs 'als') | B fold-in from the 5 most recent liked train movies
#   B3 the same with 3 | C fold-in from the 5 most popular liked train movies | D = B + MMR
#   E content (genres) from B's picks | F popularity
# Plus 3 personas (5 picks each) at lambda 1.0 and the widget lambda.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

import inspect
import json
import os
import time

dbutils.widgets.text('mmr_lambda', '0.5')
dbutils.widgets.text('check_users', '200')
dbutils.widgets.text('check_tolerance', '0.01')    # max relative difference of the fold-in vectors

mmr_lambda = float(dbutils.widgets.get('mmr_lambda'))
check_users = int(dbutils.widgets.get('check_users'))
check_tolerance = float(dbutils.widgets.get('check_tolerance'))

tmp_dir = f'/Volumes/{catalog}/{schema}/data/recommender_tmp_06'
rec = import_recommender()
info = {'recommender_version': rec.__version__, 'mmr_lambda': mmr_lambda}
print('recommender.py version', rec.__version__)


def table_to_pandas(df, name):
    path = f'{tmp_dir}/{name}'
    df.write.mode('overwrite').parquet(path)
    return pd.read_parquet(path)

# COMMAND ----------

if 'exclude_ids' not in inspect.signature(rec.recommend_als).parameters:
    raise RuntimeError('recommender.recommend_als has no exclude_ids parameter yet: '
                       'session 2 must deploy the updated recommender.py (see PLAN.md)')

# The app functions get exactly the settings 03 used.
als_info = {r['key']: r['value'] for r in table('rec_als_info').collect()}
if als_info['implicitPrefs'] != 'True':
    raise RuntimeError('rec_als_info is not the implicit ALS model')
model_params = {'implicitPrefs': True, 'alpha': float(als_info['alpha']),
                'regParam': float(als_info['regParam']), 'rank': int(als_info['rank']),
                'maxIter': int(als_info['maxIter']),
                'min_item_ratings': int(als_info['min_item_ratings']), 'mmr_lambda': mmr_lambda}
info['model_params'] = model_params

# COMMAND ----------

eval_ids = np.sort(table_to_pandas(table('rec_eval_users').select('userId'), 'eval_users')['userId'].to_numpy())
relevant = table_to_pandas(table('rec_test_relevant').select('userId', 'movieId', 'is_long_tail'), 'relevant')
pop = table_to_pandas(table('rec_movie_pop_train').select('movieId', 'n_ratings', 'is_long_tail'), 'pop')
genres = table_to_pandas(table('rec_movie_genres'), 'genres')
titles = table_to_pandas(table('silver_movies').select('movieId', 'title'), 'titles')
factors = table_to_pandas(table('rec_als_item_factors'), 'item_factors')
eval_df = table('rec_eval_users').select('userId')
train = table_to_pandas(table('rec_ratings_split').where("split = 'train'")
                        .join(eval_df, 'userId').select('userId', 'movieId', 'rating', 'timestamp'), 'train')
als_recs = table_to_pandas(table('rec_recs').where("model = 'als'").select('userId', 'rank', 'movieId', 'score'),
                           'als_recs')
user_factors = table_to_pandas(table('rec_als_user_factors').join(eval_df, 'userId'), 'user_factors')

# Catalogue as in movies.parquet: every movie, train popularity (0 and long tail if never rated).
movies = (genres.merge(titles, on='movieId', how='left')
                .merge(pop, on='movieId', how='left')
                .rename(columns={'n_ratings': 'popularity'}))
movies['popularity'] = movies['popularity'].fillna(0).astype('int64')
movies['is_long_tail'] = movies['is_long_tail'].fillna(True).astype(bool)
item_ids = factors['movieId'].to_numpy()
item_vectors = np.vstack(factors['features'].to_numpy()).astype(np.float64)
art = rec.Artifacts(movies[['movieId', 'title', 'genres', 'popularity', 'is_long_tail']],
                    item_ids, item_vectors, info=model_params)
print(f'{len(eval_ids)} eval users, {len(train)} train ratings of them, {len(item_ids)} movies with vectors')

# COMMAND ----------

# Check: Spark's last ALS step solves the same equation as the implicit fold-in, so folding in a
# user's full train history (real ratings) must reproduce their Spark vector.
train_by_user = {user: rows for user, rows in train.groupby('userId')}
spark_vector = dict(zip(user_factors['userId'], user_factors['features']))
check_ids = np.random.default_rng(SEED).choice(eval_ids, size=min(check_users, len(eval_ids)), replace=False)
differences = []
for user in check_ids:
    rows = train_by_user[user]
    u = rec.fold_in_user(rows['movieId'].tolist(), rating=rows['rating'].to_numpy(), artifacts=art)
    target = np.asarray(spark_vector[user], dtype=np.float64)
    differences.append(np.linalg.norm(u - target) / np.linalg.norm(target))
differences = np.array(differences)
info['foldin_check'] = {'users': len(check_ids), 'median_relative_diff': float(np.median(differences)),
                        'max_relative_diff': float(differences.max()), 'tolerance': check_tolerance}
print('Fold-in check:', info['foldin_check'])
if differences.max() > check_tolerance:
    raise AssertionError(f"Fold-in check FAILED: {info['foldin_check']} -> recommender.fold_in_user "
                         'does not reproduce the Spark user vectors (is it the implicit formula?)')

# COMMAND ----------

# Picks: liked (>= 4) train movies, "recent" = newest first, "popular" = most train ratings first
# (ties: smaller movieId). Each pick gets the app default rating 5.0.
n_ratings = pop.set_index('movieId')['n_ratings']
scenarios = {
    'A_als_full_history': 'ALS, user vector learned from the full train history (measured)',
    'B_demo_k5_recent': 'demo: fold-in from the 5 most recent liked train movies',
    'B3_demo_k3_recent': 'demo: fold-in from the 3 most recent liked train movies',
    'C_demo_k5_popular': 'demo: fold-in from the 5 most popular liked train movies',
    f'D_demo_k5_recent_mmr_l{mmr_lambda:g}': f'demo B + MMR re-ranking, lambda={mmr_lambda:g}',
    'E_content_k5_recent': 'content-based (genres) from the same 5 picks as B',
    'F_popularity': 'most popular movies',
}
names = list(scenarios)
lists = {name: [] for name in names}
picks_rows = []


def keep(name, user, result):
    lists[name].append(pd.DataFrame({'userId': user, 'rank': np.arange(1, len(result) + 1),
                                     'movieId': result['movieId'].to_numpy(),
                                     'score': result['score'].to_numpy(dtype=np.float64)}))


lists['A_als_full_history'].append(als_recs)
start = time.time()
for number, user in enumerate(eval_ids, start=1):
    rows = train_by_user[user]
    seen = rows['movieId'].tolist()
    liked = rows[rows['rating'] >= RELEVANT_MIN]
    recent = liked.sort_values(['timestamp', 'movieId'], ascending=[False, True])['movieId'].tolist()
    by_pop = (liked.assign(n=n_ratings.reindex(liked['movieId']).fillna(0).to_numpy())
                   .sort_values(['n', 'movieId'], ascending=[False, True])['movieId'].tolist())
    picks = {'recent5': recent[:5], 'recent3': recent[:3], 'popular5': by_pop[:5]}
    for pick_set, ids in picks.items():
        picks_rows += [(user, pick_set, order, m) for order, m in enumerate(ids, start=1)]

    keep('B_demo_k5_recent', user, rec.recommend_als(picks['recent5'], n=K, exclude_ids=seen, artifacts=art))
    keep('B3_demo_k3_recent', user, rec.recommend_als(picks['recent3'], n=K, exclude_ids=seen, artifacts=art))
    keep('C_demo_k5_popular', user, rec.recommend_als(picks['popular5'], n=K, exclude_ids=seen, artifacts=art))
    keep(names[4], user, rec.recommend_als(picks['recent5'], n=K, mmr_lambda=mmr_lambda,
                                           exclude_ids=seen, artifacts=art))
    keep('E_content_k5_recent', user, rec.recommend_by_genres(picks['recent5'], n=K, exclude_ids=seen,
                                                              artifacts=art))
    keep('F_popularity', user, rec.recommend_popular(K, exclude_ids=seen, artifacts=art))
    if number in (100, 1000) or number % 2000 == 0:
        seconds = time.time() - start
        print(f'{number} users in {seconds:.0f}s, about {seconds / number * (len(eval_ids) - number) / 60:.1f} min left')
info['scenario_seconds'] = round(time.time() - start, 1)

# COMMAND ----------

metric_rows = []
all_lists = []
for name in names:
    recs = pd.concat(lists[name], ignore_index=True)
    all_lists.append(recs.assign(scenario=name))
    metric_rows.append({'scenario': name, 'description': scenarios[name],
                        **evaluate_lists(recs, eval_ids, relevant, pop, genres)})
foldin_metrics = pd.DataFrame(metric_rows, columns=['scenario', 'description'] + METRIC_COLUMNS)

# Scenario A holds the same lists as model 'als' in 05, so the numbers must match.
if spark.catalog.tableExists(f'{catalog}.{schema}.rec_metrics'):
    in_05 = table('rec_metrics').where("model = 'als'").collect()
    if in_05:
        a_row = foldin_metrics.iloc[0]
        info['A_vs_05_max_abs_diff'] = max(abs(a_row[c] - in_05[0][c]) for c in
                                           ('recall_at_10', 'ndcg_at_10', 'coverage', 'long_tail_share', 'ild'))
        print('Scenario A vs 05 (model als), max difference:', info['A_vs_05_max_abs_diff'])

with pd.option_context('display.width', 250, 'display.max_columns', 20):
    print(foldin_metrics.drop(columns='description').round(4).to_string(index=False))

# COMMAND ----------

save(spark.createDataFrame(
        [tuple(None if isinstance(v, float) and np.isnan(v) else v for v in r.values())
         for r in foldin_metrics.to_dict('records')],
        'scenario string, description string, n_users bigint, users_with_recs bigint, '
        'recall_at_10 double, ndcg_at_10 double, coverage double, long_tail_share double, '
        'mean_popularity double, ild double, recall_at_10_long_tail double, n_users_long_tail bigint'),
     'rec_foldin_metrics')

os.makedirs(tmp_dir, exist_ok=True)
pd.concat(all_lists, ignore_index=True)[['scenario', 'userId', 'rank', 'movieId', 'score']].to_parquet(
    f'{tmp_dir}/foldin_recs.parquet', index=False)
save(spark.read.parquet(f'{tmp_dir}/foldin_recs.parquet').select(
        'scenario', F.col('userId').cast('int'), F.col('rank').cast('int'),
        F.col('movieId').cast('int'), F.col('score').cast('double')), 'rec_foldin_recs')
pd.DataFrame(picks_rows, columns=['userId', 'pick_set', 'pick_order', 'movieId']).to_parquet(
    f'{tmp_dir}/foldin_picks.parquet', index=False)
save(spark.read.parquet(f'{tmp_dir}/foldin_picks.parquet').select(
        F.col('userId').cast('int'), 'pick_set', F.col('pick_order').cast('int'),
        F.col('movieId').cast('int')), 'rec_foldin_picks')

# COMMAND ----------

personas = {
    'horror fan': [1258, 1997, 1982, 1347, 103688],          # Shining, Exorcist, Halloween, Nightmare on Elm St, Conjuring
    'animation / family fan': [1, 6377, 68954, 5618, 152081],  # Toy Story, Finding Nemo, Up, Spirited Away, Zootopia
    'drama / arthouse fan': [4144, 1237, 6643, 6711, 4973],    # In the Mood for Love, Seventh Seal, Tokyo Story,
}                                                              # Lost in Translation, Amelie
title_of = titles.set_index('movieId')['title']
info['personas'] = {}
for persona, picks in personas.items():
    info['personas'][persona] = {'picks': [title_of[m] for m in picks]}
    print(f'\n=== {persona}: picks', info['personas'][persona]['picks'])
    for lam in (1.0, mmr_lambda):
        result = rec.recommend_als(picks, n=K, mmr_lambda=lam, artifacts=art)
        lines = [f"{i:2d}. {r.title} | {'|'.join(r.genres)} | {'LONG TAIL' if r.is_long_tail else 'head'}"
                 f" | because: {r.because}" for i, r in enumerate(result.itertuples(), start=1)]
        info['personas'][persona][f'lambda={lam:g}'] = lines
        print(f'--- lambda = {lam:g}')
        print('\n'.join(lines))

# COMMAND ----------

dbutils.fs.rm(tmp_dir, True)
info['metrics'] = [{k: (None if isinstance(v, float) and np.isnan(v) else (round(v, 5) if isinstance(v, float) else v))
                    for k, v in r.items()} for r in foldin_metrics.to_dict('records')]
dbutils.notebook.exit(json.dumps(info, default=str))
