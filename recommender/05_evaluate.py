# Databricks notebook source
# 05 - Metrics for every model in rec_recs on the same eval users -> rec_metrics, metrics.csv, plots.
# Recall@10 and NDCG@10 (binary) are averaged over all eval users (no list = 0); ILD = mean pairwise
# (1 - genre Jaccard) per list; long-tail recall only over users with a long-tail relevant movie.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

import json
import os
import re
import numpy as np
import pandas as pd

tmp_dir = f'/Volumes/{catalog}/{schema}/data/recommender_tmp_05'
figures_dir = f'{export_dir}/figures'
info = {}


def table_to_pandas(df, name):
    path = f'{tmp_dir}/{name}'
    df.write.mode('overwrite').parquet(path)
    return pd.read_parquet(path)

# COMMAND ----------

eval_ids = np.sort(table_to_pandas(table('rec_eval_users').select('userId'), 'eval_users')['userId'].to_numpy())
relevant = table_to_pandas(table('rec_test_relevant').select('userId', 'movieId', 'is_long_tail'), 'relevant')
pop = table_to_pandas(table('rec_movie_pop_train').select('movieId', 'n_ratings', 'is_long_tail'), 'pop')
genres = table_to_pandas(table('rec_movie_genres'), 'genres')
recs_all = table_to_pandas(table('rec_recs').select('model', 'userId', 'rank', 'movieId'), 'recs')

in_eval = recs_all['userId'].isin(eval_ids) & recs_all['rank'].between(1, K)
info['rec_rows_total'] = len(recs_all)
info['rec_rows_dropped_not_eval_user_or_rank_gt_10'] = int((~in_eval).sum())
recs = recs_all[in_eval]
# A movie listed twice for the same user would count twice as a hit; keep the best rank only.
before = len(recs)
recs = (recs.sort_values(['model', 'userId', 'rank'])
            .drop_duplicates(['model', 'userId', 'movieId'], keep='first')
            .reset_index(drop=True))
info['duplicate_rec_rows_dropped'] = before - len(recs)

relevant = relevant[relevant['userId'].isin(eval_ids)]
n_eval = len(eval_ids)
info['eval_users'] = n_eval
info['relevant_pairs'] = len(relevant)
info['catalog_movies_with_train_ratings'] = len(pop)


def model_order(name):
    fixed = ['popularity', 'content_genres', 'als', 'als_explicit']
    if name in fixed:
        return (fixed.index(name), 0, name)
    mmr = re.fullmatch(r'als_mmr_l([0-9.]+)', name)
    if mmr:
        return (len(fixed), -float(mmr.group(1)), name)
    return (len(fixed) + (1 if name.startswith('demo_') else 2), 0, name)


models = sorted(recs['model'].unique(), key=model_order)
info['models'] = models
print(f'{n_eval} eval users, {len(relevant)} relevant pairs, models: {models}')

# COMMAND ----------

# Movies without train ratings: 0 ratings and long tail (as in rec_test_relevant).
recs = recs.merge(pop.rename(columns={'is_long_tail': 'rec_long_tail'}), on='movieId', how='left')
recs['n_ratings'] = recs['n_ratings'].fillna(0)
recs['rec_long_tail'] = recs['rec_long_tail'].fillna(True).astype(bool)

hits = relevant.rename(columns={'is_long_tail': 'rel_long_tail'}).assign(hit=1.0)
recs = recs.merge(hits, on=['userId', 'movieId'], how='left')
recs['hit'] = recs['hit'].fillna(0.0)
recs['hit_long_tail'] = recs['hit'] * recs['rel_long_tail'].fillna(False).astype(float)
recs['dcg'] = recs['hit'] / np.log2(recs['rank'] + 1)

n_rel = relevant.groupby('userId').size().reindex(eval_ids, fill_value=0).to_numpy()
n_rel_lt = (relevant[relevant['is_long_tail']].groupby('userId').size()
            .reindex(eval_ids, fill_value=0).to_numpy())
ideal = np.concatenate([[0.0], np.cumsum(1 / np.log2(np.arange(2, K + 2)))])   # ideal[n] = best DCG with n hits
idcg = ideal[np.minimum(n_rel, K)]
has_lt = n_rel_lt > 0
info['eval_users_without_relevant'] = int((n_rel == 0).sum())

# Genre matrix for ILD; the extra all-zero last row fills empty slots of short lists.
genre_names = sorted({g for gs in genres['genres'] for g in gs})
movie_row = pd.Index(genres['movieId'])
genre_matrix = np.zeros((len(genres) + 1, len(genre_names)), dtype=np.float32)
exploded = genres[['movieId', 'genres']].explode('genres').dropna()
genre_matrix[movie_row.get_indexer(exploded['movieId']),
             pd.Index(genre_names).get_indexer(exploded['genres'])] = 1.0
EMPTY = len(genres)
recs['genre_row'] = movie_row.get_indexer(recs['movieId'])
recs.loc[recs['genre_row'] < 0, 'genre_row'] = EMPTY


def intra_list_diversity(model_recs):
    """Mean over users (with >= 2 movies) of the mean pairwise (1 - Jaccard) of genre sets."""
    users = model_recs['userId'].unique()
    slot = model_recs.groupby('userId').cumcount().to_numpy()
    rows = np.full((len(users), K), EMPTY)
    rows[pd.Index(users).get_indexer(model_recs['userId']), slot] = model_recs['genre_row'].to_numpy()
    filled = np.zeros((len(users), K), dtype=bool)
    filled[pd.Index(users).get_indexer(model_recs['userId']), slot] = True

    lists = genre_matrix[rows]                                      # users x K x genres
    inter = np.einsum('uig,ujg->uij', lists, lists)
    size = lists.sum(axis=2)
    union = size[:, :, None] + size[:, None, :] - inter
    jac = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    pairs = filled[:, :, None] & filled[:, None, :] & np.triu(np.ones((K, K), dtype=bool), 1)
    n_pairs = pairs.sum(axis=(1, 2))
    per_user = ((1 - jac) * pairs).sum(axis=(1, 2)) / np.maximum(n_pairs, 1)
    return float(per_user[n_pairs > 0].mean()) if (n_pairs > 0).any() else float('nan')

# COMMAND ----------

rows = []
for model in models:
    m = recs[recs['model'] == model]
    per_user = m.groupby('userId')[['hit', 'hit_long_tail', 'dcg']].sum().reindex(eval_ids, fill_value=0.0)
    recall = per_user['hit'].to_numpy() / np.maximum(n_rel, 1)
    ndcg = np.where(idcg > 0, per_user['dcg'].to_numpy() / np.where(idcg > 0, idcg, 1), 0.0)
    recall_lt = per_user['hit_long_tail'].to_numpy()[has_lt] / n_rel_lt[has_lt]
    rows.append({
        'model': model,
        'n_users': n_eval,
        'users_with_recs': int(m['userId'].nunique()),
        'recall_at_10': float(recall.mean()),
        'ndcg_at_10': float(ndcg.mean()),
        'coverage': m['movieId'].nunique() / len(pop),
        'long_tail_share': float(m['rec_long_tail'].mean()),
        'mean_popularity': float(m['n_ratings'].mean()),
        'ild': intra_list_diversity(m),
        'recall_at_10_long_tail': float(recall_lt.mean()) if has_lt.any() else float('nan'),
        'n_users_long_tail': int(has_lt.sum()),
    })

# Self-check of the vectorised ILD against a plain loop with recommender.jaccard on 20 lists.
rec = import_recommender()
genre_sets = dict(zip(genres['movieId'], genres['genres']))
if models:
    first = recs[recs['model'] == models[0]]
    sample = np.random.default_rng(SEED).choice(first['userId'].unique(), size=min(20, first['userId'].nunique()), replace=False)
    sample_recs = first[first['userId'].isin(sample)]
    by_loop = []
    for _, ids in sample_recs.groupby('userId')['movieId']:
        ids = list(ids)
        pairs = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]]
        if pairs:
            by_loop.append(np.mean([1 - rec.jaccard(genre_sets.get(a, []), genre_sets.get(b, [])) for a, b in pairs]))
    info['ild_self_check_diff'] = abs(intra_list_diversity(sample_recs) - float(np.mean(by_loop)))
    if info['ild_self_check_diff'] > 1e-6:
        raise AssertionError(f"ILD self-check failed: {info['ild_self_check_diff']}")

columns = ['model', 'n_users', 'users_with_recs', 'recall_at_10', 'ndcg_at_10', 'coverage',
           'long_tail_share', 'mean_popularity', 'ild', 'recall_at_10_long_tail', 'n_users_long_tail']
metrics = pd.DataFrame(rows, columns=columns)
with pd.option_context('display.width', 250, 'display.max_columns', 20):
    print(metrics.round(4).to_string(index=False))

# COMMAND ----------

schema_ddl = ('model string, n_users bigint, users_with_recs bigint, recall_at_10 double, '
              'ndcg_at_10 double, coverage double, long_tail_share double, mean_popularity double, '
              'ild double, recall_at_10_long_tail double, n_users_long_tail bigint')
records = [tuple(None if isinstance(v, float) and np.isnan(v) else v for v in r.values())
           for r in metrics.to_dict('records')]          # NaN -> NULL
saved = save(spark.createDataFrame(records, schema_ddl), 'rec_metrics')
info['rec_metrics_rows'] = saved.count()

os.makedirs(export_dir, exist_ok=True)
metrics.to_csv(f'{export_dir}/metrics.csv', index=False)
info['metrics_csv'] = f'{export_dir}/metrics.csv'
display(saved)

# COMMAND ----------

# Stop rule: report if ALS is below popularity on Recall@10 or NDCG@10.
by_model = metrics.set_index('model')
if {'als', 'popularity'} <= set(by_model.index):
    als, popular = by_model.loc['als'], by_model.loc['popularity']
    below = [m for m in ('recall_at_10', 'ndcg_at_10') if als[m] < popular[m]]
    info['stop_rule'] = ('TRIGGERED: als below popularity on ' + ', '.join(below)) if below else 'ok'
else:
    info['stop_rule'] = 'not checked (als or popularity missing)'
print('Stop rule:', info['stop_rule'])

# COMMAND ----------

# Trade-off plots: NDCG@10 against ILD and against long-tail share (demo models left out).
import matplotlib.pyplot as plt

TEXT, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'

mmr_points = sorted(((float(re.fullmatch(r'als_mmr_l([0-9.]+)', m).group(1)), m)
                     for m in by_model.index if re.fullmatch(r'als_mmr_l([0-9.]+)', m)), reverse=True)


def style_axes(ax, font_size):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=font_size)


def draw_als_mmr(ax, x_col):
    if mmr_points:
        xs = [by_model.at[m, x_col] for _, m in mmr_points]
        ys = [by_model.at[m, 'ndcg_at_10'] for _, m in mmr_points]
        ax.plot(xs, ys, '-o', color=BLUE, lw=2, ms=8, mec='white', mew=1.5, label='ALS + MMR', zorder=3)
    if 'als' in by_model.index:
        ax.plot(by_model.at['als', x_col], by_model.at['als', 'ndcg_at_10'], 'o', ms=15, mfc='none',
                mec=BLUE, mew=2, label='ALS (no re-ranking)', zorder=2)


def label_lambdas(fig, ax, x_col):
    """Label each MMR point, perpendicular to the line and alternating sides so neighbours don't overlap."""
    if not mmr_points:
        return
    xs = [by_model.at[m, x_col] for _, m in mmr_points]
    ys = [by_model.at[m, 'ndcg_at_10'] for _, m in mmr_points]
    fig.canvas.draw()
    pixels = ax.transData.transform(np.column_stack([xs, ys]))
    for i, (lam, _) in enumerate(mmr_points):
        tx, ty = pixels[min(i + 1, len(pixels) - 1)] - pixels[max(i - 1, 0)]
        length = np.hypot(tx, ty)
        nx, ny = (-ty / length, tx / length) if length > 0 else (0.0, 1.0)
        if i % 2 == 1:
            nx, ny = -nx, -ny
        dist = 11 + 9 * abs(nx) + (5 if i == 0 else 0)
        ax.annotate(f'λ={lam:.1f}', (xs[i], ys[i]), xytext=(nx * dist, ny * dist),
                    textcoords='offset points', ha='center', va='center', fontsize=8, color=TEXT)


def tradeoff_plot(x_col, x_label, file_name):
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    use_inset = len(mmr_points) >= 2
    draw_als_mmr(ax, x_col)
    # Explicit ALS is a grey diamond: only 3 colours stay distinguishable for colour-blind readers.
    for model, marker, color, label in [('popularity', 's', ORANGE, 'Popularity'),
                                        ('content_genres', '^', AQUA, 'Content (genres)'),
                                        ('als_explicit', 'D', MUTED, 'ALS explicit')]:
        if model in by_model.index:
            x, y = by_model.at[model, x_col], by_model.at[model, 'ndcg_at_10']
            ax.plot(x, y, marker, color=color, ms=10, mec='white', mew=1.5, label=label, zorder=3)
            ax.annotate(label, (x, y), xytext=(7, -12), textcoords='offset points', fontsize=9, color=TEXT)
    ax.set_xlabel(x_label, color=TEXT)
    ax.set_ylabel('NDCG@10', color=TEXT)
    ax.set_title(f'Accuracy vs {x_label.split(" (")[0].lower()}', color=TEXT, loc='left')
    style_axes(ax, 9)
    ax.margins(x=0.12, y=0.12)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc='upper left', bbox_to_anchor=(1.01, 1))

    if use_inset:
        inset = ax.inset_axes([0.34, 0.28, 0.40, 0.40])
        draw_als_mmr(inset, x_col)
        inset.margins(x=0.28, y=0.35)
        inset.autoscale_view()
        style_axes(inset, 7)
        inset.set_title('ALS + MMR, zoomed in', fontsize=8, color=TEXT, loc='left')
        ax.indicate_inset_zoom(inset, edgecolor=MUTED)
    label_lambdas(fig, inset if use_inset else ax, x_col)

    path = f'{figures_dir}/{file_name}'
    fig.savefig(path, bbox_inches='tight')
    plt.show()
    plt.close(fig)
    return path


plotted = [m for m in by_model.index
           if m in ('als', 'als_explicit', 'popularity', 'content_genres') or m.startswith('als_mmr_l')]
if plotted:
    os.makedirs(figures_dir, exist_ok=True)
    info['figures'] = [
        tradeoff_plot('ild', 'Intra-list diversity (ILD, genres)', 'ild_vs_ndcg.png'),
        tradeoff_plot('long_tail_share', 'Long-tail share of recommendations', 'long_tail_vs_ndcg.png'),
    ]
else:
    info['figures'] = 'skipped: none of als / als_explicit / als_mmr_l* / popularity / content_genres in rec_recs'
print('Figures:', info['figures'])

# COMMAND ----------

dbutils.fs.rm(tmp_dir, True)
info['metrics'] = [{k: (None if isinstance(v, float) and np.isnan(v) else (round(v, 5) if isinstance(v, float) else v))
                    for k, v in r.items()} for r in metrics.to_dict('records')]
print(json.dumps(info, indent=2))
dbutils.notebook.exit(json.dumps(info))
