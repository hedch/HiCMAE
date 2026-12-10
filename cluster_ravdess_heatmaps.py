"""Fit Wasserstein K-means centers on the latest requested epoch and score all requested RAVDESS heatmaps."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.stats import ttest_rel
import warnings
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist

CONDITIONS = {'both': 'AV', 'video_noise': 'VO', 'audio_neutral': 'AO'}


def trial_maps(signed):
    if signed.shape != (8, 10, 10) or not np.isfinite(signed).all():
        raise ValueError('Expected a finite 8 x 10 x 10 signed array')
    return np.maximum(signed.astype(np.float64), 0).reshape(8, 100)


def read_trials(root, epoch, config):
    records, vectors = [], []
    emotions = config['emotions']
    for fold in range(1, 7):
        base = root / f'fold_{fold:02d}'
        if epoch != config['epochs']:
            base = base / f'epoch_{epoch:03d}'
        for directory, condition in CONDITIONS.items():
            folder = base / 'explanations' / directory
            index = folder / 'single_head_retest.csv'
            if not index.exists():
                raise FileNotFoundError(f'Missing {index}. Earlier epochs require saved explanations.')
            test_path = base / f'test_{directory}.csv'
            predictions = None
            if epoch == config['epochs'] and test_path.exists():
                predictions = pd.read_csv(test_path).set_index('video', verify_integrity=True)
            with index.open(encoding='utf-8-sig', newline='') as handle:
                for row in csv.DictReader(handle):
                    path = folder / row['heatmap']
                    with np.load(path, allow_pickle=False) as archive:
                        maps = trial_maps(archive['signed'])
                    label = int(row['label'])
                    if label not in range(len(emotions)):
                        raise ValueError(f'Invalid emotion label in {index}')
                    # Earlier epochs store the original model prediction alongside the retest.
                    if predictions is None:
                        prediction = int(row['original_prediction'])
                    else:
                        trial = predictions.loc[row['video']]
                        if int(trial['label']) != label:
                            raise ValueError(f"Label mismatch for {row['video']} in {test_path}")
                        prediction = int(trial['prediction'])
                    retest = int(row['prediction'])
                    records.append(dict(epoch=epoch, fold=fold, actor=int(row['actor']),
                                        emotion=emotions[label], condition=condition,
                                        video=row['video'], heatmap=row['heatmap'],
                                        prediction=prediction, correct=int(prediction == label),
                                        correctness='Correct' if prediction == label else 'Incorrect',
                                        retest_prediction=retest, retest_correct=int(retest == label)))
                    vectors.append(maps)
    trials = pd.DataFrame(records)
    expected = pd.MultiIndex.from_product([range(1, 25), emotions, CONDITIONS.values()])
    counts = trials.groupby(['actor', 'emotion', 'condition']).size()
    if len(counts) != len(expected) or not counts.reindex(expected).eq(8).all():
        raise ValueError('Expected eight trials per actor, emotion and condition across six folds.')
    if trials.duplicated(['video', 'condition']).any() or len(
            trials.drop_duplicates(['fold', 'video', 'actor', 'emotion'])) != len(trials) // 3:
        raise ValueError('Expected each video in all three conditions in exactly one fold.')
    return trials, np.stack(vectors)


# Squared Euclidean ground cost in patch units, not flattened pixel indices.
GRID = np.indices((10, 10)).reshape(2, -1).T
COST = cdist(GRID, GRID, metric='sqeuclidean')


def w2_squared(x, center):
    """Exact discrete W2 squared, with repeated maps solved only once."""
    costs = np.empty(len(x))
    for i, p in enumerate(x):
        costs[i] = transport_cost(p, center)
        if (i + 1) % 5000 == 0:
            print(f'  Transport to current center: {i+1}/{len(x)}', flush=True)
    return costs


def transport_graph():
    # Route (row, col) -> (row, target_col) -> (target_row, target_col).
    # Squared ground costs add exactly. This uses 2000 arcs instead of 10000.
    origin, target, cost = [], [], []
    for i in range(100):
        r, c = divmod(i, 10)
        for k in range(10):
            origin.extend([i, 100 + i])
            target.extend([100 + 10*r + k, 200 + 10*k + c])
            cost.extend([(k-c)**2, (k-r)**2])
    n = len(cost)
    graph = coo_matrix((np.r_[np.ones(n), -np.ones(n)],
                        (origin + target, np.tile(np.arange(n), 2))), shape=(300, n))
    return graph.tocsc(), np.asarray(cost, dtype=float)


FLOW, ARC_COST = transport_graph()


def transport_cost(p, q):
    if np.array_equal(p, q):
        return 0.
    if np.count_nonzero(p) == 1:
        return float(COST[p.argmax()] @ q)
    if np.count_nonzero(q) == 1:
        return float(p @ COST[:, q.argmax()])
    # Scale unit masses up so small probabilities survive solver tolerances.
    rhs = np.concatenate((p, np.zeros(100), -q)) * 1e5
    result = linprog(ARC_COST, A_eq=FLOW, b_eq=rhs, method='highs-ds')
    if not result.success:
        raise RuntimeError(f'Wasserstein transport failed: {result.message}')
    return max(0., result.fun / 1e5)


def barycenter(x, counts):
    """Approximate W2 barycenter on the patch grid using debiased Sinkhorn."""
    if len(x) == 1:
        return x[0].copy()
    # Separable Gibbs kernel, regularization of one squared patch.
    images = x.reshape(-1, 10, 10)
    weights = counts / counts.sum()
    axis = np.arange(10, dtype=float)
    kernel = np.exp(-(axis[:, None] - axis[None, :])**2)

    def smooth(a):
        return kernel @ a @ kernel.T

    bar = np.full((10, 10), .01)
    correction = np.ones_like(bar)
    projected = smooth(np.ones_like(images))
    for step in range(500):
        scaling = bar / projected
        projected = smooth(images / smooth(scaling))
        logs = np.log(projected + 1e-100)
        bar = correction * np.exp(np.einsum('n,nij->ij', weights, logs))
        for _ in range(10):
            correction = np.sqrt(correction * bar / smooth(correction))
        if step >= 29 and step % 10 == 9:
            if np.std(scaling * projected, axis=0).sum() < 1e-4:
                break
    else:
        warnings.warn('Barycenter reached 500 iterations before convergence.')
    bar = bar.ravel()
    if not np.isfinite(bar).all() or bar.sum() <= 0:
        raise ValueError('Invalid Wasserstein barycenter')
    return np.ascontiguousarray(bar / bar.sum())


def fit_wasserstein(x):
    # Multiplicities preserve the weight of every reference tubelet.
    unique, counts = np.unique(x, axis=0, return_counts=True)
    if len(unique) < 2:
        raise ValueError('Need two distinct normalized maps in the reference epoch.')
    rng = np.random.default_rng(42)
    first = rng.choice(len(unique), p=counts/counts.sum())
    weights = counts * w2_squared(unique, unique[first])
    if weights.sum() <= 0:
        raise ValueError('Reference maps have no measurable spatial separation.')
    second = rng.choice(len(unique), p=weights/weights.sum())
    centers = unique[[first, second]]
    previous = None
    last_objective = None
    stable_steps = 0
    best, loss = None, np.inf
    for step in range(30):
        d = np.column_stack([w2_squared(unique, c) for c in centers])
        labels = d.argmin(axis=1)
        if labels.min() == labels.max():
            raise ValueError('Wasserstein clustering produced an empty cluster.')
        objective = np.average(d.min(axis=1), weights=counts)
        print(f'Wasserstein iteration {step+1}: mean squared W2 = {objective:.6g}', flush=True)
        # Step zero evaluates seed maps, not fitted barycenters.
        if step and objective < loss:
            best, loss, best_step = centers.copy(), objective, step + 1
        if np.array_equal(labels, previous):
            print('Stopping: cluster assignments unchanged.', flush=True)
            break
        if last_objective is not None:
            improvement = ((last_objective - objective) / last_objective
                           if last_objective > 0 else (0.0 if objective == 0 else -np.inf))
            stable_steps = stable_steps + 1 if 0 < improvement < 1e-4 else 0
            print(f'Relative improvement: {improvement:+.6%} (streak {stable_steps}/2)', flush=True)
            if stable_steps >= 2:
                print('Stopping: two consecutive decreases smaller than 0.01%.', flush=True)
                break
        last_objective = objective
        previous = labels
        if step == 29:
            print('Iteration limit reached.')
            break
        centers = np.stack([barycenter(unique[labels == k], counts[labels == k])
                            for k in range(2)])
    print(f'Using fitted centers from iteration {best_step}, mean squared W2 = {loss:.9g}.')
    return best


def cluster_and_score(trials, maps):
    vectors = maps.reshape(-1, 100)
    frames = trials.loc[trials.index.repeat(8)].reset_index(drop=True)
    frames['tubelet'] = np.tile(np.arange(1, 9), len(trials))
    frames['relu_sum'] = vectors.sum(axis=1)
    mass = vectors.sum(axis=1)
    valid = mass > 0
    reference = frames.epoch.eq(frames.epoch.max()).to_numpy() & valid
    unit = np.zeros_like(vectors, dtype=np.float64)
    unit[valid] = vectors[valid] / mass[valid, None]
    centers = fit_wasserstein(unit[reference])
    unique, inverse = np.unique(unit[valid], axis=0, return_inverse=True)
    distances = np.full((len(frames), 2), np.nan)
    distances[valid] = np.sqrt(np.column_stack(
        [w2_squared(unique, c) for c in centers]))[inverse.ravel()]
    # Both centers have unit mass. Order by raw reference member activation.
    labels = distances[reference].argmin(axis=1)
    raw = [mass[reference][labels == k].mean() for k in range(2)]
    order = np.argsort(raw, kind='stable')
    centers = centers[order]
    d1, d2 = distances[:, order].T
    frames['cluster'] = pd.array(np.where(valid, np.where(d1 <= d2, 1, 2), np.nan), dtype='Int64')
    frames['dist1'], frames['dist2'] = d1, d2
    # Smaller distance means greater similarity. Positive scores favor center 1.
    frames['norm_diff'] = np.divide(d2 - d1, d1 + d2,
                                    out=np.full(len(frames), np.nan), where=(d1 + d2) > 0)
    # Average per-map scores, not distances, to compute the trial score.
    grouped = frames.groupby(frames.index // 8)
    for column in ('dist1', 'dist2', 'norm_diff'):
        trials[column] = grouped[column].mean().to_numpy()
    trials['valid_tubelets'] = grouped.norm_diff.count().to_numpy()
    return centers.reshape(2, 10, 10), frames


def save_centers(centers, out):
    np.save(out / 'centers.npy', centers)
    # Same pixel-center convention and cubic interpolation as the overlay script.
    axis = (np.arange(160) - 7.5) / 16
    grid = np.asarray(np.meshgrid(axis, axis, indexing='ij'))
    for number, center in enumerate(centers, 1):
        # Independent display scaling preserves detail even for a weaker cluster.
        scaled = center / center.max() if center.max() > 0 else np.zeros_like(center)
        strength = map_coordinates(scaled, grid, order=3, mode='nearest')
        strength = np.clip(strength, 0, 1)
        rgb = np.stack([2 * strength, 1 - np.abs(2 * strength - 1),
                        2 * (1 - strength)], axis=-1).clip(0, 1)
        Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(out / f'center_{number}.png')


def summarize(trials, emotions, out):
    trials.to_csv(out / 'trials.csv', index=False, na_rep='NA')
    actors = (trials.groupby(['actor', 'emotion', 'condition']).norm_diff
              .agg(actor_mean='mean', valid_trials='count').reset_index())
    actors.to_csv(out / 'actor_means.csv', index=False, na_rep='NA')
    stats = (actors.groupby(['emotion', 'condition']).actor_mean
             .agg(mean='mean', sd='std', sem='sem', n_actors='count').reset_index())
    stats.to_csv(out / 'summary.csv', index=False, na_rep='NA')
    if stats.n_actors.min() < 24:
        raise ValueError('Some actors have no defined score in a cell. See actor_means.csv.')
    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(emotions))
    for offset, condition, color in zip([-1, 0, 1], CONDITIONS.values(), ['#009E73', '#D55E00', '#0072B2']):
        table = stats[stats.condition == condition].set_index('emotion').loc[emotions]
        ax.bar(x + offset * .25, table['mean'], width=.25, yerr=table["sem"],
               capsize=4, label=condition, color=color)
    tests = []
    low = min(0, (stats['mean'] - stats['sem']).min())
    high = max(0, (stats['mean'] + stats['sem']).max())
    step = max(high - low, .01) * .11
    conditions = list(CONDITIONS.values())
    for i, emotion in enumerate(emotions):
        wide = actors[actors.emotion == emotion].pivot(index='actor', columns='condition', values='actor_mean')
        rows = []
        for a, b in [(0, 1), (1, 2), (0, 2)]:
            left, right = conditions[a], conditions[b]
            delta = wide[left] - wide[right]
            t, p = ttest_rel(wide[left], wide[right]) if delta.nunique() > 1 else (np.nan, np.nan)
            rows.append(dict(epoch=trials.epoch.iloc[0], emotion=emotion, first=left, second=right,
                             mean_difference=delta.mean(), n=len(delta), df=len(delta)-1, t=t, p_raw=p))
        # Holm correction over the three planned contrasts per emotion.
        bound = 0.
        for rank, row in enumerate(sorted(rows, key=lambda r: np.nan_to_num(r['p_raw'], nan=1.))):
            p = row['p_raw']
            if np.isfinite(p):
                bound = max(bound, min(1., (3-rank)*p))
            row['p_holm'] = bound if np.isfinite(p) else np.nan
        tests.extend(rows)
        cell = stats[stats.emotion == emotion]
        y = max(0, (cell['mean'] + cell['sem']).max())
        for row in rows:
            p = row['p_holm']
            stars = '*' * sum(p < threshold for threshold in (.05, .01, .001))
            if stars:
                y += step
                l, r = [i + .25*(conditions.index(row[k])-1) for k in ('first', 'second')]
                ax.plot([l,l,r,r], [y-step*.18,y,y,y-step*.18], color='black', lw=1)
                ax.text((l+r)/2, y, stars, ha='center', va='bottom', fontsize=12)
    pd.DataFrame(tests).to_csv(out / 'paired_tests.csv', index=False, na_rep='NA')
    ax.set_ylim(low-step, high+4*step)
    ax.set_xlabel('Emotion')
    ax.axhline(0, color='#394655', linewidth=.9)
    ax.set_xticks(x)
    ax.set_xticklabels([e.capitalize() for e in emotions])
    ax.set(xlabel='Emotion\nPaired tests, Holm adjusted within emotion     * p < .05     ** p < .01     *** p < .001', ylabel='Normalized Wasserstein distance difference (d₂ − d₁) / (d₁ + d₂)',
           title=f"Epoch {trials.epoch.iloc[0]} · Mean ± SEM across 24 actors")
    ax.legend(ncol=3, loc='upper left', bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out / 'normalized_difference.png', dpi=200)
    plt.close(fig)


def summarize_correctness(trials, emotions, out):
    keys = ['condition', 'emotion', 'correctness']
    actors = (trials.groupby(keys + ['actor']).norm_diff
              .agg(actor_mean='mean', valid_trials='count', total_trials='size').reset_index())
    actors.to_csv(out / 'actor_means_by_correctness.csv', index=False, na_rep='NA')
    outcomes = ['Correct', 'Incorrect']
    index = pd.MultiIndex.from_product([CONDITIONS.values(), emotions, outcomes], names=keys)
    stats = actors.groupby(keys).agg(
        mean=('actor_mean', 'mean'), sd=('actor_mean', 'std'), n_actors=('actor_mean', 'count'),
        valid_trials=('valid_trials', 'sum'), total_trials=('total_trials', 'sum')).reindex(index)
    for col in ['n_actors', 'valid_trials', 'total_trials']:
        stats[col] = stats[col].fillna(0).astype(int)
    stats.to_csv(out / 'summary_by_correctness.csv', na_rep='NA')


def class_counts(trials, emotions, out):
    # Include actors who have no trials in a class, or no correct responses.
    keys = ['condition', 'emotion', 'center_class']
    grid = pd.MultiIndex.from_product(
        [CONDITIONS.values(), emotions, [1, 2], sorted(trials.actor.unique())],
        names=keys + ['actor'])
    counts = (trials.groupby(keys + ['actor']).correct
              .agg(correct_trials='sum', assigned_trials='size').reindex(grid, fill_value=0))
    counts.to_csv(out / 'actor_class_counts.csv')
    stats = counts.groupby(level=keys).correct_trials.agg(['mean', 'sem', 'count'])
    stats.to_csv(out / 'correct_trials_by_class.csv')
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, sharey=True)
    x = np.arange(len(emotions))
    for ax, condition in zip(axes, CONDITIONS.values()):
        ax.set_title(condition, loc='left', fontweight='bold')
        for k, offset, color in [(1, -.19, '#00796B'), (2, .19, '#C45828')]:
            group = stats.loc[condition].xs(k, level='center_class').loc[emotions]
            ax.bar(x+offset, group['mean'], width=.36, yerr=group['sem'], capsize=4,
                   label=f'Class {k}', color=color)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([e.capitalize() for e in emotions])
    axes[1].set_ylabel('Correct trials per actor')
    fig.suptitle(f"Epoch {trials.epoch.iloc[0]} · Correct trials by class · Mean ± SEM across 24 actors")
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2,
               bbox_to_anchor=(.5, .96), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(out / 'correct_trials_by_class.png', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', '--result-folder', type=Path, required=True)
    parser.add_argument('--epoch', nargs='+', type=int, required=True)
    args = parser.parse_args()
    config = json.loads((args.run_dir / 'experiment.json').read_text(encoding='utf-8'))
    epochs = sorted(args.epoch)
    if len(epochs) > 2 or len(set(epochs)) != len(epochs) or not 1 <= epochs[0] <= epochs[-1] <= config['epochs']:
        parser.error(f"Choose one or two distinct epochs from 1 to {config['epochs']}.")
    tables, arrays = zip(*(read_trials(args.run_dir, e, config) for e in epochs))
    trials = pd.concat(tables, ignore_index=True)
    centers, frames = cluster_and_score(trials, np.concatenate(arrays, axis=0))
    d = trials.norm_diff
    trials['center_class'] = pd.array(np.select([d > 0, d < 0], [1, 2], default=np.nan), dtype='Int64')
    base = args.run_dir / 'analysis' / 'all_heatmap_clusters' / 'wasserstein'
    joint = len(epochs) == 2
    base /= (f'joint_{epochs[0]:03d}_{epochs[1]:03d}' if joint else f'epoch_{epochs[0]:03d}')
    base.mkdir(parents=True, exist_ok=True)
    save_centers(centers, base)
    for epoch in epochs:
        out = base / f'epoch_{epoch:03d}' if joint else base
        out.mkdir(parents=True, exist_ok=True)
        subset = trials[trials.epoch == epoch].copy()
        frames[frames.epoch == epoch].to_csv(out / 'tubelets.csv', index=False, na_rep='NA')
        print('Epoch', epoch, 'unclassified trials (zero or undefined):', subset.center_class.isna().sum())
        summarize(subset, config['emotions'], out)
        summarize_correctness(subset, config['emotions'], out)
        class_counts(subset, config['emotions'], out)
        print('Results:', out)


if __name__ == '__main__':
    main()
