"""Fit Euclidean K-means centers on the latest requested epoch and score all requested RAVDESS heatmaps."""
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
from sklearn.cluster import KMeans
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


def crop_weights(ratio):
    """Fraction of each patch inside the centered square, in patch units."""
    if not 0 < ratio <= 1:
        raise ValueError('center ratio must be greater than 0 and at most 1')
    lo, hi = 5 - 5 * ratio, 5 + 5 * ratio
    start = np.arange(10)
    overlap = np.maximum(0., np.minimum(start + 1, hi) - np.maximum(start, lo))
    return np.outer(overlap, overlap).ravel()


def cluster_and_score(trials, maps, center_ratio=1.0):
    weights = crop_weights(center_ratio)
    active = weights > 0
    raw = maps.reshape(-1, 100)[:, active]
    scale = np.sqrt(weights[active])
    # Squared Euclidean distance weights each patch by its area inside the crop.
    vectors = raw * scale
    frames = trials.loc[trials.index.repeat(8)].reset_index(drop=True)
    frames['tubelet'] = np.tile(np.arange(1, 9), len(trials))
    frames['relu_sum'] = (raw * weights[active]).sum(axis=1)
    # Fit raw ReLU maps only on the latest epoch. Zero maps have valid distances.
    reference = frames.epoch.eq(frames.epoch.max()).to_numpy()
    fit = vectors[reference]
    if len(fit) < 2 or np.all(fit == fit[0]):
        raise ValueError('Need two distinct heatmaps in the reference epoch.')
    model = KMeans(n_clusters=2, random_state=42, n_init=30).fit(fit)
    centers = model.cluster_centers_
    # Class 1 has the smaller total activation, class 2 the larger.
    centers = centers[np.argsort((centers * scale).sum(axis=1), kind='stable')]
    distances = cdist(vectors, centers, metric='euclidean')
    d1, d2 = distances.T
    frames['cluster'] = distances.argmin(axis=1) + 1
    frames['dist1'], frames['dist2'] = d1, d2
    # Smaller distance means greater similarity. Positive scores favor center 1.
    frames['norm_diff'] = np.divide(d2 - d1, d1 + d2,
                                    out=np.full(len(frames), np.nan), where=(d1 + d2) > 0)
    # Average per-map scores, not distances, to compute the trial score.
    grouped = frames.groupby(frames.index // 8)
    for column in ('dist1', 'dist2', 'norm_diff'):
        trials[column] = grouped[column].mean().to_numpy()
    trials['valid_tubelets'] = grouped.norm_diff.count().to_numpy()
    full = np.zeros((2, 100))
    full[:, active] = centers / scale
    return full.reshape(2, 10, 10), frames


def save_centers(centers, out, center_ratio=1.0):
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
        if center_ratio < 1:
            inside = np.abs(np.arange(160) + .5 - 80) <= 80 * center_ratio
            rgb[~np.outer(inside, inside)] = .5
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
    ax.set(xlabel='Emotion\nPaired tests, Holm adjusted within emotion     * p < .05     ** p < .01     *** p < .001', ylabel='Normalized Euclidean distance difference (d₂ − d₁) / (d₁ + d₂)',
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
    parser.add_argument('--center-ratio', type=float, default=1.0,
                        help='Centered fraction of image width and height (0 < ratio <= 1).')
    args = parser.parse_args()
    if not 0 < args.center_ratio <= 1:
        parser.error('--center-ratio must be greater than 0 and at most 1.')
    config = json.loads((args.run_dir / 'experiment.json').read_text(encoding='utf-8'))
    epochs = sorted(args.epoch)
    if len(epochs) > 2 or len(set(epochs)) != len(epochs) or not 1 <= epochs[0] <= epochs[-1] <= config['epochs']:
        parser.error(f"Choose one or two distinct epochs from 1 to {config['epochs']}.")
    tables, arrays = zip(*(read_trials(args.run_dir, e, config) for e in epochs))
    trials = pd.concat(tables, ignore_index=True)
    centers, frames = cluster_and_score(trials, np.concatenate(arrays, axis=0), args.center_ratio)
    d = trials.norm_diff
    trials['center_class'] = pd.array(np.select([d > 0, d < 0], [1, 2], default=np.nan), dtype='Int64')
    base = args.run_dir / 'analysis' / 'all_heatmap_clusters'
    if args.center_ratio < 1:
        base /= f'center_ratio_{args.center_ratio}'
    joint = len(epochs) == 2
    base /= (f'joint_{epochs[0]:03d}_{epochs[1]:03d}' if joint else f'epoch_{epochs[0]:03d}')
    base.mkdir(parents=True, exist_ok=True)
    save_centers(centers, base, args.center_ratio)
    if args.center_ratio < 1:
        np.save(base / 'crop_weights.npy', crop_weights(args.center_ratio).reshape(10, 10))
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
