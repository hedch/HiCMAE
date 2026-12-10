"""Cluster peak ReLU video maps for one epoch of a six-fold RAVDESS fusion run."""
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
from sklearn.cluster import KMeans

CONDITIONS = {'both': 'AV', 'video_noise': 'VO', 'audio_neutral': 'AO'}


def peak_map(signed):
    if signed.shape != (8, 10, 10) or not np.isfinite(signed).all():
        raise ValueError('Expected a finite 8 x 10 x 10 signed array')
    positive = np.maximum(signed.astype(np.float64), 0)
    sums = positive.sum(axis=(1, 2))
    step = int(sums.argmax())  # First maximum wins ties.
    return step + 1, positive[step].ravel()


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
                        step, vector = peak_map(archive['signed'])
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
                                        retest_prediction=retest, retest_correct=int(retest == label),
                                        tubelet=step, relu_sum=vector.sum()))
                    vectors.append(vector)
    trials = pd.DataFrame(records)
    expected = pd.MultiIndex.from_product([range(1, 25), emotions, CONDITIONS.values()])
    counts = trials.groupby(['actor', 'emotion', 'condition']).size()
    if len(counts) != len(expected) or not counts.reindex(expected).eq(8).all():
        raise ValueError('Expected eight trials per actor, emotion and condition across six folds.')
    if trials.duplicated(['video', 'condition']).any() or len(
            trials.drop_duplicates(['fold', 'video', 'actor', 'emotion'])) != len(trials) // 3:
        raise ValueError('Expected each video in all three conditions in exactly one fold.')
    return trials, np.stack(vectors)


def cluster_and_score(trials, vectors):
    # Use original nonnegative magnitudes for Euclidean k-means.
    norms = np.linalg.norm(vectors, axis=1)
    valid = norms > 0
    if valid.sum() < 2 or np.all(vectors[valid] == vectors[valid][0]):
        raise ValueError('Need two distinct nonzero maps for clustering.')
    model = KMeans(n_clusters=2, random_state=42, n_init=30).fit(vectors[valid])
    # Average assigned maps directly to avoid roundoff from k-means centering.
    centers = np.stack([vectors[valid][model.labels_ == i].mean(axis=0) for i in range(2)])
    order = np.argsort(-centers.sum(axis=1), kind='stable')
    centers = centers[order]
    trials['cluster'] = pd.Series(pd.NA, index=trials.index, dtype='Int64')
    trials.loc[valid, 'cluster'] = np.argsort(order)[model.labels_] + 1
    unit_centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    cosine = np.full((len(trials), 2), np.nan)
    cosine[valid] = np.clip((vectors[valid] / norms[valid, None]) @ unit_centers.T, 0, 1)
    trials['cos1'], trials['cos2'] = cosine.T
    denominator = np.abs(cosine.sum(axis=1))
    trials['norm_diff'] = np.divide(cosine[:, 0] - cosine[:, 1], denominator,
                                    out=np.full(len(trials), np.nan), where=denominator > 0)
    return centers.reshape(2, 10, 10)


def save_centers(centers, out):
    np.save(out / 'centers.npy', centers)
    # Same pixel-center convention and cubic interpolation as the overlay script.
    axis = (np.arange(160) - 7.5) / 16
    grid = np.asarray(np.meshgrid(axis, axis, indexing='ij'))
    for number, center in enumerate(centers, 1):
        # Independent display scaling preserves detail even for a weaker cluster.
        strength = map_coordinates(center / center.max(), grid, order=3, mode='nearest')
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
             .agg(mean='mean', sd='std', n_actors='count').reset_index())
    stats.to_csv(out / 'summary.csv', index=False, na_rep='NA')
    if stats.n_actors.min() < 24:
        raise ValueError('Some actors have no defined score in a cell. See actor_means.csv.')
    fig, ax = plt.subplots(figsize=(11, 5.8))
    x = np.arange(len(emotions))
    for offset, condition, color in zip([-1, 0, 1], CONDITIONS.values(), ['#009E73', '#D55E00', '#0072B2']):
        table = stats[stats.condition == condition].set_index('emotion').loc[emotions]
        ax.bar(x + offset * .25, table['mean'], width=.25, yerr=table.sd,
               capsize=4, label=condition, color=color)
    ax.axhline(0, color='#394655', linewidth=.9)
    ax.set_xticks(x)
    ax.set_xticklabels([e.capitalize() for e in emotions])
    ax.set(xlabel='Emotion', ylabel='Normalized cosine difference (center 1 minus center 2)',
           title=f"Epoch {trials.epoch.iloc[0]} · Mean ± SD across 24 actors")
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

    fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True, sharey=True)
    x = np.arange(len(emotions))
    for ax, condition in zip(axes, CONDITIONS.values()):
        ax.axhline(0, color='#394655', linewidth=.9)
        ax.set_title(condition, loc='left', fontweight='bold')
        for offset, outcome, color in zip([-.19, .19], outcomes, ['#00796B', '#C45828']):
            group = stats.loc[condition].xs(outcome, level='correctness').loc[emotions]
            pos = x + offset
            ax.bar(pos, group['mean'], width=.36, label=outcome, color=color)
            # Sample SD requires at least two contributing actors.
            mask = group.n_actors.to_numpy() >= 2
            if mask.any():
                ax.errorbar(pos[mask], group['mean'].to_numpy()[mask], yerr=group.sd.to_numpy()[mask],
                            fmt='none', color='#233445', capsize=4)
            for center, row in zip(pos, group.itertuples()):
                ax.text(center, .97, f'n={row.n_actors}', transform=ax.get_xaxis_transform(),
                        ha='center', va='top', color=color, fontsize=9)
        ax.margins(y=.23)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([e.capitalize() for e in emotions])
    axes[1].set_ylabel('Normalized cosine difference (center 1 minus center 2)')
    fig.suptitle(f"Epoch {trials.epoch.iloc[0]} · Mean ± SD across contributing actors", fontsize=15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2,
               bbox_to_anchor=(.5, .955), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(out / 'normalized_difference_by_correctness.png', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', '--result-folder', type=Path, required=True)
    parser.add_argument('--epoch', type=int, required=True)
    args = parser.parse_args()
    config = json.loads((args.run_dir / 'experiment.json').read_text(encoding='utf-8'))
    if not 1 <= args.epoch <= config['epochs']:
        parser.error(f"Choose an epoch from 1 to {config['epochs']}.")
    trials, vectors = read_trials(args.run_dir, args.epoch, config)
    centers = cluster_and_score(trials, vectors)
    out = args.run_dir / 'analysis' / 'peak_heatmap_clusters' / f'epoch_{args.epoch:03d}'
    out.mkdir(parents=True, exist_ok=True)
    save_centers(centers, out)
    print('Trials with undefined cosine scores:', trials.norm_diff.isna().sum())
    summarize_correctness(trials, config['emotions'], out)
    summarize(trials, config['emotions'], out)
    print('Results:', out)


if __name__ == '__main__':
    main()
