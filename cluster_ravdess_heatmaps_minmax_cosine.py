"""Fit two spherical K-means centers on correct single-head retest trials at the latest selected epoch.

Each eligible trial contributes one min-max scaled, unit-length mean of eight preprocessed maps.
All trials retain their original frame-wise min-max cosine scoring for analysis."""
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

CONDITIONS = {'both': 'AV', 'video_noise': 'VO', 'audio_neutral': 'AO'}


def trial_maps(signed, map_key='positive'):
    if signed.shape != (8, 10, 10) or not np.isfinite(signed).all():
        raise ValueError('Expected a finite 8 x 10 x 10 signed array')
    values = signed.astype(np.float64)
    if map_key == 'positive':
        values = np.maximum(values, 0)
    return values.reshape(8, 100)


def read_trials(root, epoch, config, map_key='positive'):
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
                        maps = trial_maps(archive['signed'], map_key)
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


def minmax_rows(rows):
    shifted = rows - rows.min(axis=1, keepdims=True)
    span = shifted.max(axis=1, keepdims=True)
    return np.divide(shifted, span, out=np.zeros_like(shifted), where=span > 0)


def spherical_kmeans(x, n_init=30, max_iter=300):
    """Two cosine clusters for nonnegative unit vectors. Keep the best converged start."""
    if len(x) < 2 or np.allclose(x, x[0], rtol=0, atol=1e-12):
        raise ValueError('Need two distinct nonconstant normalized retest-correct trial maps.')
    rng = np.random.default_rng(42)
    best_score, best = -np.inf, None
    for _ in range(n_init):
        first = x[rng.integers(len(x))]
        # For unit vectors, half the squared chord length equals cosine distance.
        weights = np.square(x - first).sum(axis=1)
        second = x[rng.choice(len(x), p=weights / weights.sum())]
        centers = np.stack([first, second])
        previous = None
        for _ in range(max_iter):
            similarity = x @ centers.T
            labels = similarity.argmax(axis=1)
            if labels.min() == labels.max():
                break
            if np.array_equal(labels, previous):
                score = similarity.max(axis=1).sum()
                if score > best_score:
                    best_score, best = score, (centers, labels)
                break
            previous = labels
            sums = np.stack([x[labels == k].sum(axis=0) for k in range(2)])
            centers = sums / np.linalg.norm(sums, axis=1, keepdims=True)
    if best is None:
        raise ValueError('No stable two-cluster solution. Check variation in trial means.')
    return best


def cluster_and_score(trials, maps):
    vectors = maps.reshape(-1, 100)
    frames = trials.loc[trials.index.repeat(8)].reset_index(drop=True)
    frames['tubelet'] = np.tile(np.arange(1, 9), len(trials))
    frames['relu_sum'] = vectors.sum(axis=1)
    # Fit only trials correctly classified by the single-head model that produced the maps.
    reference = (trials.epoch.eq(trials.epoch.max()) & trials.retest_correct.eq(1)).to_numpy()
    means = maps.mean(axis=1)
    # Constant maps become zero after min-max scaling and have no cosine direction.
    valid = np.ptp(means, axis=1) > 0
    print('Constant retest-correct trial means excluded:', int((reference & ~valid).sum()))
    reference &= valid
    fit = minmax_rows(means[reference])
    fit /= np.linalg.norm(fit, axis=1, keepdims=True)
    centers, labels = spherical_kmeans(fit)
    # Preserve the class convention by sorting AFTER fitting on normalized patterns.
    activation = means[reference].sum(axis=1)
    order = np.argsort([activation[labels == k].mean() for k in range(2)], kind='stable')
    centers = centers[order]
    trials['fit_cluster'] = pd.array([pd.NA] * len(trials), dtype='Int64')
    trials.loc[reference, 'fit_cluster'] = np.argsort(order)[labels] + 1
    trials['fit_cosine'] = np.nan
    trials.loc[reference, 'fit_cosine'] = (fit @ centers.T).max(axis=1)
    normalized = minmax_rows(vectors)
    references = minmax_rows(centers)
    lengths = (np.linalg.norm(normalized, axis=1)[:, None]
               * np.linalg.norm(references, axis=1)[None, :])
    cosines = np.divide(normalized @ references.T, lengths,
                        out=np.full_like(lengths, np.nan), where=lengths > 0).clip(0, 1)
    c1, c2 = cosines.T
    # Frame-level distances refer to the existing min-max cosine scoring step.
    frames['dist1'], frames['dist2'] = 1 - c1, 1 - c2
    frames['cluster'] = pd.array(np.select([c1 > c2, c2 > c1], [1, 2], default=np.nan), dtype='Int64')
    frames['cos1'], frames['cos2'] = c1, c2
    frames['norm_diff'] = np.divide(c1 - c2, c1 + c2,
                                    out=np.full(len(frames), np.nan), where=(c1 + c2) > 0)
    grouped = frames.groupby(frames.index // 8)
    for column in ('dist1', 'dist2', 'cos1', 'cos2', 'norm_diff'):
        trials[column] = grouped[column].mean().to_numpy()
    trials['valid_tubelets'] = grouped.norm_diff.count().to_numpy()
    return centers.reshape(2, 10, 10), frames


def save_centers(centers, out):
    np.save(out / 'centers.npy', centers)
    # Same pixel-center convention and cubic interpolation as the overlay script.
    axis = (np.arange(160) - 7.5) / 16
    grid = np.asarray(np.meshgrid(axis, axis, indexing='ij'))
    normalized = minmax_rows(centers.reshape(2, 100)).reshape(2, 10, 10)
    np.save(out / 'centers_normalized.npy', normalized)

    def save_image(scaled, filename):
        strength = map_coordinates(scaled, grid, order=3, mode='nearest')
        strength = np.clip(strength, 0, 1)
        rgb = np.stack([2 * strength, 1 - np.abs(2 * strength - 1),
                        2 * (1 - strength)], axis=-1).clip(0, 1)
        pixels = np.rint(rgb * 255).astype(np.uint8)
        Image.fromarray(pixels).save(out / filename)
        return bool(np.any(pixels != pixels[0, 0]))

    diagnostics = []
    for i, center in enumerate(centers, 1):
        raw_visible = save_image(center / center.max() if center.max() > 0 else center,
                                 f'center_{i}.png')
        normalized_visible = save_image(normalized[i-1], f'center_{i}_normalized.png')
        if center.max() == center.min():
            status = 'Spatially constant center; min-max cosine is undefined.'
        elif not raw_visible:
            status = f'Peak-scaled image renders one color; see center_{i}_normalized.png.'
        else:
            status = f'Spatial variation present; see center_{i}_normalized.png for full contrast.'
        print(f'Center {i}: min={center.min():.8g}, max={center.max():.8g}. {status}')
        diagnostics.append(dict(center=i, minimum=center.min(), maximum=center.max(),
                                raw_png_varies=raw_visible, normalized_png_varies=normalized_visible,
                                status=status))
    pd.DataFrame(diagnostics).to_csv(out / 'center_diagnostics.csv', index=False)


def summarize(trials, emotions, out):
    trials.to_csv(out / 'trials.csv', index=False, na_rep='NA')
    actors = (trials.groupby(['actor', 'emotion', 'condition']).norm_diff
              .agg(actor_mean='mean', valid_trials='count').reset_index())
    actors.to_csv(out / 'actor_means.csv', index=False, na_rep='NA')
    stats = (actors.groupby(['emotion', 'condition']).actor_mean
             .agg(mean='mean', sd='std', sem='sem', n_actors='count').reset_index())
    stats.to_csv(out / 'summary.csv', index=False, na_rep='NA')
    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(emotions))
    for offset, condition, color in zip([-1, 0, 1], CONDITIONS.values(), ['#009E73', '#D55E00', '#0072B2']):
        table = stats[stats.condition == condition].set_index('emotion').loc[emotions]
        ax.bar(x + offset * .25, table['mean'], width=.25, yerr=table["sem"].fillna(0),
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
            paired = wide[[left, right]].dropna()
            delta = paired[left] - paired[right]
            t, p = ttest_rel(paired[left], paired[right]) if delta.nunique() > 1 else (np.nan, np.nan)
            rows.append(dict(epoch=trials.epoch.iloc[0], emotion=emotion, first=left, second=right,
                             mean_difference=delta.mean(), n=len(delta), df=max(0, len(delta)-1), t=t, p_raw=p))
        # Bonferroni correction over the three planned contrasts per emotion.
        for row in rows:
            p = row['p_raw']
            row['p_bonferroni'] = min(1., len(rows) * p) if np.isfinite(p) else np.nan
        tests.extend(rows)
        cell = stats[stats.emotion == emotion]
        y = max(0, (cell['mean'] + cell['sem']).max())
        for row in rows:
            p = row['p_bonferroni']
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
    ax.set(xlabel='Emotion\nPaired tests, Bonferroni adjusted within emotion     * p < .05     ** p < .01     *** p < .001', ylabel='Normalized cosine difference (cos₁ − cos₂) / (cos₁ + cos₂)',
           title=f"Epoch {trials.epoch.iloc[0]} · Mean ± SEM across contributing actors")
    ax.legend(ncol=3, loc='upper left', bbox_to_anchor=(1, 1))
    fig.tight_layout()
    return fig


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


def adjust_panel(panel):
    """Apply Bonferroni correction to planned paired tests within one panel and mark significance."""
    for row in panel:
        p = row['p_raw']
        row['p_bonferroni'] = min(1., len(panel) * p) if np.isfinite(p) else np.nan
        row['stars'] = '*' * sum(row['p_bonferroni'] < a for a in (.05, .01, .001))


def class_counts(trials, emotions, out):
    # Include actors who have no trials in a class, or no correct responses.
    keys = ['condition', 'emotion', 'center_class']
    grid = pd.MultiIndex.from_product(
        [CONDITIONS.values(), emotions, [1, 2], sorted(trials.actor.unique())],
        names=keys + ['actor'])
    counts = (trials.groupby(keys + ['actor']).correct
              .agg(correct_trials='sum', assigned_trials='size').reindex(grid, fill_value=0))
    counts = counts.sort_index()
    counts.to_csv(out / 'actor_class_counts.csv')
    stats = counts.groupby(level=keys).correct_trials.agg(['mean', 'sem', 'count'])
    stats.to_csv(out / 'correct_trials_by_class.csv')
    results = []
    peak = max(1., (stats['mean'] + stats['sem']).max())
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, sharey=True)
    x = np.arange(len(emotions))
    for ax, condition in zip(axes, CONDITIONS.values()):
        ax.set_title(condition, loc='left', fontweight='bold')
        for k, offset, color in [(1, -.19, '#00796B'), (2, .19, '#C45828')]:
            group = stats.loc[condition].xs(k, level='center_class').loc[emotions]
            ax.bar(x+offset, group['mean'], width=.36, yerr=group['sem'], capsize=4,
                   label=f'Class {k}', color=color)
        panel = []
        for emotion in emotions:
            pairs = counts.loc[(condition, emotion), 'correct_trials'].unstack('center_class')
            delta = pairs[1] - pairs[2]
            t, p = (ttest_rel(pairs[1], pairs[2]) if delta.nunique() > 1
                    else (np.nan, np.nan))
            panel.append(dict(epoch=trials.epoch.iloc[0], condition=condition, emotion=emotion,
                              n=len(pairs), df=len(pairs)-1, class1_mean=pairs[1].mean(),
                              class2_mean=pairs[2].mean(), mean_difference=delta.mean(),
                              t=t, p_raw=p))
        adjust_panel(panel)
        results.extend(panel)
        for i, row in enumerate(panel):
            if row['stars']:
                cell = stats.loc[(condition, row['emotion'])]
                y = (cell['mean'] + cell['sem']).max() + .08 * peak
                ax.plot([i-.19, i-.19, i+.19, i+.19],
                        [y-.025*peak, y, y, y-.025*peak], color='#222222', lw=1.1)
                ax.text(i, y, row['stars'], ha='center', va='bottom', fontsize=13)
        ax.set_ylim(0, 1.25 * peak)
    pd.DataFrame(results).to_csv(out / 'correct_trials_by_class_tests.csv', index=False, na_rep='NA')
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([e.capitalize() for e in emotions])
    axes[1].set_ylabel('Correct trials per actor')
    fig.suptitle(f"Epoch {trials.epoch.iloc[0]} · Correct trials by class · Mean ± SEM across 24 actors")
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2,
               bbox_to_anchor=(.5, .96), frameon=False)
    fig.text(.5, .015, 'Two-sided paired t-tests, Bonferroni adjusted across emotions within each condition'
             '     * p < .05     ** p < .01     *** p < .001', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .04, 1, .93))
    return fig


def compare_epochs(trials, epochs, out):
    """Pair actor means across the two epochs within each condition and emotion group."""
    groups = [('happy', 'sad', 'surprised', 'disgusted'), ('angry', 'fearful')]
    conditions = list(CONDITIONS.values())
    early, late = epochs
    results, actor_tables = [], []
    for group in groups:
        title = ', '.join(e.capitalize() for e in group)
        subset = trials[trials.emotion.isin(group)]
        means = subset.groupby(['condition', 'actor', 'epoch']).norm_diff.mean().unstack('epoch')
        panel = []
        for condition in conditions:
            pairs = means.loc[condition, [early, late]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(pairs) < 2:
                raise ValueError(f'Fewer than two valid pairs for {title}, {condition}')
            actor_tables.append(pairs.rename(columns={e: f'epoch_{e}' for e in epochs})
                                .reset_index().assign(emotions=title, condition=condition))
            delta = pairs[late] - pairs[early]
            t, p = (ttest_rel(pairs[late], pairs[early]) if delta.nunique() > 1
                    else (np.nan, np.nan))
            panel.append(dict(emotions=title, condition=condition, n=len(pairs), df=len(pairs)-1,
                              early_epoch=early, late_epoch=late,
                              early_mean=pairs[early].mean(), early_sem=pairs[early].sem(),
                              late_mean=pairs[late].mean(), late_sem=pairs[late].sem(),
                              mean_change=delta.mean(), t=t, p_raw=p))
        adjust_panel(panel)
        results.extend(panel)

    stats = pd.DataFrame(results)
    stats.to_csv(out / 'epoch_group_tests.csv', index=False, na_rep='NA')
    pd.concat(actor_tables).to_csv(out / 'epoch_group_actor_means.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    x = np.arange(len(conditions))
    low = min(0., (stats.early_mean-stats.early_sem).min(), (stats.late_mean-stats.late_sem).min())
    high = max(0., (stats.early_mean+stats.early_sem).max(), (stats.late_mean+stats.late_sem).max())
    pad = max(high-low, .001) * .085
    for ax, (title, data) in zip(axes, stats.groupby('emotions', sort=False)):
        ax.axhline(0, color='#455568', lw=.8)
        for offset, label, epoch, color in [(-.19, 'early', early, '#3272A1'),
                                            (.19, 'late', late, '#D47531')]:
            ax.bar(x+offset, data[label+'_mean'], width=.36, yerr=data[label+'_sem'],
                   color=color, capsize=4, label=f'Epoch {epoch}')
        for i, row in enumerate(data.itertuples()):
            if row.stars:
                y = max(0., row.early_mean+row.early_sem, row.late_mean+row.late_sem) + pad
                ax.plot([i-.19, i-.19, i+.19, i+.19], [y-.25*pad, y, y, y-.25*pad],
                        color='#222222', lw=1.1)
                ax.text(i, y, row.stars, va='bottom', ha='center', fontsize=14)
        ax.set_title(title, fontsize=13, pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(conditions)
        ax.set_ylim(low-pad, high+3*pad)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    axes[0].set_ylabel('Normalized cosine difference')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False)
    fig.text(.5, .035, 'Actor means ± SEM     Two-sided paired t-tests, Bonferroni adjusted within panel'
             '     * p < .05     ** p < .01     *** p < .001', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .075, 1, .91))
    fig.savefig(out / 'epoch_group_comparison.png', dpi=200)
    plt.close(fig)


def save_epoch_plots(plots):
    for filename, figures in plots.items():
        limits = [ax.get_ylim() for _, fig in figures for ax in fig.axes]
        bottom = min(low for low, high in limits)
        top = max(high for low, high in limits)
        for folder, fig in figures:
            for ax in fig.axes:
                ax.set_ylim(bottom, top)
            fig.savefig(folder / filename, dpi=200)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', '--result-folder', type=Path, required=True)
    parser.add_argument('--epoch', nargs='+', type=int, required=True)
    parser.add_argument('--map-key', choices=('signed', 'positive'), default='positive',
                        help='Use signed values or apply ReLU during analysis (default: positive).')
    parser.add_argument('--heatmap-source', choices=('original', 'spatial-mean'), default='original',
                        help='Select explanation method within the original training run folder.')
    parser.add_argument('--from-trials', action='store_true',
                        help='Refresh class-count and grouped epoch plots from existing joint trial CSVs.')
    args = parser.parse_args()
    config = json.loads((args.run_dir / 'experiment.json').read_text(encoding='utf-8'))
    epochs = sorted(args.epoch)
    if len(epochs) > 2 or len(set(epochs)) != len(epochs) or not 1 <= epochs[0] <= epochs[-1] <= config['epochs']:
        parser.error(f"Choose one or two distinct epochs from 1 to {config['epochs']}.")
    source_root = args.run_dir
    if args.heatmap_source == 'spatial-mean':
        source_root /= 'retest_spatial_mean'
    base = source_root / 'analysis' / 'all_heatmap_clusters'
    base /= Path('minmax_cosine') / 'retest_correct_trial_means_spherical'
    if args.map_key == 'signed':
        base /= 'signed'
    joint = len(epochs) == 2
    base /= (f'joint_{epochs[0]:03d}_{epochs[1]:03d}' if joint else f'epoch_{epochs[0]:03d}')
    if args.from_trials:
        if not joint:
            parser.error('--from-trials requires two epochs.')
        tables = []
        for epoch in epochs:
            path = base / f'epoch_{epoch:03d}' / 'trials.csv'
            table = pd.read_csv(path)
            if table.empty or not table.epoch.eq(epoch).all():
                raise ValueError(f'Unexpected epoch or empty data in {path}')
            tables.append(table)
        figures = []
        for epoch, table in zip(epochs, tables):
            folder = base / f'epoch_{epoch:03d}'
            figures.append((folder, class_counts(table, config['emotions'], folder)))
        save_epoch_plots({'correct_trials_by_class.png': figures})
        compare_epochs(pd.concat(tables, ignore_index=True), epochs, base)
        print('Results:', base)
        return
    tables, arrays = zip(*(read_trials(source_root, e, config, args.map_key) for e in epochs))
    trials = pd.concat(tables, ignore_index=True)
    centers, frames = cluster_and_score(trials, np.concatenate(arrays, axis=0))
    d = trials.norm_diff
    trials['center_class'] = pd.array(np.select([d > 0, d < 0], [1, 2], default=np.nan), dtype='Int64')
    if args.map_key == 'signed':
        frames.rename(columns={'relu_sum': 'signed_sum'}, inplace=True)
    base.mkdir(parents=True, exist_ok=True)
    save_centers(centers, base)
    members = trials.loc[trials.fit_cluster.notna(),
                         ['epoch', 'fold', 'actor', 'emotion', 'condition', 'video', 'heatmap',
                          'correct', 'retest_correct', 'fit_cluster', 'fit_cosine']]
    members.to_csv(base / 'clustering_trials.csv', index=False)
    print(f'Epoch {epochs[-1]}: fitted {len(members)} correct single-head retest trial means. '
          f'Cluster sizes: {members.fit_cluster.value_counts().sort_index().to_dict()}')
    plots = {'normalized_difference.png': [], 'correct_trials_by_class.png': []}
    for epoch in epochs:
        out = base / f'epoch_{epoch:03d}' if joint else base
        out.mkdir(parents=True, exist_ok=True)
        subset = trials[trials.epoch == epoch].copy()
        frames[frames.epoch == epoch].to_csv(out / 'tubelets.csv', index=False, na_rep='NA')
        print('Epoch', epoch, 'unclassified trials (zero or undefined):', subset.center_class.isna().sum())
        similarity = summarize(subset, config['emotions'], out)
        plots['normalized_difference.png'].append((out, similarity))
        summarize_correctness(subset, config['emotions'], out)
        performance = class_counts(subset, config['emotions'], out)
        plots['correct_trials_by_class.png'].append((out, performance))

    save_epoch_plots(plots)
    if joint:
        compare_epochs(trials, epochs, base)
    print('Results:', base)


if __name__ == '__main__':
    main()
