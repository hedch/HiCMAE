"""Analyze accuracy and matched-trial video attribution similarity across six actor holdouts."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CONDITIONS = {'both': 'AV', 'video_noise': 'VO', 'audio_neutral': 'AO'}


def load_map(folder, name, key):
    with np.load(folder / name, allow_pickle=False) as data:
        matrix = data['signed'].astype(np.float64)
        if key == 'positive':
            matrix = np.maximum(matrix, 0)
    if matrix.ndim != 3 or not np.isfinite(matrix).all():
        raise ValueError(f'Invalid heatmap in {folder / name}')
    return matrix


def similarity_rows(folder, trials, fold, epoch, key):
    indices = {}
    for cond in CONDITIONS:
        index = pd.read_csv(folder / cond / 'single_head_retest.csv').set_index('video', verify_integrity=True)
        if not index.index.equals(trials.index):
            index = index.reindex(trials.index)
        if not index.label.equals(trials.label) or index.heatmap.isna().any():
            raise ValueError(f'Trial or label mismatch in {folder / cond}')
        indices[cond] = index.heatmap
    for trial, label in trials.label.items():
        maps = {name: load_map(folder / cond, indices[cond][trial], key)
                for cond, name in CONDITIONS.items()}
        for left, right in [('AO', 'AV'), ('VO', 'AV'), ('AO', 'VO')]:
            a, b = maps[left], maps[right]
            if a.shape != b.shape:
                raise ValueError(f'Mismatched heatmap grids for {trial}')
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            cosine = np.clip(np.vdot(a, b) / denom, -1., 1.) if denom else np.nan
            yield (fold, epoch, trial, label, f'{left}–{right}', cosine)


def summarize(frame, groups, value):
    return frame.groupby(groups, sort=False)[value].agg(['mean', 'std', 'count']).reset_index()


def plot_lines(table, series, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, group in table.groupby(series, sort=False):
        group = group.sort_values('epoch')
        ax.errorbar(group.epoch, group['mean'], yerr=group['std'].fillna(0),
                    marker='o', markersize=4, capsize=2, label=name)
    epochs = sorted(table.epoch.unique())
    if len(epochs) == 1:
        ax.set_xticks(epochs)
    ax.set(xlabel='Epoch', ylabel=ylabel, title=title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_accuracy(history, observations, epochs, out):
    # Each actor contributes once per test epoch and once after averaging training folds.
    raw = pd.DataFrame(observations, columns=['fold', 'epoch', 'condition', 'actor', 'accuracy_pct'])
    if raw.duplicated(['fold', 'epoch', 'condition', 'actor']).any():
        raise ValueError('Duplicate per-actor accuracy entries')
    if not raw.accuracy_pct.between(0, 100).all():
        raise ValueError('Invalid accuracy in actor records')
    per_actor = raw.groupby(['epoch', 'condition', 'actor']).accuracy_pct.agg(
        ['mean', 'count']).reset_index().rename(columns={'mean':'accuracy_pct', 'count':'folds'})
    per_actor.to_csv(out / 'accuracy_by_epoch_actor.csv', index=False)
    summary = []
    fig, ax = plt.subplots(figsize=(11, 6))
    for j, name in enumerate(['Train', *CONDITIONS.values()]):
        curve = []
        for epoch in range(1, epochs + 1):
            group = per_actor[(per_actor.epoch == epoch) & (per_actor.condition == name)]
            if group.empty:
                old = history[(history.epoch == epoch) & (history.condition == name)]
                mean, sd, source = old.accuracy_pct.mean(), np.nan, 'aggregate only'
            else:
                if set(group.actor) != set(range(1, 25)):
                    raise ValueError(f'Expected all 24 actors for {name} at epoch {epoch}')
                if not group.folds.eq(5 if name == 'Train' else 1).all():
                    raise ValueError('Expected five training folds and one test fold per actor')
                mean, sd, source = group.accuracy_pct.mean(), group.accuracy_pct.std(ddof=1), 'actors'
            curve.append(dict(epoch=epoch, condition=name, mean=mean, std=sd,
                              count=len(group), source=source))
        summary.extend(curve)
        table = pd.DataFrame(curve)
        x, y, sd = (table[k].to_numpy(dtype=float) for k in ['epoch', 'mean', 'std'])
        offset = (j - 1.5) * .075 if epochs > 1 else 0
        line, = ax.plot(x + offset, y, marker='o', ms=3, label=name)
        valid = np.isfinite(sd)
        if name != 'Train' and valid.any():
            ax.errorbar(x[valid] + offset, y[valid], yerr=sd[valid], fmt='none',
                        color=line.get_color(), capsize=2, lw=1, alpha=.7)
    results = pd.DataFrame(summary)
    results.to_csv(out / 'accuracy_by_epoch.csv', index=False)
    missing = results.loc[(results['count'] == 0) & (results.condition != 'Train'), 'condition'].unique()
    if len(missing):
        note = 'Only aggregate means available for some or all epochs of ' + ', '.join(missing) + '. No SD shown there.'
        print(note)
        fig.text(.5, .015, note, ha='center', fontsize=9)
    ax.set(xlabel='Epoch', ylabel='Accuracy (%)', title='Training and held-out testing · test error bars show SD across 24 actors')
    ax.legend(ncol=4)
    fig.tight_layout(rect=(0, .055 if len(missing) else 0, 1, 1))
    fig.savefig(out / 'accuracy_by_epoch.png', dpi=180)
    plt.close(fig)


def final_plot(final, emotions, epochs, out, prefix='final'):
    from scipy.stats import ttest_rel
    final.to_csv(out / f'{prefix}_accuracy_by_actor.csv', index=False)
    final.groupby(['fold', 'emotion', 'condition'], sort=False).accuracy_pct.mean().reset_index().to_csv(
        out / f'{prefix}_accuracy_by_fold.csv', index=False)
    stats = summarize(final, ['emotion', 'condition'], 'accuracy_pct')
    stats.to_csv(out / f'{prefix}_emotion_accuracy.csv', index=False)
    fig, ax = plt.subplots(figsize=(13, 7))
    x = np.arange(len(emotions))
    centers = {}
    for i, name in enumerate(CONDITIONS.values()):
        data = stats[stats.condition == name].set_index('emotion').loc[emotions]
        centers[name] = x + (i - 1) * .25
        ax.bar(centers[name], data['mean'], .24, yerr=data['std'], capsize=3, label=name)
    tests = []
    for i, emotion in enumerate(emotions):
        wide = final[final.emotion == emotion].pivot(index='actor', columns='condition', values='accuracy_pct')
        if set(wide.index) != set(range(1, 25)) or wide.isna().any().any():
            raise ValueError(f'Incomplete actor pairs for {emotion}')
        family = []
        for a, b in [('AV', 'VO'), ('VO', 'AO'), ('AV', 'AO')]:
            diff = wide[a] - wide[b]
            if diff.nunique() == 1:
                # Constant differences have zero standard error. No estimable t.
                t, p = np.nan, np.nan
            else:
                t, p = ttest_rel(wide[a], wide[b])
            family.append(dict(emotion=emotion, left=a, right=b, n=len(wide), df=len(wide)-1,
                               mean_diff_pp=diff.mean(), t=t, p_raw=p))
        running = 0.
        for rank, row in enumerate(sorted(family, key=lambda r: np.nan_to_num(r['p_raw'], nan=2.))):
            p = row['p_raw']
            if np.isfinite(p):
                running = max(running, min(1., (3-rank)*p))
            row['p_holm'] = running if np.isfinite(p) else np.nan
        height = (wide.mean() + wide.std(ddof=1)).max() + 4
        for row in family:
            p = row['p_holm']
            stars = '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''
            row['stars'] = stars
            if stars:
                l, r = centers[row['left']][i], centers[row['right']][i]
                ax.plot([l,l,r,r], [height-1.5,height,height,height-1.5], color='black', lw=1)
                ax.text((l+r)/2, height, stars, ha='center', va='bottom', fontsize=13)
                height += 8
        tests.extend(family)
    pd.DataFrame(tests).to_csv(out / f'{prefix}_emotion_paired_tests.csv', index=False)
    ax.set_xticks(x)
    ax.set_xticklabels(emotions)
    ax.set(ylabel='Test accuracy (%)', title=f'Epoch {epochs} · mean ± SD across 24 actors')
    ax.set_ylim(top=max(105, ax.get_ylim()[1]+5))
    ax.legend(loc='center left', bbox_to_anchor=(1, .5))
    fig.text(.5, .02, 'Paired two-sided t-tests, Holm correction within emotion     * p < .05     ** p < .01     *** p < .001', ha='center')
    fig.tight_layout(rect=(0, .055, 1, 1))
    fig.savefig(out / f'{prefix}_emotion_accuracy.png', dpi=180)
    plt.close(fig)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--map-key', choices=('signed', 'positive'), default='signed')
    args = parser.parse_args()
    root = args.run_dir
    config = json.loads((root / 'experiment.json').read_text(encoding='utf-8'))
    train_label = 'Train'
    observations = []
    epochs, emotions = config['epochs'], config['emotions']
    out = root / 'analysis' / args.map_key
    out.mkdir(parents=True, exist_ok=True)
    histories, final, pairs = [], [], []
    for fold in range(1, 7):
        folder = root / f'fold_{fold:02d}'
        train = pd.read_csv(folder / 'training.csv').assign(condition=train_label)
        test = pd.read_csv(folder / 'test_by_epoch.csv')
        test['condition'] = test.condition.map(CONDITIONS)
        history = pd.concat([train, test], ignore_index=True)
        coverage = history.groupby(['epoch', 'condition']).size()
        expected = pd.MultiIndex.from_product([range(1, epochs + 1), [train_label, *CONDITIONS.values()]])
        if len(history) != len(expected) or not coverage.reindex(expected).eq(1).all():
            raise ValueError(f'Incomplete or duplicate accuracy records in {folder}')
        histories.append(history.assign(fold=fold, accuracy_pct=100 * history.accuracy))
        trials = pd.read_csv(folder / 'test.csv').set_index('video', verify_integrity=True).sort_index()
        log = folder / 'accuracy_by_actor.csv'
        if log.exists():
            saved = pd.read_csv(log)
            for row in saved.itertuples():
                name = 'Train' if row.condition == 'Train' else CONDITIONS[row.condition]
                observations.append((fold, row.epoch, name, row.actor, 100 * row.accuracy))
        for cond, name in CONDITIONS.items():
            records = pd.read_csv(folder / f'test_{cond}.csv').set_index('video', verify_integrity=True).sort_index()
            if not records.label.equals(trials.label):
                raise ValueError(f'Final test trial mismatch in {folder}, {cond}')
            for (person, label), group in records.groupby(['actor', 'label']):
                final.append((fold, person, emotions[label], name, 100 * group.correct.mean()))
            if not log.exists():
                for person, group in records.groupby('actor'):
                    observations.append((fold, epochs, name, person, 100 * group.correct.mean()))
        for epoch in range(1, epochs + 1):
            maps = (folder if epoch == epochs else folder / f'epoch_{epoch:03d}') / 'explanations'
            if maps.exists():
                if not log.exists() and epoch != epochs:
                    for cond, name in CONDITIONS.items():
                        path = maps / cond / 'single_head_retest.csv'
                        index = pd.read_csv(path).set_index('video', verify_integrity=True).reindex(trials.index)
                        if 'original_prediction' in index:
                            if index.original_prediction.isna().any():
                                raise ValueError(f'Missing original predictions in {path}')
                            hits = index.original_prediction.eq(trials.label)
                            for person, value in hits.groupby(trials.actor).mean().items():
                                observations.append((fold, epoch, name, person, 100 * value))
                pairs.extend(similarity_rows(maps, trials, fold, epoch, args.map_key))

    history = pd.concat(histories, ignore_index=True)
    plot_accuracy(history, observations, epochs, out)
    final = pd.DataFrame(final, columns=['fold', 'actor', 'emotion', 'condition', 'accuracy_pct'])
    stats = final_plot(final, emotions, epochs, out)
    if not pairs:
        print('No heatmaps found. Saved accuracy results in', out)
        return
    pairs = pd.DataFrame(pairs, columns=['fold', 'epoch', 'video', 'label', 'comparison', 'cosine'])
    pairs['emotion'] = pairs.label.map(dict(enumerate(emotions)))
    pairs.to_csv(out / 'similarity_by_trial.csv', index=False)
    folds = summarize(pairs, ['fold', 'epoch', 'emotion', 'comparison'], 'cosine')
    folds.rename(columns={'count': 'valid_trials'}).to_csv(out / 'similarity_by_fold.csv', index=False)
    sims = summarize(folds, ['epoch', 'emotion', 'comparison'], 'mean')
    coverage = folds.groupby(['epoch', 'emotion', 'comparison']).size()
    if not coverage.eq(6).all():
        raise ValueError('Explanation epochs differ across folds. Check for unfinished exports.')
    sims.rename(columns={'count': 'valid_folds'}).to_csv(out / 'similarity_by_epoch.csv', index=False)
    for emotion in emotions:
        plot_lines(sims[sims.emotion == emotion], 'comparison', f'Cosine similarity ({args.map_key} maps)',
                   f'{emotion.capitalize()} · mean ± fold SD', out / f'similarity_{emotion}.png')
    print(stats.to_string(index=False, float_format=lambda v: f'{v:.2f}'))
    print('Measured heatmap epochs:', sorted(pairs.epoch.unique()), '\nResults:', out)


if __name__ == '__main__':
    main()
