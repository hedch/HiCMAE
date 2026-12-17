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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--map-key', choices=('signed', 'positive'), default='signed')
    args = parser.parse_args()
    root = args.run_dir
    config = json.loads((root / 'experiment.json').read_text(encoding='utf-8'))
    training = config.get('training_conditions', ['both'])
    train_label = 'Train (' + ' + '.join(CONDITIONS[c] for c in training) + ')'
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
        for cond, name in CONDITIONS.items():
            records = pd.read_csv(folder / f'test_{cond}.csv').set_index('video', verify_integrity=True).sort_index()
            if not records.label.equals(trials.label):
                raise ValueError(f'Final test trial mismatch in {folder}, {cond}')
            for label, group in records.groupby('label'):
                final.append((fold, emotions[label], name, 100 * group.correct.mean()))
        for epoch in range(1, epochs + 1):
            maps = (folder if epoch == epochs else folder / f'epoch_{epoch:03d}') / 'explanations'
            if maps.exists() or epoch == epochs:
                pairs.extend(similarity_rows(maps, trials, fold, epoch, args.map_key))

    history = pd.concat(histories, ignore_index=True)
    curves = summarize(history, ['epoch', 'condition'], 'accuracy_pct')
    curves.to_csv(out / 'accuracy_by_epoch.csv', index=False)
    plot_lines(curves, 'condition', 'Accuracy (%)', 'Training and held-out testing · mean ± fold SD',
               out / 'accuracy_by_epoch.png')
    final = pd.DataFrame(final, columns=['fold', 'emotion', 'condition', 'accuracy_pct'])
    final.to_csv(out / 'final_accuracy_by_fold.csv', index=False)
    stats = summarize(final, ['emotion', 'condition'], 'accuracy_pct')
    if len(stats) != len(emotions) * 3 or not stats['count'].eq(6).all():
        raise ValueError('Missing fold or emotion in final accuracy.')
    stats.to_csv(out / 'final_emotion_accuracy.csv', index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(emotions))
    for i, name in enumerate(CONDITIONS.values()):
        subset = stats[stats.condition == name].set_index('emotion').loc[emotions]
        ax.bar(x + (i - 1) * .25, subset['mean'], .25, yerr=subset['std'], capsize=3, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(emotions)
    ax.set(ylabel='Test accuracy (%)', title=f'Final epoch {epochs} · mean ± fold SD')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'final_emotion_accuracy.png', dpi=180)
    plt.close(fig)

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
