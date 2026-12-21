"""Plot original-model test accuracy for selected actor-independent fusion epochs.

Example: python plot_ravdess_emotion_epochs.py --run-dir results/run01 --epochs 1 10 30 50
Also plot Train, AV, VO and AO from epoch 1 through the largest selected epoch.
Keep analyze_ravdess_fusion_av.py alongside this script. No GPU or heatmap arrays needed.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from analyze_ravdess_fusion_av import CONDITIONS, final_plot, plot_accuracy


def read_epoch(root, epoch, last, emotions):
    rows = []
    seen = set()
    for fold in range(1, 7):
        folder = root / f'fold_{fold:02d}'
        trials = pd.read_csv(folder / 'test.csv').set_index('video', verify_integrity=True)
        actors = set(trials.actor)
        if len(actors) != 4 or seen.intersection(actors):
            raise ValueError(f'{folder} requires four held-out actors unique to this fold')
        seen.update(actors)
        grid = pd.MultiIndex.from_product([sorted(actors), range(len(emotions))])
        if not trials.groupby(['actor', 'label']).size().reindex(grid).eq(8).all() or len(trials) != 8 * len(grid):
            raise ValueError(f'Expected eight test trials per actor and emotion in {folder}')
        for cond, name in CONDITIONS.items():
            path = folder / f'test_{cond}.csv'
            use_final = epoch == last and path.is_file()
            if not use_final:
                base = folder if epoch == last else folder / f'epoch_{epoch:03d}'
                path = base / 'explanations' / cond / 'single_head_retest.csv'
            if not path.is_file():
                raise FileNotFoundError(f'Missing {path}. Earlier epochs require per-trial '
                                        'predictions saved with --explain-each-epoch.')
            records = pd.read_csv(path).set_index('video', verify_integrity=True)
            if len(records) != len(trials) or not records.index.isin(trials.index).all():
                raise ValueError(f'Trial mismatch in {path}')
            records = records.reindex(trials.index)
            if not records.label.equals(trials.label):
                raise ValueError(f'Label mismatch in {path}')
            if use_final:
                hits = records.correct
                if not hits.isin([0, 1]).all():
                    raise ValueError(f'Invalid correctness in {path}')
            else:
                # The retest "correct" column belongs to the modified single-head model.
                if 'original_prediction' not in records or not records.original_prediction.isin(range(len(emotions))).all():
                    raise ValueError(f'Missing or invalid original_prediction in {path}')
                hits = records.original_prediction.eq(trials.label)
            for (actor, label), acc in hits.groupby([trials.actor, trials.label]).mean().items():
                rows.append((fold, actor, emotions[label], name, 100 * acc))
    if seen != set(range(1, 25)):
        raise ValueError('Expected 24 distinct RAVDESS actors')
    return pd.DataFrame(rows, columns=['fold', 'actor', 'emotion', 'condition', 'accuracy_pct'])


def accuracy_curve(root, end, last, emotions, out):
    """Use every epoch through end, independent of the selected emotion panels."""
    histories, observations = [], []
    expected = pd.MultiIndex.from_product([range(1, end + 1), ['Train', *CONDITIONS.values()]])
    for fold in range(1, 7):
        folder = root / f'fold_{fold:02d}'
        train = pd.read_csv(folder / 'training.csv').assign(condition='Train')
        test = pd.read_csv(folder / 'test_by_epoch.csv')
        test['condition'] = test.condition.map(CONDITIONS)
        history = pd.concat([train, test], ignore_index=True)
        history = history.loc[history.epoch.between(1, end)]
        counts = history.groupby(['epoch', 'condition']).size()
        if (len(history) != len(expected) or not counts.reindex(expected).eq(1).all()
                or not history.accuracy.between(0, 1).all()):
            raise ValueError(f'Incomplete or invalid accuracy records through epoch {end} in {folder}')
        histories.append(history.assign(fold=fold, accuracy_pct=100 * history.accuracy))
        log = folder / 'accuracy_by_actor.csv'
        if log.is_file():
            saved = pd.read_csv(log)
            for row in saved.loc[saved.epoch.between(1, end)].itertuples():
                name = 'Train' if row.condition == 'Train' else CONDITIONS[row.condition]
                observations.append((fold, row.epoch, name, row.actor, 100 * row.accuracy))

    # Older runs may only have original per-trial predictions and fold means.
    logged = {epoch for _, epoch, name, _, _ in observations if name != 'Train'}
    for epoch in range(1, end + 1):
        if epoch in logged:
            continue
        try:
            trials = read_epoch(root, epoch, last, emotions)
        except FileNotFoundError:
            continue  # plot_accuracy uses the fold mean without inventing actor SDs.
        for (fold, name, actor), value in trials.groupby(['fold', 'condition', 'actor']).accuracy_pct.mean().items():
            observations.append((fold, epoch, name, actor, value))

    folder = out / f'through_{end:03d}'
    folder.mkdir(parents=True, exist_ok=True)
    plot_accuracy(pd.concat(histories, ignore_index=True), observations, end, folder)
    print('Saved', folder / 'accuracy_by_epoch.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--epochs', '--epoch', required=True, nargs='+', type=int)
    args = parser.parse_args()
    config = json.loads((args.run_dir / 'experiment.json').read_text(encoding='utf-8'))
    last, emotions = config['epochs'], config['emotions']
    if any(e < 1 or e > last for e in args.epochs):
        parser.error(f'Epoch numbers must be between 1 and {last}')
    out = args.run_dir / 'analysis' / 'emotion_by_epoch'
    out.mkdir(parents=True, exist_ok=True)
    errors = []
    for epoch in dict.fromkeys(args.epochs):
        try:
            data = read_epoch(args.run_dir, epoch, last, emotions)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            errors.append(f'Epoch {epoch}: {exc}')
            continue
        prefix = f'epoch_{epoch:03d}'
        final_plot(data, emotions, epoch, out, prefix=prefix)
        print('Saved', out / f'{prefix}_emotion_accuracy.png')
    try:
        accuracy_curve(args.run_dir, max(args.epochs), last, emotions, out)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        errors.append(f'Accuracy curve: {exc}')
    if errors:
        parser.exit(1, '\n'.join(errors) + '\n')


if __name__ == '__main__':
    main()
