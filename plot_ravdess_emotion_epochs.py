"""Plot original-model test accuracy for selected actor-independent fusion epochs.

Example: python plot_ravdess_emotion_epochs.py --run-dir results/run01 --epochs 1 10 30 50
Keep analyze_ravdess_fusion_av.py alongside this script. No GPU or heatmap arrays needed.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from analyze_ravdess_fusion_av import CONDITIONS, final_plot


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
    if errors:
        parser.exit(1, '\n'.join(errors) + '\n')


if __name__ == '__main__':
    main()
