"""Export 160 x 160 RGB overlays grouped by single-head retest correctness."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from run_ravdess_indicator_mlp import TEST_CONDITIONS, make_loaders


# Pixel centers 0..159 put the 16-pixel patch centers at 7.5, 23.5, ..., 151.5.
axis = (np.arange(160, dtype=float) - 7.5) / 16
GRID = np.asarray(np.meshgrid(axis, axis, indexing='ij'))


def overlay_frames(frames, signed, map_key='positive'):
    if frames.shape != (16, 160, 160, 3) or signed.shape != (8, 10, 10):
        raise ValueError(f'Unexpected frame or heatmap shape: {frames.shape}, {signed.shape}')
    if not np.isfinite(signed).all():
        raise ValueError('Nonfinite heatmap values')
    values = signed.astype(float)
    if map_key == 'positive':
        values = np.maximum(values, 0)
    peak = np.abs(values).max()
    if peak > 0:
        values /= peak
    if map_key == 'signed':
        values = (values + 1) / 2  # Zero is white on the signed blue-white-red scale.
    for step, patch in enumerate(values):
        # Cubic spline through patch centers. Bound interpolation overshoot.
        strength = np.clip(map_coordinates(patch, GRID, order=3, mode='nearest'), 0, 1)
        # Blue through white to red.
        rgb = np.stack([2 * strength, 1 - np.abs(2 * strength - 1),
                        2 * (1 - strength)], axis=-1).clip(0, 1)
        # Each tubelet jointly encodes two sampled frames. Display its first frame.
        frame = frames[2 * step]
        yield np.rint(255 * (0.5 * frame + 0.5 * rgb)).clip(0, 255).astype(np.uint8)


def export_condition(source, destination, fold_name, condition, config):
    with (source / 'single_head_retest.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f'Empty trial index in {source}')
    for row in rows:
        row['noise_seed'] = int(row['noise_seed'])
        row['label'] = int(row['label'])
        row['condition'] = condition
        # In single_head_retest.csv, prediction belongs to the single-head model.
        # original_prediction is from the unmodified model and is never used here.
        prediction = int(row['prediction'])
        row['retest_group'] = 'correct' if prediction == row['label'] else 'incorrect'
    dataset = make_loaders({'test': rows}, config)['test_' + condition].dataset
    folders = {group: destination / group / fold_name / condition
               for group in ('correct', 'incorrect')}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows):
        path = source / row['heatmap']
        with np.load(path, allow_pickle=False) as maps:
            signed = maps['signed']
        video = dataset[index][0]
        # Undo ImageNet normalization after the original crop and resize.
        frames = video.permute(1, 2, 3, 0).numpy()
        frames = np.clip(frames * [.229, .224, .225] + [.485, .456, .406], 0, 1)
        folder = folders[row['retest_group']] / path.stem
        folder.mkdir(parents=True, exist_ok=True)
        for number, image in enumerate(overlay_frames(frames, signed, config.map_key), start=1):
            Image.fromarray(image).save(folder / f'heatmap_{number:02d}_frame_{2 * number - 1:02d}.png')
    n_correct = sum(row['retest_group'] == 'correct' for row in rows)
    print(f'{destination} {fold_name} {condition}: {n_correct} correct, '
          f'{len(rows) - n_correct} incorrect (single-head retest)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', '--result-folder', type=Path, required=True)
    parser.add_argument('--epoch', '--epochs', nargs='+', type=int, required=True)
    parser.add_argument('--map-key', choices=('signed', 'positive'), default='positive',
                        help='Use signed values or apply ReLU during analysis (default: positive).')
    parser.add_argument('--heatmap-source', choices=('original', 'spatial-mean'), default='original',
                        help='Select explanation method within the original training run folder.')
    args = parser.parse_args()
    root = args.run_dir
    config = argparse.Namespace(**json.loads((root / 'experiment.json').read_text(encoding='utf-8')))
    config.device = 'cpu'
    config.map_key = args.map_key
    if args.heatmap_source == 'spatial-mean':
        root /= 'retest_spatial_mean'
    jobs = []
    for epoch in sorted(set(args.epoch)):
        if not 1 <= epoch <= config.epochs:
            parser.error(f'Epoch must be between 1 and {config.epochs}.')
        output = root / 'overlays' / 'one_per_tubelet' / f'epoch_{epoch:03d}'
        if args.map_key == 'signed':
            output /= 'signed'
        for fold in range(1, 7):
            base = root / f'fold_{fold:02d}'
            parent = base if epoch == config.epochs else base / f'epoch_{epoch:03d}'
            for condition in TEST_CONDITIONS:
                source = parent / 'explanations' / condition
                if not (source / 'single_head_retest.csv').is_file():
                    parser.error(f'Missing {args.heatmap_source} explanations in {source}.')
                jobs.append((source, output, base.name, condition))
    for source, destination, fold_name, condition in jobs:
        export_condition(source, destination, fold_name, condition, config)


if __name__ == '__main__':
    main()
