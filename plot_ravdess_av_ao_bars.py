"""Compare AV and AO by emotion at one epoch in a six-fold RAVDESS run.

python plot_ravdess_av_ao_bars.py --run-dir RESULTS --epoch 10
Keep plot_ravdess_vo_reference.py, plot_ravdess_emotion_epochs.py and
analyze_ravdess_fusion_av.py alongside this script. Reads saved results only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

import plot_ravdess_vo_reference as vo
from plot_ravdess_emotion_epochs import read_epoch
import matplotlib.pyplot as plt


def contrasts(wide):
    data = wide.reindex(columns=['AV', 'AO']).copy()
    total = data.AV + data.AO
    data['difference'] = (data.AV - data.AO) / total.where(total.abs() > 1e-12)
    return data


def similarities(args, config):
    ref = vo.read_index(args.run_dir, args.reference_epoch, config, 'video_noise')
    bank = vo.reference_bank(ref, args)
    identity = ref.set_index('video')[['fold', 'actor', 'label']].sort_index()
    scores = {}
    for directory in ('both', 'audio_neutral'):
        trials = vo.read_index(args.run_dir, args.epoch, config, directory)
        if not identity.equals(trials.set_index('video')[['fold', 'actor', 'label']].sort_index()):
            raise ValueError(f'Trial identities differ from VO references for {directory}')
        if args.comparison == 'average':
            _, means = vo.average_scores(trials, bank, args)
            values = means.set_index(vo.KEYS).actor_mean
        else:
            values = vo.score(trials, bank, args).groupby(vo.KEYS).cosine.mean()
        scores[vo.CONDITIONS[directory]] = values
    return contrasts(pd.DataFrame(scores))


def paired_tests(table):
    target = table.columns[-1]
    rows = []
    for other in table.columns[:-1]:
        pair = table[[target, other]].dropna()
        delta = pair[target] - pair[other]
        t, p = np.nan, np.nan
        if len(pair) >= 2 and delta.std() > 0:
            t, p = ttest_rel(pair[target], pair[other])
        adj = min(1., 5 * p) if np.isfinite(p) else np.nan
        stars = '***' if adj < .001 else '**' if adj < .01 else '*' if adj < .05 else ''
        rows.append(dict(target=target, other=other, n_pairs=len(pair), df=max(0, len(pair)-1),
                         mean_paired_difference=delta.mean(), t=t, p_raw=p,
                         p_bonferroni=adj, stars=stars))
    return pd.DataFrame(rows)


def plot_bars(data, order, metric, args, out):
    table = data.difference.unstack('emotion').reindex(columns=order)
    summary = table.agg(['mean', 'std', 'sem', 'count']).T
    tests = paired_tests(table)
    data.to_csv(out / f'{metric}_actors.csv')
    summary.to_csv(out / f'{metric}_summary.csv')
    tests.to_csv(out / f'{metric}_paired_tests.csv', index=False)
    x = np.arange(len(order))
    y = summary['mean'].to_numpy(float)
    err = summary['std' if args.error == 'sd' else 'sem'].to_numpy(float)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.bar(x, y, width=.64, color=['#487DA4']*5 + ['#BC542E'], zorder=2)
    ok = np.isfinite(err)
    if ok.any():
        ax.errorbar(x[ok], y[ok], yerr=err[ok], fmt='none', color='#25364A',
                    capsize=4, lw=1.3, zorder=3)
    for i in x[~np.isfinite(y)]:
        ax.annotate('N/A', (i, 0), xytext=(0, -15), textcoords='offset points', ha='center')
    spread = np.nan_to_num(err)
    top = np.nanmax(np.r_[0, y + spread])
    bottom = np.nanmin(np.r_[0, y - spread])
    span = max(top - bottom, .05)
    height = top
    for i in reversed(range(len(tests))):
        stars = tests.at[i, 'stars']
        if not stars:
            continue
        height += .135 * span
        foot = height - .025 * span
        ax.plot([i, i, 5, 5], [foot, height, height, foot], lw=1.1, color='#263343')
        ax.text((i + 5) / 2, height, stars, ha='center', va='bottom', fontsize=14)
    ax.set_ylim(bottom - .10 * span, height + .14 * span)
    ax.axhline(0, color='#516274', lw=.9)
    ax.set_xticks(x)
    ax.set_xticklabels([name.capitalize() for name in order])
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.2)
    for edge in ('top', 'right'):
        ax.spines[edge].set_visible(False)
    title = ('Original test accuracy' if metric == 'accuracy' else
             f'Cosine similarity to correct VO heatmaps at epoch {args.reference_epoch}')
    ax.set_title(f'{title}  ·  Epoch {args.epoch}', pad=14, fontsize=14)
    ax.set_ylabel(f'Normalized {metric} difference  (AV − AO) / (AV + AO)')
    fig.text(.5, .025, f'Mean ± {args.error.upper()} across actors   ·   Paired tests with Bonferroni correction'
             '   ·   * p < .05    ** p < .01    *** p < .001', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, 1))
    fig.savefig(out / f'{metric}_av_ao.png', dpi=220)
    plt.close(fig)
    print(metric, tests.to_string(index=False), sep='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--epoch', required=True, type=int)
    parser.add_argument('--reference-epoch', type=int, help='Correct VO reference (default final epoch)')
    parser.add_argument('--comparison', choices=['average', 'video'], default='average')
    parser.add_argument('--correct-only', choices=['yes', 'no'], default='yes',
                        help='Filter current heatmaps by retest correctness. Accuracy uses all trials.')
    parser.add_argument('--map-key', choices=['signed', 'relu'], default='relu')
    parser.add_argument('--minmax', choices=['yes', 'no'], default='yes')
    parser.add_argument('--error', choices=['sem', 'sd'], default='sem')
    args = parser.parse_args()
    config = json.loads((args.run_dir / 'experiment.json').read_text(encoding='utf-8'))
    last, emotions = config['epochs'], config['emotions']
    if args.reference_epoch is None:
        args.reference_epoch = last
    if not all(1 <= e <= last for e in (args.epoch, args.reference_epoch)):
        parser.error(f'Epoch and reference epoch must be between 1 and {last}')
    target = [e for e in emotions if e.lower() in ('disgust', 'disgusted')]
    if len(target) != 1 or len(set(emotions)) != 6:
        parser.error('Expected six emotions including disgusted')
    order = [e for e in emotions if e not in target] + target
    out = (args.run_dir / 'analysis' / 'av_ao_bars'
           / f'epoch_{args.epoch:03d}_ref_{args.reference_epoch:03d}'
           / f'{args.comparison}_{args.map_key}_minmax_{args.minmax}_correct_{args.correct_only}_{args.error}')
    out.mkdir(parents=True, exist_ok=True)
    original = read_epoch(args.run_dir, args.epoch, last, emotions)
    accuracy = contrasts(original.pivot(index=vo.KEYS, columns='condition', values='accuracy_pct'))
    plot_bars(accuracy, order, 'accuracy', args, out)
    plot_bars(similarities(args, config), order, 'similarity', args, out)
    print('Saved', out)


if __name__ == '__main__':
    main()
