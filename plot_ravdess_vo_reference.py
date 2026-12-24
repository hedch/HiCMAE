"""Plot trial heatmap similarity to correct VO retests at a fixed epoch.

Example: python plot_ravdess_vo_reference.py --run-dir RESULTS --reference-epoch 50 --end-epoch 30 --regression-epochs 5 10 20
    --map-key relu --minmax yes --correct-only no

Only saved original-source heatmaps and single_head_retest.csv files are needed.
--comparison video matches the exact recording and averages trial cosines.
--comparison average compares the mean current heatmap to the mean correct VO
heatmap within each actor and emotion, allowing different sets of recordings.
Only the current trials are filtered by --correct-only. Both modes weight actors equally.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.stats import chi2, linregress

EMOTION_COLORS = ['#0072B2', '#D55E00', '#009E73', '#9A4D96', '#E69F00', '#344054']
CONDITIONS = {'both': 'AV', 'video_noise': 'VO', 'audio_neutral': 'AO'}
COLORS = {'AV': '#D55E00', 'VO': '#009E73', 'AO': '#0072B2'}
KEYS = ['actor', 'emotion']


def trial_vector(signed, map_key, minmax):
    if signed.shape != (8, 10, 10) or not np.isfinite(signed).all():
        raise ValueError('Expected eight finite 10 x 10 heatmaps')
    frames = signed.astype(np.float64).reshape(8, 100)
    if map_key == 'relu':
        frames = np.maximum(frames, 0)
    if minmax:
        frames -= frames.min(axis=1, keepdims=True)
        span = frames.max(axis=1, keepdims=True)
        frames = np.divide(frames, span, out=np.zeros_like(frames), where=span > 0)
    mean = frames.mean(axis=0)
    norm = np.linalg.norm(mean)
    return mean if norm > 0 else None


def index_path(root, epoch, last, fold, directory):
    folder = root / f'fold_{fold:02d}'
    if epoch != last:
        folder /= f'epoch_{epoch:03d}'
    return folder / 'explanations' / directory / 'single_head_retest.csv'


def read_index(root, epoch, config, directory):
    parts = []
    for fold in range(1, 7):
        path = index_path(root, epoch, config['epochs'], fold, directory)
        df = pd.read_csv(path, usecols=['actor', 'label', 'video', 'prediction', 'heatmap'])
        if df.isna().any().any():
            raise ValueError(f'Incomplete metadata in {path}')
        df['path'] = [path.parent / name for name in df.heatmap]
        df['fold'] = fold
        parts.append(df)
    data = pd.concat(parts, ignore_index=True)
    emotions = config['emotions']
    expected = pd.MultiIndex.from_product([range(1, 25), range(len(emotions))])
    counts = data.groupby(['actor', 'label']).size()
    if (len(data) != 8 * len(expected) or not counts.reindex(expected).eq(8).all()
            or data.video.duplicated().any() or not data.prediction.isin(range(len(emotions))).all()):
        raise ValueError(f'Invalid or incomplete trials for {directory}, epoch {epoch}')
    data['emotion'] = data.label.map(dict(enumerate(emotions)))
    data['retest_correct'] = data.prediction.eq(data.label)
    data['epoch'] = epoch
    data['condition'] = CONDITIONS[directory]
    return data


def vector(row, args):
    with np.load(row.path, allow_pickle=False) as archive:
        return trial_vector(archive['signed'], args.map_key, args.minmax == 'yes')


def reference_bank(index, args):
    bank = {}
    for key, group in index.groupby(KEYS):
        refs = {}
        for row in group[group.retest_correct].itertuples():
            v = vector(row, args)
            if v is not None:
                refs[row.video] = v
        bank[key] = refs
    return bank


def cosine(x, y):
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if nx == 0 or ny == 0:
        return np.nan
    return 1.0 if np.array_equal(x, y) else float(np.clip((x / nx) @ (y / ny), -1, 1))


def average_scores(data, bank, args):
    # Average preprocessed maps before the cosine calculation, with no trial L2 scaling.
    details = data.drop(columns='path').copy()
    details['reference_epoch'] = args.reference_epoch
    details['reference_count'] = 0
    details['excluded_reason'] = ''
    details['included_in_mean'] = False
    rows = []
    for (actor, emotion), group in data.groupby(KEYS):
        refs = bank[actor, emotion]
        details.loc[group.index, 'reference_count'] = len(refs)
        selected = group
        if args.correct_only == 'yes':
            selected = group[group.retest_correct]
            details.loc[group.index[~group.retest_correct], 'excluded_reason'] = 'incorrect_query'
        maps = []
        score = np.nan
        reason = ''
        if not refs:
            details.loc[selected.index, 'excluded_reason'] = 'no_eligible_reference'
            reason = 'no_eligible_reference'
        else:
            for trial in selected.itertuples():
                v = vector(trial, args)
                if v is None:
                    details.at[trial.Index, 'excluded_reason'] = 'zero_norm_query'
                else:
                    maps.append(v)
                    details.at[trial.Index, 'included_in_mean'] = True
            if maps:
                score = cosine(np.mean(maps, axis=0), np.mean(list(refs.values()), axis=0))
                if not np.isfinite(score):
                    reason = 'zero_norm_mean'
            else:
                reason = 'no_eligible_query'
        rows.append(dict(epoch=group.epoch.iloc[0], condition=group.condition.iloc[0],
                         actor=actor, emotion=emotion, actor_mean=score, valid_trials=len(maps),
                         reference_count=len(refs), excluded_reason=reason))
    return details, pd.DataFrame(rows)


def score(data, bank, args):
    scores, sizes, reasons = [], [], []
    for row in data.itertuples():
        reference = bank[row.actor, row.emotion].get(row.video)
        sizes.append(int(reference is not None))
        value, reason = np.nan, ''
        if args.correct_only == 'yes' and not row.retest_correct:
            reason = 'incorrect_query'
        elif reference is None:
            reason = 'no_eligible_reference'
        else:
            v = vector(row, args)
            if v is None:
                reason = 'zero_norm_query'
            else:
                value = cosine(v, reference)
        scores.append(value)
        reasons.append(reason)
    result = data.drop(columns='path').copy()
    result['reference_epoch'] = args.reference_epoch
    result['reference_count'] = sizes
    result['cosine'] = scores
    result['excluded_reason'] = reasons
    return result


def epoch_axis(ax, last):
    ticks = np.unique(np.rint(np.linspace(1, last, min(last, 9))).astype(int))
    ax.set_xticks(ticks)
    ax.set_xlim(.5, last + .5)


def plot(summary, emotions, args, out):
    for emotion in emotions:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        if args.reference_epoch <= args.end_epoch:
            ax.axvline(args.reference_epoch, color='0.55', ls='--', lw=1)
        for j, (name, color) in enumerate(COLORS.items()):
            g = summary[(summary.emotion == emotion) & (summary.condition == name)].sort_values('epoch')
            x, y, err = (g[k].to_numpy(dtype=float) for k in ['epoch', 'mean', args.error])
            ax.plot(x, y, color=color, label=name, marker='o', ms=3, lw=1.6)
            ok = np.isfinite(err)
            if ok.any():
                ax.errorbar(x[ok] + (j-1)*.075, y[ok], yerr=err[ok], fmt='none',
                            capsize=2, lw=.9, alpha=.7, color=color)
        ax.set(xlabel='Epoch', ylabel='Mean cosine similarity',
               title=f'{emotion.capitalize()} · Correct VO reference at epoch {args.reference_epoch}')
        ax.set_yticks(np.linspace(0, 1.5, 16))
        ax.set_ylim(0, 1.5)
        epoch_axis(ax, args.end_epoch)
        ax.legend(ncol=3)
        ax.grid(axis='y', alpha=.2)
        query = 'Correct retests only' if args.correct_only == 'yes' else 'All retests'
        note = ('Matched by actor, emotion and recording' if args.comparison == 'video'
                else 'Cosine of mean maps per actor and emotion')
        fig.text(.5, .02, f'{query}  ·  Mean ± {args.error.upper()} across contributing actors  ·  {note}',
                 ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .05, 1, 1))
        fig.savefig(out / f'{emotion}.png', dpi=180)
        plt.close(fig)


def actor_differences(actor, other='AO'):
    """Normalize within actor before computing the group mean and error bars."""
    pairs = actor.pivot(index=['epoch', 'emotion', 'actor'], columns='condition',
                        values='actor_mean').reindex(columns=['AV', other]).reset_index()
    total = pairs.AV + pairs[other]
    pairs['difference'] = (pairs.AV - pairs[other]) / total.where(total.abs() > 1e-12)
    return pairs


def plot_av_ao_difference(actor, emotions, last, args, out):
    pairs = actor_differences(actor)
    pairs.to_csv(out / 'av_ao_difference_by_actor.csv', index=False)
    grid = pd.MultiIndex.from_product([range(1, last + 1), emotions], names=['epoch', 'emotion'])
    stats = pairs.groupby(['epoch', 'emotion']).difference.agg(
        mean='mean', sd='std', sem='sem', n_actors='count').reindex(grid).reset_index()
    stats['n_actors'] = stats.n_actors.fillna(0).astype(int)
    stats.to_csv(out / 'av_ao_difference_by_epoch.csv', index=False)

    colors = EMOTION_COLORS
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axhline(0, color='0.4', ls='--', lw=1)
    for j, emotion in enumerate(emotions):
        g = stats[stats.emotion == emotion]
        x, y, err = (g[k].to_numpy(dtype=float) for k in ['epoch', 'mean', args.error])
        color = colors[j % len(colors)]
        ax.plot(x, y, label=emotion.capitalize(), color=color, marker='o', ms=3, lw=1.7)
        ok = np.isfinite(err)
        if ok.any():
            ax.errorbar(x[ok] + (j - 2.5) * .06, y[ok], yerr=err[ok], fmt='none',
                        color=color, alpha=.5, capsize=1.6, lw=.8)
    ax.set(xlabel='Epoch', ylabel='(S_AV − S_AO) / (S_AV + S_AO)',
           title=f'Normalized AV − AO similarity difference · Correct VO reference at epoch {args.reference_epoch}')
    ax.grid(axis='y', alpha=.2)
    epoch_axis(ax, last)
    ax.legend(title='Emotion', loc='center left', bbox_to_anchor=(1, .5), frameon=False)
    fig.text(.5, .02, f'Mean ± {args.error.upper()} across actors with valid AV and AO scores',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(out / 'av_ao_normalized_difference.png', dpi=180)
    plt.close(fig)


def mixed_ml(y, design, kernels):
    """Gaussian ML with independent random terms. Profile out beta and residual variance.

    Covariance = residual variance * (I + sum(ratio_j * Z_j Z_j.T)).
    Each nonnegative ratio is a random-effect variance / residual variance.
    Fixed-effect comparisons require ML, not REML.
    """
    n = len(y)
    if n <= design.shape[1] or np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError('insufficient independent observations')
    block = np.column_stack((y, design))

    def profile(theta, details=False):
        cov = np.eye(n)
        for ratio, kernel in zip(np.expm1(theta), kernels):
            cov += ratio * kernel
        lower = cholesky(cov, lower=True, check_finite=False)
        white = solve_triangular(lower, block, lower=True, check_finite=False)
        target, x = white[:, 0], white[:, 1:]
        beta = np.linalg.lstsq(x, target, rcond=None)[0]
        residual = target - x @ beta
        scale = residual @ residual / n
        if scale <= np.finfo(float).eps * np.var(y):
            raise ValueError('insufficient residual variation')
        # Minus twice log likelihood, omitting constants common to both models.
        dev = n * np.log(scale) + 2 * np.log(np.diag(lower)).sum()
        return (dev, beta, scale * np.expm1(theta)) if details else dev

    fits = [minimize(profile, np.full(len(kernels), start), method='L-BFGS-B',
                     bounds=[(0, 18)] * len(kernels)) for start in (0., 1.)]
    usable = [fit for fit in fits if fit.success and np.isfinite(fit.fun) and max(fit.x) < 18]
    if not usable:
        raise ValueError('variance estimates did not converge')
    return profile(min(usable, key=lambda fit: fit.fun).x, details=True)


def plot_combined_av_vo(data, emotions, epoch, ref, prefix, out):
    """Use the same valid actor-emotion points as regression column three."""
    frame = data[['actor', 'emotion', 'similarity_AV_VO', 'accuracy_AV_VO_selected']].copy()
    frame.columns = ['actor', 'emotion', 'x', 'y']
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    x, y = frame.x.to_numpy(float), frame.y.to_numpy(float)
    names = [e for e in emotions if e in set(frame.emotion)]
    row = dict(epoch=epoch, reference_epoch=ref, n=len(x), actors=frame.actor.nunique(),
               emotions=len(names), slope=np.nan, overall_p=np.nan, interaction_p=np.nan,
               overall_df=1, interaction_df=max(0, len(names)-1))
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = EMOTION_COLORS
    for name, color in zip(emotions, colors):
        g = frame[frame.emotion == name]
        ax.scatter(g.x, g.y, s=37, color=color, alpha=.72, edgecolor='white',
                   linewidth=.5, label=f'{name.capitalize()} (n={len(g)})')

    if len(names) == len(emotions) and len(x) and np.ptp(x) > 1e-12 and np.ptp(y) > 1e-12:
        center, spread = x.mean(), x.std()
        z = (x - center) / spread
        a = pd.get_dummies(frame.actor).to_numpy(float)
        e = pd.get_dummies(frame.emotion).reindex(columns=names).to_numpy(float)
        slopes = e * z[:, None]
        one = np.ones((len(x), 1))
        actor = a @ a.T
        # Overall: crossed actor and emotion intercepts, independent emotion
        # slopes on centered similarity. Retain all random terms under H0.
        # Interaction: estimate the six named slopes as fixed effects, with
        # separate emotion intercepts and a shared random intercept per actor.
        tests = [
            ('overall', one, np.column_stack((one, z)), [actor, e @ e.T, slopes @ slopes.T]),
            ('interaction', np.column_stack((e, z)), np.column_stack((e, slopes)), [actor])]
        for test, null, full, kernels in tests:
            try:
                dev0, _, _ = mixed_ml(y, null, kernels)
                dev1, beta, variances = mixed_ml(y, full, kernels)
                if dev1 > dev0 + 1e-5:
                    raise ValueError('inconsistent likelihoods')
                stat = max(0., dev0 - dev1)
                row[test + '_lr'] = stat
                row[test + '_p'] = chi2.sf(stat, full.shape[1] - null.shape[1])
                row[test + '_status'] = 'boundary variance' if min(variances) == 0 else 'ok'
                if test == 'overall':
                    row['slope'] = beta[1] / spread
                    row['intercept'] = beta[0] - center * row['slope']
                    xx = np.array([x.min(), x.max()])
                    ax.plot(xx, row['intercept'] + row['slope'] * xx, color='black',
                            ls='--', lw=2.4, label='Overall')
                else:
                    for i, (name, color) in enumerate(zip(names, colors)):
                        values = x[e[:, i] == 1]
                        xx = np.array([values.min(), values.max()])
                        row[name + '_slope'] = beta[len(names)+i] / spread
                        ax.plot(xx, beta[i] + row[name + '_slope'] * (xx - center),
                                color=color, lw=1.8)
            except (ValueError, np.linalg.LinAlgError) as exc:
                row[test + '_status'] = str(exc)
    else:
        row['overall_status'] = row['interaction_status'] = 'missing emotion or constant data'

    def ptext(value):
        return f'{value:.3g}' if np.isfinite(value) else 'unavailable'

    for test in ('overall', 'interaction'):
        if row[test + '_status'] != 'ok':
            print(f"Epoch {epoch} {test} model: {row[test + '_status']}")
    ax.set(xlabel='Normalized AV − VO heatmap similarity difference',
           ylabel='Normalized AV − VO accuracy difference')
    ax.set_title(f"Overall slope p = {ptext(row['overall_p'])}      "
                 f"Similarity × emotion p = {ptext(row['interaction_p'])}", pad=12)
    fig.suptitle(f'AV − VO across emotions · Epoch {epoch} · VO reference {ref}', fontsize=16)
    ax.axhline(0, color='.6', lw=.8, ls=':')
    ax.grid(alpha=.17)
    ax.set_axisbelow(True)
    ax.legend(loc='center left', bbox_to_anchor=(1, .5), frameon=False)
    fig.text(.5, .025, f"{len(x)} actor–emotion observations from {row['actors']} actors"
             "  ·  Unadjusted likelihood-ratio tests", ha='center')
    fig.tight_layout(rect=(0, .055, 1, .98))
    fig.savefig(out / f'{prefix}_av_vo_mixed.png', dpi=180)
    plt.close(fig)
    pd.DataFrame([row]).to_csv(out / f'{prefix}_av_vo_mixed.csv', index=False)


def plot_emotion_av_vo(x, y, row, color, folder):
    """Export column three with its existing fit and independent axis limits."""
    fig, ax = plt.subplots(figsize=(6.2, 5))
    ax.scatter(x, y, color=color, s=55, alpha=.8, edgecolors='white',
               linewidths=.6, label=row['emotion'].capitalize())
    note = 'R² = N/A     p = N/A'
    if np.isfinite(row['slope']):
        xx = np.array([x.min(), x.max()])
        ax.plot(xx, row['intercept'] + row['slope'] * xx, color=color, lw=2)
        note = f"R² = {row['r_squared']:.3f}     p = {row['p_raw']:.3g}"
    ax.set_title(note, fontsize=14, pad=12)
    ax.set(xlabel='Normalized AV − VO heatmap similarity difference',
           ylabel='Normalized AV − VO accuracy difference')
    ax.margins(x=.09, y=.12)
    ax.set_axisbelow(True)
    ax.grid(alpha=.18)
    ax.legend(loc='best', frameon=False)
    fig.tight_layout()
    fig.savefig(folder / f"{row['emotion']}.png", dpi=240)
    plt.close(fig)


def plot_regressions(pairs, trials, emotions, args, out, epoch):
    """Fit accuracy changes in columns 1–2 and selected-epoch condition contrasts in 3–4."""
    ref = args.reference_epoch
    data = pairs.copy()
    data['reference_epoch'] = ref
    # Compute accuracy from all eight retests before applying heatmap eligibility.
    for name, number in [('end', epoch), ('ref', ref)]:
        accuracy = (trials.loc[trials.epoch == number].groupby([*KEYS, 'condition'])
                    .retest_correct.mean().unstack('condition').reindex(columns=['AV', 'VO', 'AO'])
                    .mul(100).add_suffix('_' + name + '_pct'))
        data = data.join(accuracy, on=KEYS)
    labels = {}
    for c in ('AV', 'VO', 'AO'):
        data[c + '_change'] = data[c + '_ref_pct'] - data[c + '_end_pct']
        labels[c + '_change'] = f'{c} accuracy change (pp)'
    columns = [('AV', 'AV_change', 'AV cosine similarity', COLORS['AV']),
               ('VO', 'VO_change', 'VO cosine similarity', COLORS['VO'])]
    # The reference contributes to similarity but never to the accuracy contrasts.
    for other, color in [('VO', '#754598'), ('AO', COLORS['AO'])]:
        xkey = f'similarity_AV_{other}'
        total = data.AV + data[other]
        data[xkey] = (data.AV - data[other]) / total.where(total.abs() > 1e-12)
        response = f'accuracy_AV_{other}_selected'
        av, single = data.AV_end_pct, data[other + '_end_pct']
        data[response] = (av - single) / (av + single).where((av + single) > 0)
        labels[response] = f'Normalized AV − {other} accuracy gap'
        columns.append((xkey, response, f'Normalized AV − {other} similarity', color))
    prefix = f'regression_epoch_{epoch:03d}_ref_{ref:03d}_condition_gaps'
    data.to_csv(out / f'{prefix}_actors.csv', index=False)
    separate = out / f'{prefix}_av_vo_by_emotion'
    separate.mkdir(exist_ok=True)
    fig, axes = plt.subplots(len(emotions), len(columns), figsize=(20, 3.7 * len(emotions) + 1.4),
                             squeeze=False, sharex='col')
    results = []
    for i, emotion in enumerate(emotions):
        group = data[data.emotion == emotion]
        for j, (predictor, response, title, color) in enumerate(columns):
            ax = axes[i, j]
            x, y = group[[predictor, response]].dropna().to_numpy(dtype=float).T
            ax.scatter(x, y, color=color, alpha=.7, s=35, edgecolors='white', linewidths=.5)
            row = dict(epoch=epoch, reference_epoch=ref, emotion=emotion, predictor=predictor, response=response,
                       n=len(x), slope=np.nan, intercept=np.nan, r_squared=np.nan,
                       p_raw=np.nan)
            note = f'n = {len(x)}   ·   Regression unavailable'
            if predictor == 'VO' and len(x) and np.ptp(x) <= 1e-12:
                note = f'n = {len(x)}   ·   Constant VO similarity, p undefined'
            elif len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
                fit = linregress(x, y)
                row.update(slope=fit.slope, intercept=fit.intercept, r_squared=fit.rvalue**2,
                           p_raw=fit.pvalue)
                xx = np.array([x.min(), x.max()])
                ax.plot(xx, fit.intercept + fit.slope * xx, color=color, lw=2)
                note = (f'n = {len(x)}   R² = {fit.rvalue**2:.2f}   '
                        f'p = {fit.pvalue:.3g}')
            if predictor == 'similarity_AV_VO':
                plot_emotion_av_vo(x, y, row, EMOTION_COLORS[i], separate)
            results.append(row)
            ax.set_title(note, fontsize=10, pad=7)
            if i == 0:
                ax.text(.5, 1.23, title, transform=ax.transAxes, ha='center',
                        fontsize=13, weight='bold', color=color)
            if j == 0:
                ax.text(-.27, .5, emotion.capitalize(), transform=ax.transAxes,
                        rotation=90, ha='center', va='center', weight='bold', fontsize=13)
            ax.set_ylabel(labels[response])
            ax.axhline(0, ls=':', color='.5', lw=1)
            ax.margins(y=.12)
            ax.tick_params(labelbottom=True)
            ax.grid(alpha=.18)
            ax.set_axisbelow(True)
    fig.suptitle(f'Epoch {epoch} heatmap similarity and accuracy by actor',
                 fontsize=18, y=.99)
    fig.text(.5, .962, f'VO reference at epoch {ref} · Columns 1–2: accuracy change ({ref} minus {epoch}) · Columns 3–4: normalized accuracy gaps at epoch {epoch} · '
             f'Two-sided slope tests · Unadjusted p-values', ha='center')
    fig.subplots_adjust(top=.905, bottom=.035, left=.10, right=.98, hspace=.48, wspace=.29)
    fig.savefig(out / f'{prefix}.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(results).to_csv(out / f'{prefix}_stats.csv', index=False)
    plot_combined_av_vo(data, emotions, epoch, ref, prefix, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', '--result-folder', type=Path, required=True)
    parser.add_argument('--reference-epoch', type=int, required=True,
                        help='Epoch for correct VO reference maps and reference accuracy.')
    parser.add_argument('--end-epoch', type=int,
                        help='Last epoch of the curves (default: final training epoch).')
    parser.add_argument('--regression-epochs', type=int, nargs='+', metavar='EPOCH',
                        help='One or more epochs for separate regressions against the fixed VO '
                             'reference. Defaults to --end-epoch. May exceed the curve cutoff.')
    parser.add_argument('--map-key', choices=('signed', 'relu'), default='relu')
    parser.add_argument('--minmax', choices=('yes', 'no'), default='yes',
                        help='Scale each frame independently before averaging.')
    parser.add_argument('--correct-only', choices=('yes', 'no'), default='no',
                        help='Filter query trials only. References always require correct VO retests.')
    parser.add_argument('--comparison', choices=('video', 'average'), default='video',
                        help='Match recordings or compare mean maps per actor and emotion.')
    parser.add_argument('--error', choices=('sd', 'sem'), default='sd')
    parser.add_argument('--difference-outcome', choices=('gap', 'av', 'vo', 'ao'),
                        help='Legacy option. Columns 3 and 4 always use selected-epoch condition gaps.')
    args = parser.parse_args()
    if args.difference_outcome in ('av', 'vo', 'ao'):
        print('Ignoring legacy --difference-outcome. Columns 3 and 4 use selected-epoch AV−VO and AV−AO gaps.')
    root = args.run_dir
    config = json.loads((root / 'experiment.json').read_text(encoding='utf-8'))
    training_end = config['epochs']  # Only this epoch stores exports directly under each fold.
    if args.end_epoch is None:
        args.end_epoch = training_end
    last = args.end_epoch
    if not 1 <= last <= training_end:
        parser.error(f'End epoch must be between 1 and {training_end}.')
    if not 1 <= args.reference_epoch <= training_end:
        parser.error(f'Reference epoch must be between 1 and {training_end}.')
    regression_epochs = set(args.regression_epochs or [last])
    if any(e < 1 or e > training_end for e in regression_epochs):
        parser.error(f'Regression epochs must be between 1 and {training_end}.')
    if args.reference_epoch in regression_epochs:
        print('At the reference epoch, columns 1 and 2 have zero accuracy change and undefined slopes.')
    ref = read_index(root, args.reference_epoch, config, 'video_noise')
    bank = reference_bank(ref, args)
    if not any(bank.values()):
        parser.error('No correct VO references with nonzero norm. Check the epoch and preprocessing.')
    identity = ref.set_index('video')[['fold', 'actor', 'label']].sort_index()
    mode = 'same_video_only' if args.comparison == 'video' else 'average_maps'
    out = (root / 'analysis' / 'vo_reference' / f'epoch_{args.reference_epoch:03d}' / f'end_{last:03d}'
           / f'{args.map_key}_minmax_{args.minmax}_correct_only_{args.correct_only}_{mode}_{args.error}')
    out.mkdir(parents=True, exist_ok=True)
    coverage = ref.groupby(KEYS).retest_correct.sum().rename('correct_vo_trials').reset_index()
    coverage['valid_references'] = [len(bank[k]) for k in coverage[KEYS].itertuples(index=False, name=None)]
    coverage.to_csv(out / 'reference_counts.csv', index=False)
    actors, missing, endpoint_trials = [], [], []
    endpoints = regression_epochs | {args.reference_epoch}
    for epoch in sorted(set(range(1, last + 1)) | endpoints):
        print(f'Epoch {epoch}/{last}' if epoch <= last else f'Regression data at epoch {epoch}', flush=True)
        results = []
        for directory, name in CONDITIONS.items():
            absent = [f for f in range(1, 7) if not index_path(root, epoch, training_end, f, directory).is_file()]
            if absent:
                if epoch <= last:
                    missing.append(dict(epoch=epoch, condition=name, missing_folds=','.join(map(str, absent))))
                else:
                    print(f'Missing regression data for {name} in folds {absent}')
                continue
            data = read_index(root, epoch, config, directory)
            if not identity.equals(data.set_index('video')[['fold', 'actor', 'label']].sort_index()):
                raise ValueError(f'Trial mismatch with VO reference at epoch {epoch}, {name}')
            if epoch in endpoints:
                endpoint_trials.append(data[['epoch', *KEYS, 'condition', 'retest_correct']])
            if epoch > last and epoch not in regression_epochs:
                continue
            if args.comparison == 'average':
                details, means = average_scores(data, bank, args)
                results.append(details)
                actors.append(means)
            else:
                details = score(data, bank, args)
                results.append(details)
                actors.append(details.groupby(['epoch','condition',*KEYS]).cosine.agg(
                    actor_mean='mean', valid_trials='count').reset_index())
        if not results or epoch > last:
            continue
        trials = pd.concat(results, ignore_index=True)
        trials.to_csv(out / f'trials_{epoch:03d}.csv', index=False)
    if not actors:
        parser.error('No complete condition exports in the requested epoch range.')
    actor = pd.concat(actors, ignore_index=True)
    selected = actor[actor.epoch.isin(regression_epochs)]
    actor = actor[actor.epoch <= last]
    actor.to_csv(out / 'actor_means.csv', index=False)
    grid = pd.MultiIndex.from_product([range(1,last+1), CONDITIONS.values(), config['emotions']],
                                      names=['epoch','condition','emotion'])
    summary = actor.groupby(list(grid.names)).actor_mean.agg(
        mean='mean', sd='std', sem='sem', n_actors='count').reindex(grid).reset_index()
    summary['n_actors'] = summary.n_actors.fillna(0).astype(int)
    totals = actor.loc[actor.actor_mean.notna()].groupby(list(grid.names)).valid_trials.sum()
    summary['n_trials'] = totals.reindex(grid, fill_value=0).to_numpy()
    summary.to_csv(out / 'similarity_by_epoch.csv', index=False)
    pd.DataFrame(missing, columns=['epoch','condition','missing_folds']).to_csv(out / 'missing_epochs.csv', index=False)
    if missing:
        print('Missing explanation exports are left as gaps. See missing_epochs.csv.')
    plot(summary, config['emotions'], args, out)
    plot_av_ao_difference(actor, config['emotions'], last, args, out)
    endpoint_data = pd.concat(endpoint_trials, ignore_index=True)
    for epoch in sorted(regression_epochs):
        group = selected[selected.epoch == epoch]
        if group.empty:
            print(f'No complete data at epoch {epoch}. Skipping that regression.')
            continue
        pairs = group.pivot(index=['epoch', *KEYS], columns='condition',
                            values='actor_mean').reindex(columns=['AV', 'VO', 'AO']).reset_index()
        print(f'Regression epoch {epoch} against VO reference {args.reference_epoch}', flush=True)
        plot_regressions(pairs, endpoint_data, config['emotions'], args, out, epoch)
    print('Results:', out)


if __name__ == '__main__':
    main()
