"""Six actor- and emotion-balanced trial holdouts with audiovisual training and fusion-only emotion logits."""
import argparse
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import run_ravdess_actor_mlp as actor
import run_ravdess_fusion as fusion
from video_loss_explanations import VideoAttentionCapture, query_relevance


def explain(model, loaders, rows, folder, device):
    model.eval()
    attention = model.encoder.blocks[-1].attn
    heads, scale = attention.num_heads, attention.scale
    for condition in actor.TEST:
        dataset = loaders['test_' + condition].dataset
        dest = folder / 'explanations' / condition
        dest.mkdir(parents=True, exist_ok=True)
        records = []
        for i, row in enumerate(rows):
            video, audio, label, _ = dataset[i]
            video, audio = video[None].to(device), audio[None].to(device)
            with torch.no_grad(), VideoAttentionCapture(model.encoder, last_layer_only=True) as capture:
                original = model(video, audio)
                rec = capture.records[len(model.encoder.blocks) - 1]
                q, k, v = rec['q'], rec['k'], rec['v']

            outputs = []
            def before_projection(module, inputs):
                outputs.append(inputs[0])

            hook = attention.proj.register_forward_pre_hook(before_projection)
            try:
                attention.num_heads = 1
                attention.scale = attention.proj.in_features ** -0.5
                with torch.enable_grad():
                    logits = model(video, audio)
                    loss = F.cross_entropy(logits, torch.tensor([label], device=device))
                    gradient, = torch.autograd.grad(loss, outputs[0])
            finally:
                hook.remove()
                attention.num_heads, attention.scale = heads, scale

            # Contiguous slices correspond to the original V projection channels.
            b, h, n, d = v.shape
            gradient = gradient.reshape(b, n, h, d).transpose(1, 2)
            embed = model.encoder.patch_embed
            grid = (video.shape[2] // embed.tubelet_size,
                    video.shape[3] // embed.patch_size[0], video.shape[4] // embed.patch_size[1])
            signed = query_relevance(q, k, v, gradient).reshape(grid).cpu().numpy()
            if not np.isfinite(signed).all():
                raise ValueError(f'Nonfinite relevance for {row["video"]}')
            name = f'{i:04d}_{Path(row["video"]).stem}.npz'
            np.savez_compressed(dest / name, signed=signed)
            pred = int(logits.argmax(1).item())
            records.append(dict(row, condition=condition, original_prediction=original.argmax(1).item(),
                                prediction=pred, correct=int(pred == label), loss=loss.item(), heatmap=name))
        actor.data.write_csv(dest / 'single_head_retest.csv', records)


def trial_groups(eligible, seed):
    """Assign each of the 1,152 speech clips to exactly one test fold."""
    rng = random.Random(seed)
    cells = {(a, e): [] for a in range(1, 25) for e in range(6)}
    for row in eligible:
        cells[row['actor'], row['label']].append(str(row['video']))
    if len({str(row['video']) for row in eligible}) != len(eligible):
        raise ValueError('Duplicate video in eligible trials.')

    groups = [[] for _ in range(6)]
    # Rotate the extra assignments across each randomized set of six actors.
    for index, actor_id in enumerate(rng.sample(range(1, 25), 24)):
        # Each emotion contributes one clip per fold plus two extras.
        # Random cyclic offsets give each fold exactly two extras per actor.
        shift = index % 6
        if shift == 0:
            emotions = rng.sample(range(6), 6)
            folds = rng.sample(range(6), 6)
            gap = rng.randrange(1, 6)
        for offset, emotion in enumerate(emotions):
            clips = sorted(cells[actor_id, emotion])
            if len(clips) != 8:
                raise ValueError(f'Actor {actor_id}, label {emotion}: expected 8 clips, got {len(clips)}.')
            rng.shuffle(clips)
            for fold, clip in enumerate(clips[:6]):
                groups[fold].append(clip)
            groups[folds[(offset + shift) % 6]].append(clips[6])
            groups[folds[(offset + shift + gap) % 6]].append(clips[7])
    return groups


def train_fold(args, groups, fold, rows, folder):
    seed = args.seed + fold
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    test_videos = set(groups[fold - 1])
    splits = {'train': [], 'test': []}
    for row in rows:
        if row['label'] not in range(len(actor.EMOTIONS)):
            continue
        if str(row['video']) in test_videos:
            splits['test'].append(dict(row))
        else:
            splits['train'].append(dict(row, condition='both', noise_seed=seed))
    actor.data.attach_test_controls({'test': splits['test']}, rows, seed)
    folder.mkdir()
    for name, records in splits.items():
        actor.data.write_csv(folder / (name + '.csv'), records)
    loaders = actor.data.make_loaders(splits, args, assigned_conditions=True)
    model = fusion.make_model(args)
    if args.checkpoint:
        fusion.load_pretrained(model, args.checkpoint)
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    test_history = []
    scores = {}
    history = []
    for epoch in range(1, args.epochs + 1):
        loaders['train'].dataset.epoch = epoch - 1
        records = actor.run_pass(model, loaders['train'], args, optimizer)
        metrics = actor.data.classification_metrics(records)
        history.append(dict(epoch=epoch, accuracy=metrics['accuracy'], loss=metrics['loss']))
        actor.data.write_csv(folder / 'training.csv', history)
        for cond in actor.TEST:
            records = actor.run_pass(model, loaders['test_' + cond], args)
            result = actor.data.classification_metrics(records)
            scores[cond] = result
            test_history.append(dict(epoch=epoch, condition=cond, accuracy=result['accuracy'],
                                     loss=result['loss'], correct=result['correct'], total=result['total']))
            if epoch == args.epochs:
                actor.data.write_csv(folder / f'test_{cond}.csv', records)
        actor.data.write_csv(folder / 'test_by_epoch.csv', test_history)
        if epoch in args.save_checkpoint_epochs and epoch < args.epochs:
            checkpoint_dir = folder / f'epoch_{epoch:03d}'
            checkpoint_dir.mkdir(exist_ok=True)
            torch.save(model.state_dict(), checkpoint_dir / 'model.pth')
        if args.explain_each_epoch and epoch < args.epochs:
            explain(model, loaders, splits['test'], folder / f'epoch_{epoch:03d}', args.device)
        schedule.step()
        print(f'Fold {fold}, epoch {epoch}: training accuracy {metrics["accuracy"]:.3f}', flush=True)
    torch.save(model.state_dict(), folder / 'final.pth')
    actor.save_json(folder / 'test_metrics.json', scores)
    explain(model, loaders, splits['test'], folder, args.device)
    return scores


def run_folds(args, device, folds, groups, rows, root):
    args = argparse.Namespace(**vars(args))
    args.device = device
    if torch.device(device).type == 'cuda' and torch.device(device).index is not None:
        torch.cuda.set_device(device)
    totals = []
    for fold in folds:
        print(f'Running fold {fold} on {device}', flush=True)
        scores = train_fold(args, groups, fold, rows, root / f'fold_{fold:02d}')
        totals.extend(dict(fold=fold, condition=c, accuracy=m['accuracy'],
                           correct=m['correct'], total=m['total']) for c, m in scores.items())
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('video-root', 'audio-root', 'output-dir'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--save-checkpoint-epochs', nargs='+', type=int, default=[1],
                        help='Epochs to retain for retesting (default: 1 plus final).')
    parser.add_argument('--explain-each-epoch', action='store_true',
                        help='Save per-trial explanation matrices after every epoch.')
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument('--device', default='cuda:0')
    devices.add_argument('--fold-gpus', type=int, nargs=3, metavar=('GPU1', 'GPU2', 'GPU3'),
                         help='Three CUDA indices, each running two consecutive folds.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=.05)
    parser.add_argument('--embed-dim', type=int, choices=(384, 512), default=512)
    parser.add_argument('--depth', type=int, default=10)
    parser.add_argument('--fusion-depth', type=int, default=2)
    parser.add_argument('--drop-path', type=float, default=.1)
    parser.add_argument('--noise-rms', type=float, default=.05)
    args = parser.parse_args()
    if any(e < 1 or e > args.epochs for e in args.save_checkpoint_epochs):
        parser.error('--save-checkpoint-epochs must be between 1 and --epochs.')
    args.classification = 'six-way'
    args.heads = ['fusion_video', 'fusion_audio']
    args.neutral_frame_policy = 'first'
    root = Path(args.output_dir)
    if root.exists() and any(root.iterdir()):
        parser.error('Choose an empty output directory.')
    if min(args.epochs, args.batch_size, args.depth, args.fusion_depth) < 1:
        parser.error('Epochs, batch size and depths must be positive.')
    if args.fold_gpus is not None:
        if len(set(args.fold_gpus)) != 3 or any(
                gpu < 0 or gpu >= torch.cuda.device_count() for gpu in args.fold_gpus):
            parser.error('--fold-gpus requires three distinct, visible CUDA indices.')
    rows = actor.data.discover(args.video_root, args.audio_root)
    eligible = [r for r in rows if r['label'] in range(len(actor.EMOTIONS))]
    if {r['actor'] for r in eligible} != set(range(1, 25)):
        parser.error('Expected eligible speech trials for all 24 actors.')
    groups = trial_groups(eligible, args.seed)
    root.mkdir(parents=True, exist_ok=True)
    actor.save_json(root / 'experiment.json', dict(vars(args), split_method="mixed_actor_trials",
                                                  test_videos=groups, emotions=actor.EMOTIONS))
    if args.fold_gpus is None:
        totals = run_folds(args, args.device, range(1, 7), groups, rows, root)
    else:
        with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
            jobs = []
            for index, gpu in enumerate(args.fold_gpus):
                first = 2 * index + 1
                jobs.append(pool.submit(run_folds, args, f'cuda:{gpu}', (first, first + 1),
                                        groups, rows, root))
            totals = [row for job in jobs for row in job.result()]
    actor.data.write_csv(root / 'fold_test_accuracy.csv', totals)


if __name__ == '__main__':
    main()
