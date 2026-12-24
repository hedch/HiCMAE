"""Six actor holdouts with shuffled AV, VO and AO training and selectable fusion-only or original HiCMAE classification."""
import argparse
import math
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import run_ravdess_actor_mlp as actor
import run_ravdess_fusion as fusion
from video_loss_explanations import VideoAttentionCapture, query_relevance


def make_model(args):
    if args.classifier == 'fusion-only':
        return fusion.make_model(args)

    # Native forward_features pools the two unimodal and two fused streams,
    # concatenates them, then applies joint LayerNorm before the linear head.
    from modeling_finetune_av import AudioVisionTransformer
    heads = args.embed_dim // 64
    return AudioVisionTransformer(
        img_size=160, patch_size=16, all_frames=16,
        embed_dim=args.embed_dim, num_heads=heads, depth=args.depth,
        img_size_audio=(256, 128), patch_size_audio=16,
        embed_dim_audio=args.embed_dim, num_heads_audio=heads, depth_audio=args.depth,
        fusion_depth=args.fusion_depth, fusion_num_heads=heads,
        num_classes=len(actor.EMOTIONS), qkv_bias=True,
        norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), drop_path_rate=args.drop_path)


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
            np.savez_compressed(dest / name, signed=signed, positive=np.maximum(signed, 0))
            pred = int(logits.argmax(1).item())
            records.append(dict(row, condition=condition, original_prediction=original.argmax(1).item(),
                                prediction=pred, correct=int(pred == label), loss=loss.item(), heatmap=name))
        actor.data.write_csv(dest / 'single_head_retest.csv', records)


def make_optimizer(model, args):
    """Parallel unimodal stages, then fusion, then the classifier at peak LR."""
    last = args.depth + args.fusion_depth + 1
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        stage = last
        if 'patch_embed' in name or 'pos_embed' in name or 'cls_token' in name:
            stage = 0
        elif '.blocks.' in name:
            stage = int(name.split('.blocks.')[1].split('.')[0]) + 1
            if name.startswith('encoder_fusion.'):
                stage += args.depth
        groups.setdefault(stage, []).append(param)
    return torch.optim.AdamW([
        dict(params=params, lr_scale=args.layer_decay ** (last - stage))
        for stage, params in sorted(groups.items())
    ], lr=args.lr, weight_decay=args.weight_decay)


def update_lr(optimizer, args, step, updates_per_epoch):
    """Linear warm-up then cosine decay. Step is zero-based across the fold."""
    total = args.epochs * updates_per_epoch
    warm = min(args.warmup_epochs, args.epochs - 1) * updates_per_epoch
    if step < warm:
        factor = (step + 1) / warm
    else:
        progress = (step - warm) / max(1, total - warm)
        factor = .5 * (1 + math.cos(math.pi * progress))
    lr = args.lr * factor
    for group in optimizer.param_groups:
        group['lr'] = lr * group['lr_scale']
    return lr


def erase_video(video, indices, rows, probability):
    """In-place on the CPU batch. Use one rectangle throughout each real clip."""
    if not probability:
        return
    height, width = video.shape[-2:]
    for clip, index in zip(video, indices.tolist()):
        if rows[index]['condition'] not in ('both', 'video_noise') or random.random() >= probability:
            continue
        for _ in range(10):
            area = random.uniform(.02, 1 / 3) * height * width
            ratio = math.exp(random.uniform(math.log(.3), math.log(1 / .3)))
            h, w = round(math.sqrt(area * ratio)), round(math.sqrt(area / ratio))
            if 0 < h < height and 0 < w < width:
                y, x = random.randint(0, height - h), random.randint(0, width - w)
                clip[..., y:y+h, x:x+w] = 0  # Channel mean in normalized space.
                break


def mix_training_batch(video, audio, labels, indices, rows, args):
    """Mix only within a condition, sharing the batch draw across eligible pairs."""
    targets = F.one_hot(labels, num_classes=len(actor.EMOTIONS)).float()
    if not (args.mixup or args.cutmix) or np.random.rand() >= args.mixup_prob:
        return targets
    from mixup import cutmix_bbox_and_lam
    cut = args.cutmix > 0 and (not args.mixup or np.random.rand() < args.mixup_switch_prob)
    alpha = args.cutmix if cut else args.mixup
    lam = float(np.random.beta(alpha, alpha))
    if cut:
        (y0, y1, x0, x1), lam = cutmix_bbox_and_lam(video.shape, lam)
        lam = float(lam)
    groups = {}
    for pos, idx in enumerate(indices.tolist()):
        groups.setdefault(rows[idx]['condition'], []).append(pos)
    for condition, positions in groups.items():
        if len(positions) < 2 or (cut and condition == 'audio_neutral'):
            continue
        # The loader already shuffles. A cyclic shift avoids self-pairs in odd groups.
        partners = positions[1:] + positions[:1]
        if condition != 'audio_neutral':
            if cut:
                video[positions, ..., y0:y1, x0:x1] = video[partners, ..., y0:y1, x0:x1]
            else:
                video[positions] = torch.lerp(video[positions], video[partners], 1 - lam)
        if condition != 'video_noise':
            audio[positions] = torch.lerp(audio[positions], audio[partners], 1 - lam)
        targets[positions] = torch.lerp(targets[positions], targets[partners], 1 - lam)
    return targets


def train_epoch(model, loader, optimizer, args, epoch, use_bf16):
    model.train()
    updates = math.ceil(len(loader) / args.accum_steps)
    credit_by_actor = {}
    correct = count = steps = 0
    loss_sum = 0.
    optimizer.zero_grad(set_to_none=True)
    for i, (video, audio, labels, indices) in enumerate(loader):
        if i % args.accum_steps == 0:
            lr = update_lr(optimizer, args, (epoch - 1) * updates + steps, updates)
            # The loader keeps the last partial batch. Weight each example equally.
            window = min(args.batch_size * args.accum_steps, len(loader.dataset) - count)
        erase_video(video, indices, loader.dataset.rows, args.erase_prob)
        targets = mix_training_batch(video, audio, labels, indices, loader.dataset.rows, args)
        targets = targets.to(args.device)
        with torch.autocast(device_type='cuda', enabled=use_bf16, dtype=torch.bfloat16):
            logits = model(video.to(args.device), audio.to(args.device))
        loss = F.cross_entropy(logits.float(), targets, reduction='sum',
                               label_smoothing=args.label_smoothing)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        (loss / window).backward()
        if (i + 1) % args.accum_steps == 0 or i + 1 == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
        loss_sum += loss.item()
        # Expected accuracy against the mixture before label smoothing.
        prediction = logits.detach().argmax(1, keepdim=True)
        credit = targets.gather(1, prediction).flatten()
        correct += credit.sum().item()
        for idx, value in zip(indices.tolist(), credit.tolist()):
            person = loader.dataset.rows[idx]['actor']
            credit_by_actor.setdefault(person, []).append(value)
        count += len(labels)
    actor_stats = [dict(epoch=epoch, condition='Train', actor=person,
                        accuracy=sum(values) / len(values), samples=len(values))
                   for person, values in sorted(credit_by_actor.items())]
    return dict(actor_stats=actor_stats, epoch=epoch, accuracy=correct / count, loss=loss_sum / count,
                optimizer_steps=steps, last_head_lr=lr, samples=count, bf16=use_bf16)


def train_fold(args, groups, fold, rows, folder):
    seed = args.seed + fold
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    test_actors = set(groups[fold - 1])
    splits = {'train': [], 'test': []}
    for row in rows:
        if row['label'] not in range(len(actor.EMOTIONS)):
            continue
        if row['actor'] in test_actors:
            splits['test'].append(dict(row))
        else:
            splits['train'].append(dict(row))
    actor.data.attach_test_controls(splits, rows, seed)
    # Expand only after the actor split. The loader shuffles these assigned rows each epoch.
    splits['train'] = actor.data.expand_training_rows(splits['train'])
    folder.mkdir()
    for name, records in splits.items():
        actor.data.write_csv(folder / (name + '.csv'), records)
    loaders = actor.data.make_loaders(splits, args, assigned_conditions=True)
    model = make_model(args)
    if args.checkpoint:
        fusion.load_pretrained(model, args.checkpoint)
    model.to(args.device)
    optimizer = make_optimizer(model, args)
    use_bf16 = (args.precision == 'auto' and torch.device(args.device).type == 'cuda'
                and torch.cuda.is_bf16_supported())
    print(f'Fold {fold}: effective batch {args.effective_batch_size}, '
          f'training precision {"BF16" if use_bf16 else "FP32"}', flush=True)
    actor_history = []
    test_history = []
    scores = {}
    history = []
    for epoch in range(1, args.epochs + 1):
        loaders['train'].dataset.epoch = epoch - 1
        metrics = train_epoch(model, loaders['train'], optimizer, args, epoch, use_bf16)
        actor_history.extend(metrics.pop('actor_stats'))
        history.append(metrics)
        actor.data.write_csv(folder / 'training.csv', history)
        for cond in actor.TEST:
            records = actor.run_pass(model, loaders['test_' + cond], args)
            by_actor = {}
            for record in records:
                by_actor.setdefault(record['actor'], []).append(record['correct'])
            for person, hits in sorted(by_actor.items()):
                actor_history.append(dict(epoch=epoch, condition=cond, actor=person,
                                          accuracy=sum(hits) / len(hits), samples=len(hits)))
            result = actor.data.classification_metrics(records)
            scores[cond] = result
            test_history.append(dict(epoch=epoch, condition=cond, accuracy=result['accuracy'],
                                     loss=result['loss'], correct=result['correct'], total=result['total']))
            if epoch == args.epochs:
                actor.data.write_csv(folder / f'test_{cond}.csv', records)
        actor.data.write_csv(folder / 'test_by_epoch.csv', test_history)
        actor.data.write_csv(folder / 'accuracy_by_actor.csv', actor_history)
        if args.explain_each_epoch and epoch < args.epochs:
            explain(model, loaders, splits['test'], folder / f'epoch_{epoch:03d}', args.device)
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
    parser.add_argument('--classifier', choices=('fusion-only', 'all-encoders'), default='fusion-only',
                        help='Use the two fusion heads or the native HiCMAE concatenated classifier.')
    parser.add_argument('--explain-each-epoch', action='store_true',
                        help='Save per-trial explanation matrices after every epoch.')
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument('--device', default='cuda:0')
    devices.add_argument('--fold-gpus', type=int, nargs=3, metavar=('GPU1', 'GPU2', 'GPU3'),
                         help='Three CUDA indices, each running two consecutive folds.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=8, help='Physical batch per GPU')
    parser.add_argument('--accum-steps', type=int, default=7)
    parser.add_argument('--precision', choices=('auto', 'fp32'), default='auto',
                        help='Auto uses BF16 training on supported CUDA devices, FP32 otherwise')
    parser.add_argument('--warmup-epochs', type=int, default=5)
    parser.add_argument('--layer-decay', type=float, default=.75)
    parser.add_argument('--erase-prob', type=float, default=.25)
    parser.add_argument('--mixup', type=float, default=.8, help='Mixup alpha, 0 disables')
    parser.add_argument('--cutmix', type=float, default=1., help='CutMix alpha, 0 disables')
    parser.add_argument('--mixup-prob', type=float, default=1., help='Batch probability of mixing')
    parser.add_argument('--mixup-switch-prob', type=float, default=.5, help='CutMix probability if both enabled')
    parser.add_argument('--label-smoothing', type=float, default=.1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=.05)
    parser.add_argument('--embed-dim', type=int, choices=(384, 512), default=512)
    parser.add_argument('--depth', type=int, default=10)
    parser.add_argument('--fusion-depth', type=int, default=2)
    parser.add_argument('--drop-path', type=float, default=.1)
    parser.add_argument('--noise-rms', type=float, default=.05)
    args = parser.parse_args()
    if args.accum_steps < 1 or args.warmup_epochs < 0 or not args.lr > 0:
        parser.error('Use positive accumulation steps and LR, and nonnegative warm-up epochs.')
    if not 0 < args.layer_decay <= 1 or not 0 <= args.erase_prob <= 1 or not 0 <= args.label_smoothing < 1:
        parser.error('Expected layer decay in (0,1], erase probability in [0,1], smoothing in [0,1).')
    if not all(math.isfinite(x) and x >= 0 for x in (args.mixup, args.cutmix)):
        parser.error('Mixup and CutMix alpha must be finite and nonnegative.')
    if not 0 <= args.mixup_prob <= 1 or not 0 <= args.mixup_switch_prob <= 1:
        parser.error('Mixing probabilities must be between 0 and 1.')
    args.effective_batch_size = args.batch_size * args.accum_steps
    args.classification = 'six-way'
    args.heads = (['fusion_video', 'fusion_audio'] if args.classifier == 'fusion-only'
                  else list(fusion.HEAD_NAMES))
    # AO uses spatial white noise during training and the actor's neutral frame at test.
    args.training_audio_only_visual = 'gaussian_noise'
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
    groups = actor.actor_groups(args.seed)
    root.mkdir(parents=True, exist_ok=True)
    actor.save_json(root / 'experiment.json', dict(vars(args), groups=groups, emotions=actor.EMOTIONS,
                                                   training_conditions=list(actor.TEST)))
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
