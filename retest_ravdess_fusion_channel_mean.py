"""Retest mixed-actor fusion checkpoints with spatially averaged video loss gradients per tubelet and channel."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import run_ravdess_fusion as fusion
import run_ravdess_actor_mlp as actor
from video_loss_explanations import VideoAttentionCapture, query_relevance


def spatial_relevance(q, k, v, gradient, grid):
    """Pool the signed pre-projection gradient over rows and columns within each tubelet."""
    batch, heads, tokens, head_width = v.shape
    channels = heads * head_width
    spatial_gradient = gradient.float().reshape(batch, *grid, channels)
    weights = spatial_gradient.mean(dim=(2, 3), keepdim=True)
    # Every query in a tubelet uses its tubelet's channel weights. Restore the
    # native QKV head/channel layout for the original query-key weighting.
    per_query = weights.expand_as(spatial_gradient).reshape(batch, tokens, heads, head_width)
    return weights, query_relevance(q, k, v, per_query.transpose(1, 2))


def explain_trial(model, video, audio, target):
    attention = model.encoder.blocks[-1].attn
    with torch.no_grad(), VideoAttentionCapture(model.encoder, last_layer_only=True) as capture:
        original = model(video, audio)
        last = capture.records[len(model.encoder.blocks) - 1]
        q, k, v = last['q'], last['k'], last['v']

    outputs = []
    def capture_input(module, inputs):
        outputs.append(inputs[0])

    heads, scale = attention.num_heads, attention.scale
    hook = attention.proj.register_forward_pre_hook(capture_input)
    try:
        attention.num_heads = 1
        attention.scale = attention.proj.in_features ** -0.5
        with torch.enable_grad():
            logits = model(video, audio)
            loss = F.cross_entropy(logits, target)
            gradient, = torch.autograd.grad(loss, outputs[0])
    finally:
        hook.remove()
        attention.num_heads, attention.scale = heads, scale

    embed = model.encoder.patch_embed
    grid = (video.shape[2] // embed.tubelet_size, video.shape[3] // embed.patch_size[0],
            video.shape[4] // embed.patch_size[1])
    channel_weights, signed = spatial_relevance(q, k, v, gradient, grid)
    gradient_map = channel_weights[0].detach().cpu().numpy()
    heatmap = signed.reshape(grid).detach().cpu().numpy()
    if not np.isfinite(gradient_map).all() or not np.isfinite(heatmap).all():
        raise ValueError('Nonfinite gradient or relevance')
    return gradient_map, heatmap, dict(original_prediction=original.argmax(1).item(),
                                      original_loss=F.cross_entropy(original, target).item(),
                                      prediction=logits.argmax(1).item(), loss=loss.item())


def retest_fold(folder, output, args, checkpoint):
    with (folder / 'test.csv').open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for field in ('actor', 'label', 'noise_seed'):
            row[field] = int(row[field])
    loaders = actor.data.make_loaders({'test': rows}, args)
    model = fusion.make_model(args)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu'), strict=True)
    model.to(args.device).eval()
    summary = []
    for condition in actor.TEST:
        dest = output / 'explanations' / condition
        dest.mkdir(parents=True, exist_ok=True)
        records = []
        dataset = loaders['test_' + condition].dataset
        for i, row in enumerate(rows):
            video, audio, label, _ = dataset[i]
            target = torch.tensor([label], device=args.device)
            g, signed, scores = explain_trial(model, video[None].to(args.device),
                                               audio[None].to(args.device), target)
            name = f'{i:04d}_{Path(row["video"]).stem}.npz'
            np.savez_compressed(dest / name, mean_gradient=g, signed=signed)
            records.append(dict(row, **scores, condition=condition, heatmap=name,
                                correct=int(scores['prediction'] == label),
                                original_correct=int(scores['original_prediction'] == label)))
        actor.data.write_csv(dest / 'single_head_retest.csv', records)
        summary.append(dict(condition=condition, trials=len(records),
                            original_accuracy=np.mean([r['original_correct'] for r in records]),
                            single_head_accuracy=np.mean([r['correct'] for r in records])))
        print(folder.name, condition, summary[-1], flush=True)
    actor.data.write_csv(output / 'retest_summary.csv', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--folds', nargs='+', type=int, choices=range(1, 7), default=list(range(1, 7)))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', '--epoch', nargs='+', type=int,
                        help='Saved training epochs to retest (default: final epoch).')
    cli = parser.parse_args()
    config = json.loads((cli.run_dir / 'experiment.json').read_text(encoding='utf-8'))
    if config.get('split_method') != 'mixed_actor_trials':
        parser.error('Expected a mixed-actor fusion run.')
    args = argparse.Namespace(**config)
    args.device = cli.device
    out = cli.run_dir / 'retest_spatial_mean'
    epochs = sorted(set(cli.epochs or [args.epochs]))
    if epochs[0] < 1 or epochs[-1] > args.epochs:
        parser.error(f'Choose epochs between 1 and {args.epochs}.')
    jobs = []
    for fold in dict.fromkeys(cli.folds):
        name = f'fold_{fold:02d}'
        folder = cli.run_dir / name
        for epoch in epochs:
            final = epoch == args.epochs
            checkpoint = folder / ('final.pth' if final else f'epoch_{epoch:03d}/model.pth')
            if not checkpoint.is_file():
                parser.error(f'Missing fold {fold}, epoch {epoch} weights: {checkpoint}. '
                             'Earlier heatmaps cannot replace a checkpoint. Select a saved epoch '
                             'or train with --save-checkpoint-epochs.')
            dest = out / name if final else out / name / f'epoch_{epoch:03d}'
            jobs.append((folder, dest, checkpoint))
    out.mkdir(exist_ok=True)
    actor.save_json(out / 'experiment.json', dict(config, explanation='spatial_mean_gradient'))
    for folder, dest, checkpoint in jobs:
        print(f'Retesting {checkpoint}', flush=True)
        retest_fold(folder, dest, args, checkpoint)


if __name__ == '__main__':
    main()
