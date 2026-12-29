"""Offline facial-region segmentation of every RAVDESS video frame.

python segment_ravdess_faces.py --video-root RAVDESS/videos --output-dir RAVDESS/masks --device cuda:0

For three GPUs replace --device cuda:0 with --gpus 0 1 2. Batch size is per GPU.
Install torch, decord, numpy, Pillow, transformers and safetensors.
The first run downloads jonathandinu/face-parsing. No training results are needed.
Output: <output-dir>/<space>/<relative-video-stem>.npz. masks[t,y,x] is a
uint8 class ID for decoded frame t. label_names[id] is the checkpoint label.
hicmae uses the project center square and 160x160 output grid. native uses
the entire frame at original resolution and needs considerably more RAM.
The preview PNG is only for inspection. Never interpolate class IDs as floats.
"""
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

MODEL = 'jonathandinu/face-parsing'
PALETTE = np.array([
    (0, 0, 0), (255, 197, 150), (241, 134, 32), (94, 92, 230),
    (0, 210, 255), (18, 91, 255), (0, 178, 127), (14, 110, 70),
    (230, 172, 235), (176, 126, 216), (120, 0, 63), (255, 44, 98),
    (255, 117, 162), (165, 105, 54), (255, 218, 28), (225, 88, 12),
    (127, 191, 255), (191, 160, 145), (68, 85, 123)
], dtype=np.uint8)


def geometry(h, w, space):
    if space == 'native':
        return (0, 0, w, h), (h, w)
    side = min(h, w)
    x, y = (w - side) // 2, (h - side) // 2
    return (x, y, x + side, y + side), (160, 160)


def make_parser(args):
    import torch
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    device = torch.device(args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use --device cpu or install CUDA-enabled PyTorch.')
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = SegformerForSemanticSegmentation.from_pretrained(args.model, use_safetensors=True)
    model.to(device).eval()
    names = [model.config.id2label[i] for i in range(model.config.num_labels)]
    if len(names) != len(PALETTE) or names[:3] != ['background', 'skin', 'nose']:
        raise ValueError('Expected the 19-class jonathandinu/face-parsing label order.')
    print(f'Using {device} with {args.model}', flush=True)

    @torch.no_grad()
    def predict(images, size):
        options = {}
        if args.space == 'native':
            # Preserve aspect ratio at inference, upsample to the source grid below.
            h, w = size
            options['size'] = {k: 32 * max(1, round(16 * n / min(size)))
                               for k, n in [('height', h), ('width', w)]}
        inputs = processor(images=list(images), return_tensors='pt', **options)
        logits = model(pixel_values=inputs['pixel_values'].to(device)).logits
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite segmentation logits')
        # Resize scores before argmax. Limit peak memory on full HD video.
        result = []
        for part in logits.split(1 if args.space == 'native' else len(images)):
            scores = torch.nn.functional.interpolate(part, size=size, mode='bilinear',
                                                     align_corners=False)
            result.append(scores.argmax(1).to(torch.uint8).cpu().numpy())
            del scores
        return np.concatenate(result)

    return names, predict


def preview(image, labels, path):
    h, w = labels.shape
    rgb = Image.fromarray(image).resize((w, h), Image.BILINEAR)
    color = Image.fromarray(PALETTE[labels])
    overlay = Image.blend(rgb, color, .48)
    canvas = Image.new('RGB', (3 * w, h))
    for j, panel in enumerate((rgb, color, overlay)):
        canvas.paste(panel, (j * w, 0))
    if w < 320:
        canvas = canvas.resize((960, 320), Image.NEAREST)
    else:
        canvas.thumbnail((1800, 900))
    canvas.save(path)


def process(video, dest, args, names, predict, reader):
    vr = reader(str(video))
    n, fps = len(vr), float(vr.get_avg_fps())
    if not n:
        raise ValueError('No frames')
    h, w = vr[0].shape[:2]
    box, size = geometry(h, w, args.space)
    x0, y0, x1, y1 = box
    stat = video.stat()
    key = json.dumps([str(video.resolve()), stat.st_size, stat.st_mtime_ns,
                      args.space, args.model, names, n], ensure_ascii=False)
    thumb = dest.with_suffix('.preview.png')
    if dest.exists() and not args.overwrite:
        with np.load(dest, allow_pickle=False) as old:
            if old['key'].item() != key:
                raise ValueError('Input or model changed. Choose a new directory or use --overwrite.')
            flags = old['has_facial_features']
            if len(flags) != n:
                raise ValueError('Incomplete output. Rerun with --overwrite.')
        if thumb.exists():
            return 'skipped', n, int((~flags).sum())

    dest.parent.mkdir(parents=True, exist_ok=True)
    masks = np.empty((n, *size), dtype=np.uint8)
    flags = np.zeros(n, dtype=bool)
    for start in range(0, n, args.batch_size):
        end = min(n, start + args.batch_size)
        images = vr.get_batch(list(range(start, end))).asnumpy()[:, y0:y1, x0:x1, :]
        batch = predict(images, size)
        if batch.shape != (end - start, *size) or batch.max() >= len(names):
            raise ValueError(f'Invalid output at frame {start}')
        masks[start:end] = batch
        # A QC flag only. Even blank or uncertain frames retain their original indices.
        flags[start:end] = ((batch == 2) | (batch == 4) | (batch == 5) |
                            ((batch >= 10) & (batch <= 12))).any(axis=(1, 2))
        if start <= n // 2 < end:
            mid = images[n // 2 - start].copy()
    preview(mid, masks[n // 2], thumb)
    tmp = dest.with_suffix('.tmp.npz')
    try:
        np.savez_compressed(tmp, masks=masks, frame_index=np.arange(n, dtype=np.int32),
                            fps=fps, original_hw=[h, w], crop_xyxy=box, label_names=names,
                            has_facial_features=flags, key=key)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return 'saved', n, int((~flags).sum())


def run_shard(args, jobs, report, gpu=None):
    if gpu is not None:
        import torch
        torch.cuda.set_device(gpu)
        args.device = f'cuda:{gpu}'
    from decord import VideoReader, cpu

    def reader(path):
        return VideoReader(path, ctx=cpu(0), num_threads=1, fault_tol=0)

    names, predict = make_parser(args)
    failed = 0
    with report.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['video', 'output', 'status', 'frames', 'frames_without_features', 'error'])
        for i, (video, dest) in enumerate(jobs, 1):
            error = ''
            try:
                status, n, missing = process(video, dest, args, names, predict, reader)
            except Exception as exc:
                failed += 1
                status, n, missing, error = 'failed', '', '', str(exc)
            writer.writerow([video, dest, status, n, missing, error])
            stream.flush()
            print(f'[{args.device or "auto"} {i}/{len(jobs)}] {video.name} {status} {n} frames {error}', flush=True)
    return names, failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video-root', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument('--device', help='cuda:0, cuda:1, etc. or cpu')
    devices.add_argument('--gpus', type=int, nargs='+', metavar='ID',
                         help='CUDA indices, e.g. --gpus 0 1 2. One process per GPU.')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--space', choices=['hicmae', 'native'], default='hicmae')
    parser.add_argument('--model', default=MODEL, help='Hugging Face ID or local checkpoint folder')
    parser.add_argument('--limit', type=int, help='Process only the first N videos for inspection')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error('Batch size and limit must be positive.')
    videos = sorted(v for v in args.video_root.rglob('*')
                    if v.is_file() and v.suffix.lower() in ('.mp4', '.avi', '.mov', '.mkv'))
    if not videos:
        parser.error(f'No videos found in {args.video_root}')
    root = args.output_dir / args.space
    paths = [root / v.relative_to(args.video_root).with_suffix('.npz') for v in videos]
    if len(set(paths)) != len(paths):
        parser.error('Two videos in one folder share the same stem. Use separate input roots.')
    videos = videos[:args.limit]
    jobs = list(zip(videos, paths))
    root.mkdir(parents=True, exist_ok=True)
    report = root / ('preview_manifest.csv' if args.limit else 'manifest.csv')
    if args.gpus is None:
        names, failed = run_shard(args, jobs, report)
    else:
        import torch
        count = torch.cuda.device_count()
        if len(set(args.gpus)) != len(args.gpus) or any(i < 0 or i >= count for i in args.gpus):
            parser.error(f'Use distinct visible GPU indices. Found {count} CUDA devices.')
        gpus = args.gpus[:len(jobs)]
        parts = [report.with_name(f'{report.stem}_gpu{gpu}.csv') for gpu in gpus]
        # Windows spawn isolates CUDA contexts. Each output belongs to exactly one worker.
        with ProcessPoolExecutor(max_workers=len(gpus), mp_context=mp.get_context('spawn')) as pool:
            futures = [pool.submit(run_shard, args, jobs[i::len(gpus)], parts[i], gpu)
                       for i, gpu in enumerate(gpus)]
            results = [future.result() for future in futures]
        names = results[0][0]
        if any(labels != names for labels, _ in results):
            raise RuntimeError('Workers returned inconsistent segmentation labels')
        failed = sum(errors for _, errors in results)
        rows = []
        for part in parts:
            with part.open(newline='', encoding='utf-8') as stream:
                reader = csv.reader(stream)
                header = next(reader)
                rows.extend(reader)
        if len(rows) != len(jobs) or len({row[1] for row in rows}) != len(jobs):
            raise RuntimeError('Missing or duplicate video outputs in GPU reports')
        with report.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(sorted(rows))
    legend = {i: dict(label=name, rgb=PALETTE[i].tolist()) for i, name in enumerate(names)}
    (root / 'labels.json').write_text(json.dumps(legend, indent=2), encoding='utf-8')
    print('Report:', report)
    if failed:
        raise SystemExit(f'{failed} videos failed. Check the manifest, fix the cause and rerun.')


if __name__ == '__main__':
    main()
