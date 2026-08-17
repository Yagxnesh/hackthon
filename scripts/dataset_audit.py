"""
Dataset Audit Script for KLA Image Restoration.

Inspects the provided dataset and generates:
- dataset_report.json: Comprehensive statistics
- dataset_statistics.csv: Per-image statistics
- Histograms: intensity, noise residual, gradient magnitude

Run: python scripts/dataset_audit.py --data_dir PATH_TO_DATA
"""

import os
import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_image(path):
    """Load grayscale image preserving original data type."""
    path = Path(path)
    if path.suffix.lower() == '.npy':
        return np.load(str(path))
    img = np.array(Image.open(str(path)))
    if img.ndim == 3:
        img = img.mean(axis=2)
    return img


def find_pairs(data_dir):
    """Find input/target subdirectories and pair images."""
    data_dir = Path(data_dir)

    input_names = ['input', 'degraded', 'LR', 'low_resolution', 'noisy',
                   'Input', 'Degraded', 'Low', 'Noisy']
    target_names = ['target', 'GT', 'HR', 'high_resolution', 'ground_truth',
                    'clean', 'Target', 'Clean', 'GroundTruth', 'Ground_Truth']

    input_dir = None
    target_dir = None

    for name in input_names:
        candidate = data_dir / name
        if candidate.is_dir():
            input_dir = candidate
            break

    for name in target_names:
        candidate = data_dir / name
        if candidate.is_dir():
            target_dir = candidate
            break

    if not input_dir or not target_dir:
        # Try all subdirectories
        subdirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
        if len(subdirs) >= 2:
            input_dir, target_dir = subdirs[0], subdirs[1]
        else:
            print(f"Cannot find input/target directories in {data_dir}")
            print(f"  Subdirectories found: {[d.name for d in subdirs]}")
            return None, None, []

    # Pair by filename
    exts = {'.png', '.tif', '.tiff', '.bmp', '.jpg', '.jpeg', '.npy'}
    input_files = {f.stem: f for f in input_dir.iterdir() if f.suffix.lower() in exts}
    target_files = {f.stem: f for f in target_dir.iterdir() if f.suffix.lower() in exts}

    pairs = []
    for stem in sorted(set(input_files.keys()) & set(target_files.keys())):
        pairs.append((input_files[stem], target_files[stem]))

    return input_dir, target_dir, pairs


def compute_image_stats(img):
    """Compute comprehensive statistics for an image."""
    return {
        'shape': list(img.shape),
        'dtype': str(img.dtype),
        'min': float(img.min()),
        'max': float(img.max()),
        'mean': float(img.mean()),
        'std': float(img.std()),
        'median': float(np.median(img)),
        'p1': float(np.percentile(img, 1)),
        'p5': float(np.percentile(img, 5)),
        'p25': float(np.percentile(img, 25)),
        'p75': float(np.percentile(img, 75)),
        'p95': float(np.percentile(img, 95)),
        'p99': float(np.percentile(img, 99)),
        'has_negatives': bool(img.min() < 0),
    }


def audit_dataset(data_dir, output_dir):
    """Run full dataset audit."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'=' * 60}")
    print(f"Dataset Audit: {data_dir}")
    print(f"{'=' * 60}")

    # Find structure
    input_dir, target_dir, pairs = find_pairs(data_dir)
    if not pairs:
        print("No pairs found. Checking for standalone images...")
        # List all images in all subdirs
        for sub in data_dir.rglob('*'):
            if sub.is_file() and sub.suffix.lower() in {'.png', '.tif', '.tiff', '.npy'}:
                img = load_image(sub)
                stats = compute_image_stats(img)
                print(f"  {sub.relative_to(data_dir)}: {stats['shape']} {stats['dtype']} "
                      f"range=[{stats['min']:.1f}, {stats['max']:.1f}]")
        return

    print(f"Input directory:  {input_dir}")
    print(f"Target directory: {target_dir}")
    print(f"Paired samples:   {len(pairs)}")

    # Analyze all pairs
    report = {
        'data_dir': str(data_dir),
        'input_dir': str(input_dir),
        'target_dir': str(target_dir),
        'num_pairs': len(pairs),
        'input_stats': [],
        'target_stats': [],
        'pair_analysis': [],
    }

    all_input_stats = defaultdict(list)
    all_target_stats = defaultdict(list)
    csv_rows = []

    for i, (inp_path, tgt_path) in enumerate(pairs):
        inp = load_image(inp_path)
        tgt = load_image(tgt_path)

        inp_stats = compute_image_stats(inp)
        tgt_stats = compute_image_stats(tgt)

        # Scale factor
        if tgt.shape[0] > 0 and inp.shape[0] > 0:
            scale_h = tgt.shape[0] / inp.shape[0]
            scale_w = tgt.shape[1] / inp.shape[1]
        else:
            scale_h = scale_w = 1

        # Intensity range comparison
        input_exceeds_gt = bool(inp.max() > tgt.max())

        # Noise residual (approximate)
        from scipy.ndimage import zoom
        inp_upsampled = zoom(inp, (scale_h, scale_w), order=3)
        noise_residual = inp_upsampled - tgt
        noise_stats = compute_image_stats(noise_residual)

        pair_info = {
            'filename': inp_path.stem,
            'input_shape': inp_stats['shape'],
            'target_shape': tgt_stats['shape'],
            'scale_factor': [scale_h, scale_w],
            'input_exceeds_gt_range': input_exceeds_gt,
            'input_range': [inp_stats['min'], inp_stats['max']],
            'target_range': [tgt_stats['min'], tgt_stats['max']],
            'noise_residual_std': noise_stats['std'],
            'noise_residual_mean': noise_stats['mean'],
        }

        report['input_stats'].append(inp_stats)
        report['target_stats'].append(tgt_stats)
        report['pair_analysis'].append(pair_info)

        # Accumulate
        for k in ['min', 'max', 'mean', 'std']:
            all_input_stats[k].append(inp_stats[k])
            all_target_stats[k].append(tgt_stats[k])

        csv_rows.append({
            'filename': inp_path.stem,
            'input_h': inp_stats['shape'][0],
            'input_w': inp_stats['shape'][1],
            'target_h': tgt_stats['shape'][0],
            'target_w': tgt_stats['shape'][1],
            'scale': scale_h,
            'input_min': inp_stats['min'],
            'input_max': inp_stats['max'],
            'input_mean': inp_stats['mean'],
            'input_std': inp_stats['std'],
            'target_min': tgt_stats['min'],
            'target_max': tgt_stats['max'],
            'target_mean': tgt_stats['mean'],
            'target_std': tgt_stats['std'],
            'exceeds_gt': input_exceeds_gt,
            'noise_std': noise_stats['std'],
        })

        if (i + 1) % 10 == 0 or i == 0:
            print(f"  [{i+1}/{len(pairs)}] {inp_path.stem}: "
                  f"LR {inp.shape} -> HR {tgt.shape} (x{scale_h:.0f}) "
                  f"range [{inp.min():.0f},{inp.max():.0f}] -> [{tgt.min():.0f},{tgt.max():.0f}]"
                  f"{'  EXCEEDS' if input_exceeds_gt else ''}")

    # Summary statistics
    report['summary'] = {
        'input': {k: {'min': min(v), 'max': max(v), 'mean': np.mean(v)}
                  for k, v in all_input_stats.items()},
        'target': {k: {'min': min(v), 'max': max(v), 'mean': np.mean(v)}
                   for k, v in all_target_stats.items()},
        'num_exceeds_gt': sum(1 for p in report['pair_analysis'] if p['input_exceeds_gt_range']),
        'unique_input_shapes': list(set(str(s['shape']) for s in report['input_stats'])),
        'unique_target_shapes': list(set(str(s['shape']) for s in report['target_stats'])),
    }

    # Save report
    report_path = output_dir / 'dataset_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved: {report_path}")

    # Save CSV
    import csv
    csv_path = output_dir / 'dataset_statistics.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"CSV saved:    {csv_path}")

    # Generate histograms
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        hist_dir = output_dir / 'histograms'
        hist_dir.mkdir(exist_ok=True)

        # Sample a few pairs for histograms
        sample_pairs = pairs[:min(5, len(pairs))]
        for inp_path, tgt_path in sample_pairs:
            inp = load_image(inp_path).flatten()
            tgt = load_image(tgt_path).flatten()

            fig, axes = plt.subplots(1, 3, figsize=(15, 4))

            axes[0].hist(inp, bins=100, alpha=0.7, label='Input', color='red')
            axes[0].hist(tgt, bins=100, alpha=0.7, label='GT', color='blue')
            axes[0].set_title(f'Intensity Distribution: {inp_path.stem}')
            axes[0].legend()

            from scipy.ndimage import zoom as sp_zoom
            scale = tgt_path and load_image(tgt_path).shape[0] // load_image(inp_path).shape[0]
            if scale and scale > 1:
                inp_up = sp_zoom(load_image(inp_path), scale, order=3)
                diff = inp_up.flatten() - load_image(tgt_path).flatten()
                axes[1].hist(diff, bins=100, alpha=0.7, color='green')
                axes[1].set_title('Noise Residual')

            from scipy.ndimage import sobel
            grad = np.sqrt(sobel(load_image(tgt_path), 0)**2 + sobel(load_image(tgt_path), 1)**2)
            axes[2].hist(grad.flatten(), bins=100, alpha=0.7, color='purple')
            axes[2].set_title('Gradient Magnitude (GT)')

            plt.tight_layout()
            plt.savefig(hist_dir / f'{inp_path.stem}_histograms.png', dpi=100)
            plt.close()

        print(f"Histograms:   {hist_dir}")

    except ImportError as e:
        print(f"Skipping histograms (missing dependency: {e})")

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"DATASET SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total pairs:       {len(pairs)}")
    print(f"Input shapes:      {report['summary']['unique_input_shapes']}")
    print(f"Target shapes:     {report['summary']['unique_target_shapes']}")
    print(f"Input range:       [{report['summary']['input']['min']['min']:.1f}, "
          f"{report['summary']['input']['max']['max']:.1f}]")
    print(f"Target range:      [{report['summary']['target']['min']['min']:.1f}, "
          f"{report['summary']['target']['max']['max']:.1f}]")
    print(f"Exceeds GT range:  {report['summary']['num_exceeds_gt']}/{len(pairs)} images")
    print(f"{'=' * 60}")


def main():
    parser = argparse.ArgumentParser(description='Dataset Audit for KLA Image Restoration')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to dataset directory')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Output directory for reports')
    args = parser.parse_args()

    audit_dataset(args.data_dir, args.output_dir)


if __name__ == '__main__':
    main()
