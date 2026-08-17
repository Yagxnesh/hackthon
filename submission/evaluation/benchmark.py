"""
Benchmark script for model speed and efficiency.
Measures inference time, FLOPs, parameter count, and checkpoint size.
"""

import os
import sys
import time
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.cuda.amp import autocast

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.restoration_model import build_model


def count_parameters(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def measure_inference_time(model, input_size=(1, 1, 256, 256), device='cuda',
                           warmup=10, repeats=50, use_amp=True):
    """Measure average inference time."""
    model = model.to(device)
    model.eval()

    x = torch.randn(*input_size, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            with autocast(enabled=use_amp and device == 'cuda'):
                _ = model(x)
    if device == 'cuda':
        torch.cuda.synchronize()

    # Measure
    times = []
    with torch.no_grad():
        for _ in range(repeats):
            if device == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            with autocast(enabled=use_amp and device == 'cuda'):
                _ = model(x)
            if device == 'cuda':
                torch.cuda.synchronize()
            end = time.perf_counter()
            times.append(end - start)

    return {
        'mean_ms': np.mean(times) * 1000,
        'std_ms': np.std(times) * 1000,
        'min_ms': np.min(times) * 1000,
        'max_ms': np.max(times) * 1000,
        'median_ms': np.median(times) * 1000,
    }


def estimate_flops(model, input_size=(1, 1, 256, 256)):
    """Estimate FLOPs using torch profiler or manual calculation."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        x = torch.randn(*input_size)
        with FlopCounterMode(display=False) as flop_counter:
            model(x)
        total_flops = flop_counter.get_total_flops()
        return total_flops
    except (ImportError, Exception):
        # Rough estimation based on parameter count
        total_params = sum(p.numel() for p in model.parameters())
        H, W = input_size[2], input_size[3]
        # Approximate: 2 FLOPs per parameter per spatial position
        return total_params * H * W * 2


def benchmark(config=None):
    """Run full benchmark."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = build_model(config)
    total_params, trainable_params = count_parameters(model)

    print(f"{'=' * 60}")
    print(f"SemiNAFNet Benchmark")
    print(f"{'=' * 60}")
    print(f"Device:             {device}")
    print(f"Total params:       {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"Trainable params:   {trainable_params:,}")

    # Model size
    temp_path = 'temp_model.pt'
    torch.save(model.state_dict(), temp_path)
    model_size_mb = os.path.getsize(temp_path) / (1024 * 1024)
    os.remove(temp_path)
    print(f"Checkpoint size:    {model_size_mb:.1f} MB")

    # Inference times for different input sizes
    test_sizes = [
        (1, 1, 128, 128),  # 128→256
        (1, 1, 256, 256),  # 256→512
    ]

    for size in test_sizes:
        print(f"\nInput size: {size[2]}×{size[3]}")

        # GPU
        if device == 'cuda':
            times = measure_inference_time(model, size, 'cuda', use_amp=True)
            print(f"  GPU (AMP):    {times['mean_ms']:.1f} ± {times['std_ms']:.1f} ms")

            times_fp32 = measure_inference_time(model, size, 'cuda', use_amp=False)
            print(f"  GPU (FP32):   {times_fp32['mean_ms']:.1f} ± {times_fp32['std_ms']:.1f} ms")

        # CPU
        times_cpu = measure_inference_time(model, size, 'cpu', warmup=3, repeats=10, use_amp=False)
        print(f"  CPU:          {times_cpu['mean_ms']:.1f} ± {times_cpu['std_ms']:.1f} ms")

    # FLOPs
    flops = estimate_flops(model, (1, 1, 256, 256))
    print(f"\nEstimated FLOPs (256×256 input): {flops/1e9:.2f} GFLOPs")

    print(f"\n{'=' * 60}")

    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'model_size_mb': model_size_mb,
        'estimated_gflops': flops / 1e9,
    }


def main():
    parser = argparse.ArgumentParser(description='Benchmark SemiNAFNet')
    parser.add_argument('--config', type=str, default=None, help='Config file path')
    args = parser.parse_args()

    config = None
    if args.config:
        import yaml
        with open(args.config) as f:
            config = yaml.safe_load(f)

    benchmark(config)


if __name__ == '__main__':
    main()
