import os
import sys
import time
import json
from pathlib import Path
import numpy as np
import torch
import cv2

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.restoration_model import build_model
from training.train import load_config
from data.preprocessing import RobustNormalizer

def benchmark(model, device, runs=100, warmup=20):
    print(f"Warming up for {warmup} runs...")
    
    # Model-only latency
    dummy_input = torch.randn(1, 1, 128, 128, device=device)
    model.eval()
    
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_input)
            
    print(f"Benchmarking model-only latency for {runs} runs...")
    latencies = []
    
    # CUDA sync is required for accurate timing
    with torch.no_grad():
        for _ in range(runs):
            if device.type == 'cuda': torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(dummy_input)
            if device.type == 'cuda': torch.cuda.synchronize()
            end = time.perf_counter()
            latencies.append((end - start) * 1000) # ms
            
    # End-to-end latency (including CPU-GPU transfer and preprocessing)
    print(f"Benchmarking end-to-end latency for {runs} runs...")
    e2e_latencies = []
    normalizer = RobustNormalizer(method='percentile')
    
    dummy_image = np.random.randint(0, 255, (128, 128), dtype=np.uint8)
    
    with torch.no_grad():
        for _ in range(runs):
            if device.type == 'cuda': torch.cuda.synchronize()
            start = time.perf_counter()
            
            # Preprocess
            img_normalized = normalizer.normalize(dummy_image)
            tensor_input = torch.from_numpy(img_normalized).float().unsqueeze(0).unsqueeze(0)
            tensor_input = tensor_input.to(device)
            
            # Model
            output = model(tensor_input)
            
            # Postprocess
            out_img = output.squeeze().cpu().numpy()
            out_img = np.clip(out_img * 255, 0, 255).astype(np.uint8)
            
            if device.type == 'cuda': torch.cuda.synchronize()
            end = time.perf_counter()
            e2e_latencies.append((end - start) * 1000) # ms
            
    return latencies, e2e_latencies

def report_stats(name, latencies):
    latencies = np.array(latencies)
    mean = np.mean(latencies)
    median = np.median(latencies)
    p95 = np.percentile(latencies, 95)
    p99 = np.percentile(latencies, 99)
    throughput = 1000.0 / mean
    
    print(f"\n{name} Benchmark:")
    print(f"  Mean:   {mean:.2f} ms")
    print(f"  Median: {median:.2f} ms")
    print(f"  P95:    {p95:.2f} ms")
    print(f"  P99:    {p99:.2f} ms")
    print(f"  Throughput: {throughput:.2f} FPS")
    
    return {
        'mean_ms': mean,
        'median_ms': median,
        'p95_ms': p95,
        'p99_ms': p99,
        'throughput_fps': throughput
    }

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = load_config('configs/train.yaml')
    model = build_model(config).to(device)
    
    ckpt_path = 'results/final_training_gpu/best_combined.pt'
    if not os.path.exists(ckpt_path):
        ckpt_path = 'results/final_training_gpu/latest.pt'
        
    if os.path.exists(ckpt_path):
        print(f"Loading {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
        else:
            model.load_state_dict(ckpt)
            
    print(f"\n=========================================")
    print(f"Speed Benchmark (Batch Size 1)")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
    print(f"Precision: Float32")
    print(f"Input/Output Resolution: 128x128")
    print(f"=========================================")
    
    model_latencies, e2e_latencies = benchmark(model, device)
    
    model_stats = report_stats("Model-Only Latency", model_latencies)
    e2e_stats = report_stats("End-to-End Latency", e2e_latencies)
    
    # Save results
    out_dir = Path('results/final_training_gpu')
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'speed_benchmark.json', 'w') as f:
        json.dump({
            'model_only': model_stats,
            'end_to_end': e2e_stats,
            'metadata': {
                'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None',
                'resolution': '128x128',
                'batch_size': 1
            }
        }, f, indent=2)
        
    print(f"\nSaved benchmark results to {out_dir / 'speed_benchmark.json'}")

if __name__ == '__main__':
    main()
