import os
import sys
import time
import math
import torch
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.restoration_model import build_model
import yaml

def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main():
    print(f"{'='*50}")
    print("MODEL GPU SMOKE TEST")
    print(f"{'='*50}")

    if not torch.cuda.is_available():
        print("ERROR: CUDA is NOT available. Smoke test failed.")
        sys.exit(1)

    device = torch.device('cuda')
    print(f"Device: {device} ({torch.cuda.get_device_name(0)})")

    # Load model
    print("Building SemiNAFNet model...")
    config = load_config('configs/train.yaml')
    model = build_model(config).to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Verify model is on CUDA
    is_cuda = next(model.parameters()).is_cuda
    print(f"Model is on CUDA: {is_cuda}")
    if not is_cuda:
        print("ERROR: Model failed to move to CUDA.")
        sys.exit(1)

    # Synthetic tensor matching expected input (Batch=8, C=1, H=128, W=128)
    batch_size = 8
    input_size = (batch_size, 1, 128, 128)
    print(f"\nCreating synthetic input tensor {input_size} on {device}...")
    x = torch.rand(*input_size, device=device)

    is_tensor_cuda = x.is_cuda
    print(f"Input is on CUDA: {is_tensor_cuda}")
    if not is_tensor_cuda:
        print("ERROR: Input tensor failed to move to CUDA.")
        sys.exit(1)

    # Warmup
    print("\nPerforming warmup...")
    with torch.no_grad():
        for _ in range(5):
            _ = model(x)
    torch.cuda.synchronize()

    # Timed forward pass
    print("Performing timed forward pass...")
    start_time = time.perf_counter()
    with torch.no_grad():
        output = model(x)
    torch.cuda.synchronize()
    end_time = time.perf_counter()

    latency_ms = (end_time - start_time) * 1000

    # Verify output
    has_nan = torch.isnan(output).any().item()
    has_inf = torch.isinf(output).any().item()

    print(f"\nResults:")
    print(f"Output shape: {output.shape}")
    print(f"Has NaN: {has_nan}")
    print(f"Has Inf: {has_inf}")
    print(f"GPU Inference Latency: {latency_ms:.2f} ms")

    allocated = torch.cuda.memory_allocated() / (1024**2)
    reserved = torch.cuda.memory_reserved() / (1024**2)
    print(f"GPU Memory Allocated: {allocated:.2f} MB")
    print(f"GPU Memory Reserved:  {reserved:.2f} MB")

    if has_nan or has_inf:
        print("\nERROR: Model output contains NaN or Inf.")
        sys.exit(1)

    if output.shape != (batch_size, 1, 256, 256):
        print(f"\nERROR: Unexpected output shape. Expected {(batch_size, 1, 256, 256)}.")
        sys.exit(1)

    print(f"\n{'='*50}")
    print("ALL TESTS PASSED")

if __name__ == "__main__":
    main()
