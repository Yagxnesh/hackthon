import os
import sys
import time
import math
import yaml
import torch
import torch.nn as nn
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.restoration_model import build_model
from models.losses import build_loss
from training.train import create_dataloaders

def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main():
    print(f"{'='*50}")
    print("TINY TRAINING SMOKE TEST")
    print(f"{'='*50}")

    if not torch.cuda.is_available():
        print("ERROR: CUDA is NOT available. Smoke test failed.")
        sys.exit(1)

    device = torch.device('cuda')
    config = load_config('configs/train.yaml')
    
    # Force batch size for smoke test
    config.setdefault('training', {})['batch_size'] = 8

    print("Loading data...")
    train_loader, _, _ = create_dataloaders(config)

    print("Building model & loss...")
    model = build_model(config).to(device)
    criterion = build_loss(config).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler('cuda')

    print("\nRunning 2 batches...")
    
    times = []
    
    model.train()
    for batch_idx, batch in enumerate(train_loader):
        if batch_idx >= 2:
            break

        start_time = time.perf_counter()

        inp = batch['input'].to(device, non_blocking=True)
        target = batch['target'].to(device, non_blocking=True)

        # Verify device
        assert inp.is_cuda, "Input is not on CUDA"
        assert target.is_cuda, "Target is not on CUDA"
        assert next(model.parameters()).is_cuda, "Model is not on CUDA"

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast('cuda'):
            output = model(inp)
            losses = criterion(output, target, inp)
            loss = losses['total']

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        batch_time = end_time - start_time
        times.append(batch_time)

        loss_val = loss.item()
        
        print(f"Batch {batch_idx+1}: Loss = {loss_val:.4f} | Time = {batch_time*1000:.1f} ms")

        if not math.isfinite(loss_val):
            print("ERROR: Non-finite loss detected.")
            sys.exit(1)

    avg_batch_time = sum(times) / len(times)
    est_epoch_time = avg_batch_time * len(train_loader)
    est_200_epochs = est_epoch_time * 200

    print(f"\n{'='*50}")
    print(f"Average batch time: {avg_batch_time*1000:.1f} ms")
    print(f"Estimated epoch time: {est_epoch_time:.1f} seconds")
    print(f"Estimated 200 epochs: {est_200_epochs / 3600:.2f} hours")
    print(f"GPU Memory Allocated: {torch.cuda.memory_allocated() / (1024**2):.2f} MB")
    print("ALL TESTS PASSED")

if __name__ == "__main__":
    main()
