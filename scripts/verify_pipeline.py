import os
import torch
import numpy as np
import yaml
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.restoration_model import build_model
from models.losses import build_loss
from data.dataset import RestorationDataset
from data.preprocessing import RobustNormalizer
from torch.utils.data import DataLoader

def verify_pipeline():
    print("=== Pipeline Verification Test ===")
    
    # 1. Setup Data
    config_path = PROJECT_ROOT / "configs" / "train.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    data_cfg = config.get('data', {})
    normalizer = RobustNormalizer(
        method=data_cfg.get('normalization', 'percentile'),
        percentile_low=data_cfg.get('percentile_low', 0.5),
        percentile_high=data_cfg.get('percentile_high', 99.5),
    )
    
    # Use a small number of samples from the training set
    dataset = RestorationDataset(
        data_dir=data_cfg.get('train_dir', 'data/raw/train'),
        patch_size=128,
        augment=False,
        normalizer=normalizer,
    )
    
    # Take a batch of 4
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    batch = next(iter(loader))
    
    inp = batch['input']
    target = batch['target']
    
    print("\n[Target Scale & Input Analysis]")
    print(f"Input Min:  {inp.min().item():.4f}")
    print(f"Input Max:  {inp.max().item():.4f}")
    print(f"Input Mean: {inp.mean().item():.4f}")
    print(f"Input Std:  {inp.std().item():.4f}")
    
    print(f"Target Min:  {target.min().item():.4f}")
    print(f"Target Max:  {target.max().item():.4f}")
    print(f"Target Mean: {target.mean().item():.4f}")
    print(f"Target Std:  {target.std().item():.4f}")
    
    if target.min() < -0.1 or target.max() > 1.1:
        print("WARNING: Target scale is not [0, 1]. This will break the model.")
        
    # 2. Setup Model & Loss
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(config).to(device)
    criterion = build_loss(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    inp = inp.to(device)
    target = target.to(device)
    
    model.train()
    
    # Forward pass 1
    output = model(inp)
    
    print("\n[Output Activation Analysis]")
    print(f"Model Output Min: {output.min().item():.4f}")
    print(f"Model Output Max: {output.max().item():.4f}")
    if output.min() < -0.1 or output.max() > 1.1:
        print("INFO: Output activation is unconstrained (not strictly [0, 1]).")
        print("This is normal for NAFNet variants as they often omit Sigmoid for better gradient flow.")
    else:
        print("INFO: Output activation appears constrained.")
        
    # Loss Magnitudes
    losses = criterion(output, target, inp)
    print("\n[Loss Magnitude Analysis - Iteration 1]")
    for k, v in losses.items():
        print(f"  {k}: {v.item():.6f}")
        
    # 3. Overfit Test
    print("\n[Overfit Test - 200 iterations on this batch]")
    for i in range(200):
        optimizer.zero_grad()
        output = model(inp)
        losses = criterion(output, target, inp)
        loss = losses['total']
        loss.backward()
        optimizer.step()
        
        if (i+1) % 50 == 0:
            # Calculate approx PSNR on batch
            mse = torch.mean((output.detach() - target)**2).item()
            psnr = 20 * np.log10(1.0 / np.sqrt(max(mse, 1e-8)))
            print(f"  Iter {i+1:03d} | Loss: {loss.item():.4f} | PSNR: {psnr:.2f} dB")
            
    # Final check
    final_mse = torch.mean((output.detach() - target)**2).item()
    final_psnr = 20 * np.log10(1.0 / np.sqrt(max(final_mse, 1e-8)))
    if final_psnr > 30.0:
        print("\nSUCCESS: Model successfully overfits the mini-batch (PSNR > 30). Pipeline is healthy.")
    else:
        print(f"\nWARNING: Model failed to overfit (Final PSNR: {final_psnr:.2f}). There may be a bug.")
        
if __name__ == "__main__":
    verify_pipeline()
