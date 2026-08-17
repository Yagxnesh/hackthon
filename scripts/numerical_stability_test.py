import sys
import os
from pathlib import Path
import yaml
import torch
from torch.utils.data import DataLoader
import math

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.restoration_model import build_model
from models.losses import build_loss
from data.dataset import RestorationDataset
from data.preprocessing import RobustNormalizer
from data.augmentation import RestorationAugmenter

def test_stability(amp_enabled: bool, clip_grad: bool):
    print(f"\n==============================================")
    print(f"TESTING: AMP={amp_enabled} | ClipGrad={clip_grad}")
    print(f"==============================================")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    with open('configs/train.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    model = build_model(config).to(device)
    
    chkpt_path = Path('results/final_training_gpu/recovery/epoch_0035_recovery.pt')
    state = torch.load(chkpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state['model_state_dict'])
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['training'].get('learning_rate', 1e-3))
    optimizer.load_state_dict(state['optimizer_state_dict'])
    
    criterion = build_loss(config).to(device)
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)
    if 'scaler_state_dict' in state and amp_enabled:
        try:
            scaler.load_state_dict(state['scaler_state_dict'])
        except Exception as e:
            print("Could not load scaler state:", e)
            
    # Load dataset
    data_cfg = config.get('data', {})
    normalizer = RobustNormalizer(percentile_low=0.1, percentile_high=99.9)
    augmenter = RestorationAugmenter()
    
    train_dataset = RestorationDataset(
        data_dir=data_cfg.get('train_dir', 'data/raw/train'),
        patch_size=data_cfg.get('patch_size', 128),
        normalizer=normalizer,
        augmenter=augmenter
    )
    
    # Use deterministic small batch
    torch.manual_seed(42)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=8,
        shuffle=False, 
        num_workers=0
    )
    
    model.train()
    
    for i, batch in enumerate(train_loader):
        if i >= 5: # Just test 5 batches
            break
            
        inputs = batch['input'].to(device)
        targets = batch['target'].to(device)
        
        optimizer.zero_grad()
        
        with torch.amp.autocast('cuda', enabled=amp_enabled):
            preds = model(inputs)
            loss_dict = criterion(preds, targets)
            loss = loss_dict.get('total', sum(loss_dict.values()))
            
        is_finite = math.isfinite(loss.item())
        print(f"Batch {i}: Total Loss = {loss.item():.4f} | Finite? {is_finite}")
        for k,v in loss_dict.items():
            print(f"  - {k}: {v.item():.4f}")
            
        if not is_finite:
            print(">>> FATAL: NaN/Inf detected in forward pass! Stopping test.")
            return False
            
        scaler.scale(loss).backward()
        
        if amp_enabled:
            scaler.unscale_(optimizer)
            
        # Manually calculate gradient norm to see explosion
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float('inf'))
        print(f"  - Grad Norm Before Clip: {total_norm.item():.2f}")
        
        if not math.isfinite(total_norm.item()):
            print(">>> FATAL: NaN/Inf detected in gradients! Stopping test.")
            return False
            
        if clip_grad:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            clipped_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float('inf'))
            print(f"  - Grad Norm After Clip: {clipped_norm.item():.2f}")
            
        if amp_enabled:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
            
    print(">>> TEST PASSED.")
    return True

if __name__ == '__main__':
    print("Testing FP32 (No AMP), No Clip")
    res3 = test_stability(amp_enabled=False, clip_grad=False)
    print("\nTesting AMP enabled, No Clip")
    res1 = test_stability(amp_enabled=True, clip_grad=False)
    print("\nTesting AMP enabled, Clip")
    res2 = test_stability(amp_enabled=True, clip_grad=True)
