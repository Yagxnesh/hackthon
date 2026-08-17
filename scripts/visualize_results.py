import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.restoration_model import build_model
from training.train import load_config, create_dataloaders
from evaluation.metrics import compute_psnr, compute_ssim

def generate_visualization(batch, model, device, output_path):
    model.eval()
    with torch.no_grad():
        inp = batch['input'].to(device)
        target = batch['target'].to(device)
        output = model(inp)

        # Generate bicubic baseline
        bicubic = F.interpolate(inp, size=target.shape[2:], mode='bicubic', align_corners=False)

    inp_np = inp[0, 0].cpu().numpy()
    target_np = target[0, 0].cpu().numpy()
    out_np = output[0, 0].cpu().numpy()
    bicubic_np = bicubic[0, 0].cpu().numpy()

    # Clip for display
    out_np = np.clip(out_np, 0, 1)
    bicubic_np = np.clip(bicubic_np, 0, 1)

    diff_map = np.abs(target_np - out_np)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    axes[0].imshow(inp_np, cmap='gray')
    axes[0].set_title("Input")
    
    psnr_bicubic = compute_psnr(bicubic_np * 255, target_np * 255)
    axes[1].imshow(bicubic_np, cmap='gray')
    axes[1].set_title(f"Bicubic\nPSNR: {psnr_bicubic:.2f}")

    psnr_model = compute_psnr(out_np * 255, target_np * 255)
    axes[2].imshow(out_np, cmap='gray')
    axes[2].set_title(f"SemiNAFNet\nPSNR: {psnr_model:.2f}")

    axes[3].imshow(target_np, cmap='gray')
    axes[3].set_title("Ground Truth")

    axes[4].imshow(diff_map, cmap='hot')
    axes[4].set_title("Difference Map")

    for ax in axes:
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def main():
    print("Generating visual comparisons...")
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
            
    _, val_loader, val_ood_loader = create_dataloaders(config)
    
    out_dir = Path('results/final_training_gpu/visualizations')
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for i, batch in enumerate(val_loader):
        if i >= 5: break
        generate_visualization(batch, model, device, out_dir / f'id_val_{i:03d}.png')
        
    if val_ood_loader:
        for i, batch in enumerate(val_ood_loader):
            if i >= 5: break
            generate_visualization(batch, model, device, out_dir / f'ood_val_{i:03d}.png')

    print(f"Visualizations saved to {out_dir}")

if __name__ == '__main__':
    main()
