import os
import sys
import glob
import time
from pathlib import Path
import pandas as pd
import torch

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.restoration_model import build_model
from training.train import load_config, create_dataloaders
from training.validate import validate
from evaluation.benchmark import count_parameters

def main():
    print(f"{'='*60}")
    print("Evaluating all checkpoints in results/final_training_gpu/")
    print(f"{'='*60}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = load_config('configs/train.yaml')

    output_dir = Path('results/final_training_gpu')
    checkpoints = list(output_dir.glob('*.pt'))

    if not checkpoints:
        print("No checkpoints found!")
        return

    # Prepare data
    print("Loading datasets...")
    _, val_loader, val_ood_loader = create_dataloaders(config)

    # Initialize model
    print("Building model...")
    model = build_model(config).to(device)
    total_params, _ = count_parameters(model)

    results = []

    for ckpt_path in checkpoints:
        print(f"\nEvaluating {ckpt_path.name}...")
        try:
            ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
            if 'model_state_dict' in ckpt:
                model.load_state_dict(ckpt['model_state_dict'])
                epoch = ckpt.get('epoch', -1)
            else:
                model.load_state_dict(ckpt)
                epoch = -1
        except Exception as e:
            print(f"Failed to load {ckpt_path.name}: {e}")
            continue

        model.eval()

        # ID Val
        print("  Running ID validation...")
        id_metrics = validate(model, val_loader, device, use_amp=True)

        # OOD Val
        ood_metrics = {'psnr': -1.0, 'ssim': -1.0, 'lpips': -1.0}
        if val_ood_loader:
            print("  Running OOD validation...")
            ood_metrics = validate(model, val_ood_loader, device, use_amp=True)

        # Get size
        size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)

        res = {
            'checkpoint': ckpt_path.name,
            'epoch': epoch,
            'ID_PSNR': id_metrics['psnr'],
            'ID_SSIM': id_metrics['ssim'],
            'ID_LPIPS': id_metrics.get('lpips', -1.0),
            'OOD_PSNR': ood_metrics.get('psnr', -1.0),
            'OOD_SSIM': ood_metrics.get('ssim', -1.0),
            'OOD_LPIPS': ood_metrics.get('lpips', -1.0),
            'model_size': size_mb,
            'parameters': total_params
        }
        results.append(res)
        print(f"  ID PSNR: {res['ID_PSNR']:.2f} | OOD PSNR: {res['OOD_PSNR']:.2f}")

    df = pd.DataFrame(results)
    out_csv = output_dir / 'model_selection.csv'
    df.to_csv(out_csv, index=False)
    print(f"\nSaved model selection metrics to {out_csv}")

if __name__ == '__main__':
    main()
