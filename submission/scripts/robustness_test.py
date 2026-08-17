"""
Robustness evaluation script.
Tests model performance on synthetic out-of-distribution degradations
(e.g., severe speckle noise, contrast changes, blur).
"""

import sys
import os
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.infer import RestorationInference
from models.restoration_model import build_model
from data.preprocessing import RobustNormalizer
from evaluation.metrics import compute_all_metrics


def generate_ood_samples(clean_image, scale=2):
    """Generate various OOD degradations from a clean image."""
    from scipy.ndimage import zoom, gaussian_filter
    
    samples = {}
    
    # 1. Base (In-Distribution approximation)
    blur_base = gaussian_filter(clean_image, sigma=1.0)
    lr_base = zoom(blur_base, 1.0/scale, order=3)
    noise_base = np.random.randn(*lr_base.shape) * np.sqrt(0.02)
    samples['base'] = lr_base * (1 + noise_base)
    
    # 2. Severe Speckle Noise
    noise_severe = np.random.randn(*lr_base.shape) * np.sqrt(0.15)
    samples['severe_speckle'] = lr_base * (1 + noise_severe)
    
    # 3. Severe Gaussian Noise
    noise_gauss = np.random.randn(*lr_base.shape) * 25.0
    samples['severe_gaussian'] = lr_base + noise_gauss
    
    # 4. Severe Blur
    blur_severe = gaussian_filter(clean_image, sigma=3.0)
    samples['severe_blur'] = zoom(blur_severe, 1.0/scale, order=3)
    
    # 5. Low Contrast
    samples['low_contrast'] = lr_base * 0.3
    
    return samples


def test_robustness(weights_path, target_dir):
    """Test model on OOD degradations."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model
    model = build_model()
    if weights_path and os.path.exists(weights_path):
        checkpoint = torch.load(weights_path, map_location='cpu', weights_only=False)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        print("WARNING: Random weights used.")
        
    inferer = RestorationInference(model, device=device)
    normalizer = RobustNormalizer()
    
    # Find one GT image
    target_path = Path(target_dir)
    img_files = list(target_path.glob('*.png')) + list(target_path.glob('*.tif'))
    if not img_files:
        print("No target images found.")
        return
        
    gt_path = img_files[0]
    gt_img = np.array(Image.open(gt_path)).astype(np.float32)
    if gt_img.ndim == 3: gt_img = gt_img.mean(axis=2)
    
    print(f"Testing OOD robustness on: {gt_path.name}")
    
    # Generate OOD samples
    ood_samples = generate_ood_samples(gt_img)
    
    results = {}
    for name, degraded in ood_samples.items():
        # Process
        norm_img = normalizer.normalize(degraded)
        vmin, vmax = normalizer.get_params()
        tensor = torch.from_numpy(norm_img).unsqueeze(0).unsqueeze(0).float()
        
        out_tensor = inferer.restore(tensor, mode='fast')
        out_np = out_tensor.squeeze().cpu().numpy()
        
        restored = normalizer.denormalize(out_np, vmin, vmax)
        
        # Compute metrics
        metrics = compute_all_metrics(restored, gt_img)
        results[name] = metrics
        
    print("\nRobustness Results:")
    print("-" * 50)
    print(f"{'Condition':<18} | {'PSNR':<8} | {'SSIM':<8}")
    print("-" * 50)
    for name, metrics in results.items():
        print(f"{name:<18} | {metrics['psnr']:.2f}     | {metrics['ssim']:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', default='weights/best_model.pt')
    parser.add_argument('--target_dir', default='data/raw/val/target')
    args = parser.parse_args()
    
    test_robustness(args.weights, args.target_dir)
