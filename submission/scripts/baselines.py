"""
Baselines for semiconductor image restoration.
Implements classical image processing baselines to benchmark the neural network.
"""

import sys
import os
import time
import argparse
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import compute_all_metrics


class ClassicalBaselines:
    """Implementations of non-deep learning restoration baselines."""
    
    @staticmethod
    def bicubic(img, scale=2):
        """Pure bicubic upsampling (no denoising)."""
        h, w = img.shape
        return cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
        
    @staticmethod
    def gaussian_bicubic(img, scale=2, sigma=1.0):
        """Gaussian blur (denoising) + Bicubic upsampling."""
        denoised = cv2.GaussianBlur(img, (0, 0), sigma)
        return ClassicalBaselines.bicubic(denoised, scale)
        
    @staticmethod
    def median_bicubic(img, scale=2, ksize=3):
        """Median filter (good for salt&pepper/speckle) + Bicubic."""
        # Median filter requires uint8 or float32 in OpenCV
        img_f = img.astype(np.float32)
        denoised = cv2.medianBlur(img_f, ksize)
        return ClassicalBaselines.bicubic(denoised, scale)
        
    @staticmethod
    def bilateral_bicubic(img, scale=2, d=5, sigma_color=0.1, sigma_space=1.0):
        """Bilateral filter (edge-preserving) + Bicubic."""
        # Bilateral requires float32 or uint8
        img_f = img.astype(np.float32)
        denoised = cv2.bilateralFilter(img_f, d, sigma_color, sigma_space)
        return ClassicalBaselines.bicubic(denoised, scale)
        
    @staticmethod
    def nlm_bicubic(img, scale=2, h=0.1):
        """Non-Local Means (SOTA classical denoiser) + Bicubic."""
        # FastNlMeansDenoising expects uint8
        if img.dtype != np.uint8:
            img_min, img_max = img.min(), img.max()
            img_u8 = ((img - img_min) / (img_max - img_min) * 255).astype(np.uint8)
            denoised_u8 = cv2.fastNlMeansDenoising(img_u8, None, h=h*255, templateWindowSize=7, searchWindowSize=21)
            denoised = denoised_u8.astype(np.float32) / 255.0 * (img_max - img_min) + img_min
        else:
            denoised = cv2.fastNlMeansDenoising(img, None, h=h, templateWindowSize=7, searchWindowSize=21)
            
        return ClassicalBaselines.bicubic(denoised, scale)


def run_baselines(input_dir, target_dir, output_dir, scale=2):
    """Run all baselines on a dataset and compute metrics."""
    input_path = Path(input_dir)
    target_path = Path(target_dir)
    
    exts = {'.png', '.tif', '.tiff', '.npy'}
    inputs = {f.stem: f for f in input_path.iterdir() if f.suffix.lower() in exts}
    targets = {f.stem: f for f in target_path.iterdir() if f.suffix.lower() in exts}
    
    pairs = [(inputs[stem], targets[stem]) for stem in set(inputs.keys()) & set(targets.keys())]
    
    if not pairs:
        print("No paired images found.")
        return
        
    print(f"Found {len(pairs)} pairs. Running classical baselines...")
    
    methods = {
        'Bicubic': lambda x: ClassicalBaselines.bicubic(x, scale),
        'Gaussian+Bicubic': lambda x: ClassicalBaselines.gaussian_bicubic(x, scale, sigma=1.0),
        'Median+Bicubic': lambda x: ClassicalBaselines.median_bicubic(x, scale, ksize=3),
        'Bilateral+Bicubic': lambda x: ClassicalBaselines.bilateral_bicubic(x, scale, d=5, sigma_color=0.05, sigma_space=2.0),
        'NLM+Bicubic': lambda x: ClassicalBaselines.nlm_bicubic(x, scale, h=0.05),
    }
    
    results = {m: {'psnr': [], 'ssim': [], 'time': []} for m in methods}
    
    # Pre-load LPIPS
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        import lpips as lpips_lib
        lpips_model = lpips_lib.LPIPS(net='alex', verbose=False).to(device)
    except ImportError:
        lpips_model = None
    
    for i, (inp_p, tgt_p) in enumerate(pairs):
        # Load
        if inp_p.suffix == '.npy':
            inp = np.load(inp_p).astype(np.float32)
            tgt = np.load(tgt_p).astype(np.float32)
        else:
            inp = np.array(Image.open(inp_p)).astype(np.float32)
            tgt = np.array(Image.open(tgt_p)).astype(np.float32)
            
        if inp.ndim == 3: inp = inp.mean(axis=2)
        if tgt.ndim == 3: tgt = tgt.mean(axis=2)
        
        # Normalize to [0, 1] for processing
        inp_max = max(inp.max(), 1.0)
        tgt_max = max(tgt.max(), 1.0)
        inp_norm = inp / inp_max
        tgt_norm = tgt / tgt_max
        
        for name, func in methods.items():
            start_time = time.time()
            pred = func(inp_norm)
            elapsed = time.time() - start_time
            
            # Determine data range for metrics (1.0 or 255.0)
            data_range = 1.0 if tgt.max() <= 1.0 else 255.0
            
            # Compute metrics
            metrics = compute_all_metrics(pred, tgt, data_range=data_range, lpips_model=lpips_model, device=device)
            results[name]['psnr'].append(metrics['psnr'])
            results[name]['ssim'].append(metrics['ssim'])
            results[name]['time'].append(elapsed)
            
    print("\nBaseline Results:")
    print("-" * 50)
    print(f"{'Method':<20} | {'PSNR':<8} | {'SSIM':<8} | {'Time (ms)':<10}")
    print("-" * 50)
    for name in methods:
        avg_psnr = np.mean(results[name]['psnr'])
        avg_ssim = np.mean(results[name]['ssim'])
        avg_time = np.mean(results[name]['time']) * 1000
        print(f"{name:<20} | {avg_psnr:.2f}     | {avg_ssim:.4f}   | {avg_time:.1f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', default='data/raw/val/input')
    parser.add_argument('--target_dir', default='data/raw/val/target')
    parser.add_argument('--scale', type=int, default=2)
    args = parser.parse_args()
    
    run_baselines(args.input_dir, args.target_dir, 'results/baselines', args.scale)
