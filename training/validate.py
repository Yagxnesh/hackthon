"""
Validation loop for SemiNAFNet.
Computes PSNR, SSIM, and optionally LPIPS on the validation set.
"""

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
import numpy as np
from typing import Optional


def compute_psnr(pred: torch.Tensor, target: torch.Tensor,
                 data_range: float = 1.0) -> float:
    """Compute PSNR between prediction and target."""
    mse = F.mse_loss(pred, target).item()
    if mse < 1e-10:
        return 100.0
    psnr = 10 * np.log10(data_range ** 2 / mse)
    return psnr


def compute_ssim_simple(pred: torch.Tensor, target: torch.Tensor,
                        data_range: float = 1.0) -> float:
    """
    Compute SSIM using a simple sliding window approach.
    For more accurate SSIM, use skimage in the metrics module.
    """
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    # Use average pooling as a simple local mean estimator
    kernel_size = 11
    pad = kernel_size // 2

    mu_pred = F.avg_pool2d(pred, kernel_size, stride=1, padding=pad)
    mu_target = F.avg_pool2d(target, kernel_size, stride=1, padding=pad)

    mu_pred_sq = mu_pred ** 2
    mu_target_sq = mu_target ** 2
    mu_cross = mu_pred * mu_target

    sigma_pred_sq = F.avg_pool2d(pred ** 2, kernel_size, stride=1, padding=pad) - mu_pred_sq
    sigma_target_sq = F.avg_pool2d(target ** 2, kernel_size, stride=1, padding=pad) - mu_target_sq
    sigma_cross = F.avg_pool2d(pred * target, kernel_size, stride=1, padding=pad) - mu_cross

    ssim_map = ((2 * mu_cross + C1) * (2 * sigma_cross + C2)) / \
               ((mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2))

    return ssim_map.mean().item()


@torch.no_grad()
def validate(model, val_loader, device, use_amp: bool = True) -> dict:
    """
    Run validation and compute metrics.

    Args:
        model: The restoration model
        val_loader: Validation dataloader
        device: torch.device
        use_amp: Whether to use automatic mixed precision

    Returns:
        Dictionary with average metrics: psnr, ssim, lpips
    """
    model.eval()

    psnr_list = []
    ssim_list = []

    for batch in val_loader:
        inp = batch['input'].to(device, non_blocking=True)
        target = batch['target'].to(device, non_blocking=True)

        with autocast(enabled=use_amp):
            output = model(inp)

        # Clamp output to valid range for metric computation
        output_clamped = output.float().clamp(0, 1)
        target_float = target.float().clamp(0, 1)

        # Per-image metrics
        for i in range(output_clamped.shape[0]):
            psnr = compute_psnr(output_clamped[i], target_float[i])
            ssim = compute_ssim_simple(output_clamped[i].unsqueeze(0),
                                       target_float[i].unsqueeze(0))
            psnr_list.append(psnr)
            ssim_list.append(ssim)

    metrics = {
        'psnr': np.mean(psnr_list) if psnr_list else 0.0,
        'ssim': np.mean(ssim_list) if ssim_list else 0.0,
        'lpips': -1.0,  # Computed separately in full evaluation
    }

    return metrics
