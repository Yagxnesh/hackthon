"""
Evaluation metrics for image restoration.
PSNR, SSIM, LPIPS, MAE, RMSE, Edge Preservation Score, Gradient Similarity.
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional


def compute_psnr(pred: np.ndarray, target: np.ndarray,
                 data_range: float = 255.0) -> float:
    """
    Compute Peak Signal-to-Noise Ratio (PSNR).

    Args:
        pred: Predicted image
        target: Ground truth image
        data_range: The data range of the images

    Returns:
        PSNR value in dB
    """
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return 100.0
    return 10 * np.log10(data_range ** 2 / mse)


def compute_ssim(pred: np.ndarray, target: np.ndarray,
                 data_range: float = 255.0) -> float:
    """
    Compute Structural Similarity Index (SSIM).
    Uses scikit-image if available, falls back to manual implementation.
    """
    try:
        from skimage.metrics import structural_similarity
        return structural_similarity(pred, target, data_range=data_range)
    except ImportError:
        # Manual implementation
        C1 = (0.01 * data_range) ** 2
        C2 = (0.03 * data_range) ** 2

        mu_pred = pred.mean()
        mu_target = target.mean()
        sigma_pred = pred.std()
        sigma_target = target.std()
        sigma_cross = np.mean((pred - mu_pred) * (target - mu_target))

        ssim = ((2 * mu_pred * mu_target + C1) * (2 * sigma_cross + C2)) / \
               ((mu_pred ** 2 + mu_target ** 2 + C1) * (sigma_pred ** 2 + sigma_target ** 2 + C2))
        return float(ssim)


def compute_lpips(pred: np.ndarray, target: np.ndarray,
                  lpips_model=None, device=None) -> float:
    """
    Compute LPIPS (Learned Perceptual Image Patch Similarity).
    Handles grayscale by replicating to 3 channels.

    Args:
        pred: Predicted image (H, W), range [0, 255]
        target: Ground truth image (H, W), range [0, 255]
        lpips_model: Pre-loaded LPIPS model (optional)
        device: torch device

    Returns:
        LPIPS value (lower is better)
    """
    try:
        import lpips as lpips_lib

        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if lpips_model is None:
            lpips_model = lpips_lib.LPIPS(net='alex', verbose=False).to(device)

        # Normalize to [-1, 1]
        pred_norm = pred.astype(np.float32) / 127.5 - 1.0
        target_norm = target.astype(np.float32) / 127.5 - 1.0

        # Convert to tensor (1, 1, H, W)
        pred_t = torch.from_numpy(pred_norm).unsqueeze(0).unsqueeze(0).to(device)
        target_t = torch.from_numpy(target_norm).unsqueeze(0).unsqueeze(0).to(device)

        # Replicate grayscale to 3 channels for LPIPS network
        pred_t = pred_t.expand(-1, 3, -1, -1)
        target_t = target_t.expand(-1, 3, -1, -1)

        with torch.no_grad():
            score = lpips_model(pred_t, target_t)

        return score.item()

    except ImportError:
        return -1.0  # LPIPS not available


def compute_mae(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute Mean Absolute Error."""
    return np.mean(np.abs(pred.astype(np.float64) - target.astype(np.float64)))


def compute_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute Root Mean Squared Error."""
    return np.sqrt(np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2))


def compute_edge_preservation(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Compute edge preservation score using Sobel gradients.
    Measures correlation between gradient magnitudes of pred and target.
    """
    try:
        from scipy.ndimage import sobel
    except ImportError:
        return -1.0

    # Compute gradient magnitudes
    pred_gx = sobel(pred.astype(np.float64), axis=0)
    pred_gy = sobel(pred.astype(np.float64), axis=1)
    pred_grad = np.sqrt(pred_gx ** 2 + pred_gy ** 2)

    target_gx = sobel(target.astype(np.float64), axis=0)
    target_gy = sobel(target.astype(np.float64), axis=1)
    target_grad = np.sqrt(target_gx ** 2 + target_gy ** 2)

    # Pearson correlation
    pred_flat = pred_grad.flatten()
    target_flat = target_grad.flatten()

    corr = np.corrcoef(pred_flat, target_flat)[0, 1]
    return float(corr) if not np.isnan(corr) else 0.0


def compute_gradient_similarity(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Compute gradient similarity measure.
    Compares local gradient structures between pred and target.
    """
    try:
        from scipy.ndimage import sobel
    except ImportError:
        return -1.0

    pred_gx = sobel(pred.astype(np.float64), axis=0)
    pred_gy = sobel(pred.astype(np.float64), axis=1)
    target_gx = sobel(target.astype(np.float64), axis=0)
    target_gy = sobel(target.astype(np.float64), axis=1)

    c = 170  # Stability constant

    gs_x = (2 * pred_gx * target_gx + c) / (pred_gx ** 2 + target_gx ** 2 + c)
    gs_y = (2 * pred_gy * target_gy + c) / (pred_gy ** 2 + target_gy ** 2 + c)

    gs = np.mean(gs_x * gs_y)
    return float(gs)


def compute_all_metrics(pred: np.ndarray, target: np.ndarray,
                        data_range: float = 255.0,
                        lpips_model=None, device=None) -> dict:
    """
    Compute all metrics for a single image pair.

    Args:
        pred: Predicted/restored image (H, W)
        target: Ground truth image (H, W)
        data_range: Data range for PSNR/SSIM
        lpips_model: Pre-loaded LPIPS model
        device: torch device

    Returns:
        Dictionary with all metric values
    """
    metrics = {
        'psnr': compute_psnr(pred, target, data_range),
        'ssim': compute_ssim(pred, target, data_range),
        'lpips': compute_lpips(pred, target, lpips_model, device),
        'mae': compute_mae(pred, target),
        'rmse': compute_rmse(pred, target),
        'edge_preservation': compute_edge_preservation(pred, target),
        'gradient_similarity': compute_gradient_similarity(pred, target),
    }
    return metrics
