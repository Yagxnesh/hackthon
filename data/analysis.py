"""
Dataset analysis module.
Reverse-engineers the degradation pipeline from paired data.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, sobel, zoom
from scipy.signal import fftconvolve
from typing import Tuple, Optional


def estimate_noise_stats(degraded: np.ndarray, clean: np.ndarray,
                         scale: int = 2) -> dict:
    """
    Estimate noise statistics from a degraded/clean pair.
    Upsamples degraded to match clean resolution, then analyzes residual.
    """
    # Upsample degraded to GT resolution
    degraded_up = zoom(degraded.astype(np.float64), scale, order=3)

    # Ensure same shape
    h, w = min(degraded_up.shape[0], clean.shape[0]), min(degraded_up.shape[1], clean.shape[1])
    degraded_up = degraded_up[:h, :w]
    clean_crop = clean[:h, :w].astype(np.float64)

    # Residual
    residual = degraded_up - clean_crop

    # Additive noise statistics
    additive_stats = {
        'mean': float(residual.mean()),
        'std': float(residual.std()),
        'skewness': float(_skewness(residual)),
        'kurtosis': float(_kurtosis(residual)),
    }

    # Multiplicative noise check: residual / clean
    # If noise is multiplicative: degraded = clean * noise
    # Then: residual = degraded - clean = clean * (noise - 1)
    # So: residual / clean should have constant statistics
    mask = np.abs(clean_crop) > 1e-6  # Avoid division by zero
    if mask.any():
        mult_residual = np.zeros_like(residual)
        mult_residual[mask] = residual[mask] / clean_crop[mask]
        multiplicative_stats = {
            'mean': float(mult_residual[mask].mean()),
            'std': float(mult_residual[mask].std()),
        }
    else:
        multiplicative_stats = {'mean': 0.0, 'std': 0.0}

    # Signal-dependent noise check
    # Bin pixels by intensity and check noise variance per bin
    nbins = 20
    bins = np.linspace(clean_crop.min(), clean_crop.max(), nbins + 1)
    signal_dependent = []
    for i in range(nbins):
        mask = (clean_crop >= bins[i]) & (clean_crop < bins[i + 1])
        if mask.sum() > 10:
            signal_dependent.append({
                'intensity_center': float((bins[i] + bins[i + 1]) / 2),
                'noise_var': float(residual[mask].var()),
                'noise_std': float(residual[mask].std()),
                'count': int(mask.sum()),
            })

    return {
        'additive': additive_stats,
        'multiplicative': multiplicative_stats,
        'signal_dependent': signal_dependent,
        'is_likely_multiplicative': multiplicative_stats['std'] < additive_stats['std'] * 0.5,
    }


def estimate_blur_kernel(degraded: np.ndarray, clean: np.ndarray,
                         kernel_size: int = 11) -> np.ndarray:
    """
    Estimate the blur kernel using Wiener deconvolution (approximate).
    Returns estimated PSF.
    """
    # Work in frequency domain
    clean_fft = np.fft.fft2(clean.astype(np.float64))
    degraded_fft = np.fft.fft2(degraded.astype(np.float64), s=clean.shape)

    # Wiener filter estimate of H
    eps = 1e-6
    H_est = degraded_fft / (clean_fft + eps)

    # Inverse FFT to get PSF
    psf = np.fft.ifft2(H_est).real

    # Extract center
    center_h, center_w = kernel_size // 2, kernel_size // 2
    psf_crop = np.roll(psf, (center_h, center_w), axis=(0, 1))
    psf_crop = psf_crop[:kernel_size, :kernel_size]

    # Normalize
    psf_crop = psf_crop / (psf_crop.sum() + eps)

    return psf_crop


def estimate_downsampling_factor(degraded: np.ndarray, clean: np.ndarray) -> Tuple[float, float]:
    """Estimate the downsampling factor from image dimensions."""
    scale_h = clean.shape[0] / degraded.shape[0]
    scale_w = clean.shape[1] / degraded.shape[1]
    return scale_h, scale_w


def analyze_dynamic_range(degraded: np.ndarray, clean: np.ndarray) -> dict:
    """Analyze dynamic range mismatch between degraded and clean."""
    return {
        'degraded_range': [float(degraded.min()), float(degraded.max())],
        'clean_range': [float(clean.min()), float(clean.max())],
        'degraded_exceeds_clean': bool(degraded.max() > clean.max() or degraded.min() < clean.min()),
        'range_ratio': float(
            (degraded.max() - degraded.min()) / max(clean.max() - clean.min(), 1e-6)
        ),
    }


def _skewness(x: np.ndarray) -> float:
    """Compute skewness."""
    m = x.mean()
    s = x.std()
    if s < 1e-10:
        return 0.0
    return float(((x - m) ** 3).mean() / s ** 3)


def _kurtosis(x: np.ndarray) -> float:
    """Compute excess kurtosis."""
    m = x.mean()
    s = x.std()
    if s < 1e-10:
        return 0.0
    return float(((x - m) ** 4).mean() / s ** 4 - 3)
