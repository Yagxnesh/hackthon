"""
Data augmentation for semiconductor image restoration.
Conservative augmentations that preserve physical structure.
"""

import random
import numpy as np
from typing import Tuple, Optional


class RestorationAugmenter:
    """
    Augmentation pipeline for paired restoration training.
    All transforms are applied consistently to both LR and HR images.

    Only uses augmentations that preserve physical structure:
    - Geometric: flips, 90° rotations (structure-preserving)
    - Intensity: small jitter (simulates sensor variation)
    - NO: elastic deformation, color jitter, cutout, etc.
    """

    def __init__(
        self,
        hflip: bool = True,
        vflip: bool = True,
        rotate90: bool = True,
        intensity_jitter: float = 0.02,
        noise_sigma_range: Optional[Tuple[float, float]] = None,
    ):
        self.hflip = hflip
        self.vflip = vflip
        self.rotate90 = rotate90
        self.intensity_jitter = intensity_jitter
        self.noise_sigma_range = noise_sigma_range

    def __call__(self, lr: np.ndarray, hr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply consistent augmentations to LR and HR pair.

        Args:
            lr: Low-resolution degraded image (H_lr, W_lr)
            hr: High-resolution ground truth (H_hr, W_hr)

        Returns:
            Augmented (lr, hr) pair.
        """
        # Horizontal flip
        if self.hflip and random.random() > 0.5:
            lr = np.flip(lr, axis=1).copy()
            hr = np.flip(hr, axis=1).copy()

        # Vertical flip
        if self.vflip and random.random() > 0.5:
            lr = np.flip(lr, axis=0).copy()
            hr = np.flip(hr, axis=0).copy()

        # 90° rotation (0, 90, 180, or 270)
        if self.rotate90:
            k = random.randint(0, 3)
            if k > 0:
                lr = np.rot90(lr, k).copy()
                hr = np.rot90(hr, k).copy()

        # Small intensity jitter (applied to BOTH LR and HR consistently)
        if self.intensity_jitter > 0 and random.random() > 0.5:
            jitter = 1.0 + random.uniform(-self.intensity_jitter, self.intensity_jitter)
            lr = lr * jitter
            hr = hr * jitter

        # Additional noise to LR only (data augmentation for robustness)
        if self.noise_sigma_range is not None and random.random() > 0.5:
            sigma = random.uniform(*self.noise_sigma_range)
            noise = np.random.randn(*lr.shape).astype(np.float32) * sigma
            lr = lr + noise

        return lr, hr


class SpeckleAugmenter:
    """
    Physically-motivated speckle noise augmentation.
    Speckle is multiplicative: y = x * n, where n ~ distribution with mean 1.

    This augmenter can generate training data that mimics real
    semiconductor inspection degradation.
    """

    def __init__(
        self,
        speckle_prob: float = 0.5,
        speckle_variance_range: Tuple[float, float] = (0.01, 0.1),
        gaussian_prob: float = 0.3,
        gaussian_sigma_range: Tuple[float, float] = (0.01, 0.05),
    ):
        self.speckle_prob = speckle_prob
        self.speckle_variance_range = speckle_variance_range
        self.gaussian_prob = gaussian_prob
        self.gaussian_sigma_range = gaussian_sigma_range

    def degrade(self, clean_hr: np.ndarray, scale: int = 2) -> np.ndarray:
        """
        Generate a degraded LR image from clean HR.
        Simulates: blur → downsample → noise.

        Args:
            clean_hr: Clean high-resolution image
            scale: Downsampling factor

        Returns:
            Degraded low-resolution image
        """
        from scipy.ndimage import gaussian_filter, zoom

        # 1. Mild blur (simulates optical system)
        sigma = random.uniform(0.5, 1.5)
        blurred = gaussian_filter(clean_hr, sigma=sigma)

        # 2. Downsample
        lr = zoom(blurred, 1.0 / scale, order=3)  # Bicubic

        # 3. Speckle noise (multiplicative)
        if random.random() < self.speckle_prob:
            var = random.uniform(*self.speckle_variance_range)
            noise = np.random.randn(*lr.shape).astype(np.float32) * np.sqrt(var)
            lr = lr * (1 + noise)  # Multiplicative: y = x * (1 + n)

        # 4. Additive Gaussian noise
        if random.random() < self.gaussian_prob:
            sigma = random.uniform(*self.gaussian_sigma_range)
            noise = np.random.randn(*lr.shape).astype(np.float32) * sigma
            lr = lr + noise

        return lr.astype(np.float32)
