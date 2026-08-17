"""
Intensity normalization and preprocessing for semiconductor images.

Critical requirement: DO NOT naively clip input to [0, 255] before the model.
Degraded inputs may exceed the GT intensity range due to speckle noise.
"""

import numpy as np
from typing import Optional, Tuple


class RobustNormalizer:
    """
    Robust intensity normalization for semiconductor inspection images.

    Strategies:
    - 'percentile': Map [p_low, p_high] percentiles to [0, 1]
    - 'minmax': Map [min, max] to [0, 1]
    - 'dataset': Use fixed dataset-level statistics
    - 'robust': Use median + MAD scaling
    - 'none': No normalization (just convert to float / scale)

    The normalizer preserves the ability to denormalize outputs back
    to the original intensity domain.
    """

    def __init__(
        self,
        method: str = 'percentile',
        percentile_low: float = 0.5,
        percentile_high: float = 99.5,
        dataset_min: Optional[float] = None,
        dataset_max: Optional[float] = None,
        clip_output: bool = True,
    ):
        self.method = method
        self.percentile_low = percentile_low
        self.percentile_high = percentile_high
        self.dataset_min = dataset_min
        self.dataset_max = dataset_max
        self.clip_output = clip_output

        # Per-image normalization parameters (set during normalize)
        self._last_min = 0.0
        self._last_max = 1.0

    def normalize(self, img: np.ndarray) -> np.ndarray:
        """
        Normalize image to approximately [0, 1] range.
        Preserves information beyond the nominal range (speckle noise).
        """
        if self.method == 'percentile':
            p_low = np.percentile(img, self.percentile_low)
            p_high = np.percentile(img, self.percentile_high)
            self._last_min = p_low
            self._last_max = p_high
            if p_high - p_low < 1e-6:
                return np.zeros_like(img, dtype=np.float32)
            normalized = (img - p_low) / (p_high - p_low)

        elif self.method == 'minmax':
            v_min = img.min()
            v_max = img.max()
            self._last_min = v_min
            self._last_max = v_max
            if v_max - v_min < 1e-6:
                return np.zeros_like(img, dtype=np.float32)
            normalized = (img - v_min) / (v_max - v_min)

        elif self.method == 'dataset':
            if self.dataset_min is None or self.dataset_max is None:
                raise ValueError("dataset_min and dataset_max must be set for 'dataset' method")
            self._last_min = self.dataset_min
            self._last_max = self.dataset_max
            normalized = (img - self.dataset_min) / (self.dataset_max - self.dataset_min)

        elif self.method == 'robust':
            median = np.median(img)
            mad = np.median(np.abs(img - median))
            if mad < 1e-6:
                mad = 1.0
            # Scale so that ±3 MAD maps roughly to [0, 1]
            self._last_min = median - 3 * mad
            self._last_max = median + 3 * mad
            normalized = (img - self._last_min) / (self._last_max - self._last_min)

        elif self.method == 'none':
            # Simple /255 scaling for uint8, keep as-is for float
            self._last_min = 0.0
            if img.max() > 1.0:
                self._last_max = 255.0 if img.max() <= 255 else 65535.0
                normalized = img / self._last_max
            else:
                self._last_max = 1.0
                normalized = img.copy()
        else:
            raise ValueError(f"Unknown normalization method: {self.method}")

        # NOTE: We do NOT clip here. Values outside [0, 1] are preserved
        # for the network to see (important for speckle noise).
        return normalized.astype(np.float32)

    def denormalize(self, img: np.ndarray,
                    original_min: Optional[float] = None,
                    original_max: Optional[float] = None) -> np.ndarray:
        """
        Map normalized image back to original intensity domain.
        Uses stored normalization parameters or provided overrides.
        """
        v_min = original_min if original_min is not None else self._last_min
        v_max = original_max if original_max is not None else self._last_max

        denorm = img * (v_max - v_min) + v_min

        if self.clip_output:
            denorm = np.clip(denorm, 0, v_max)

        return denorm

    def get_params(self) -> Tuple[float, float]:
        """Return last normalization parameters."""
        return self._last_min, self._last_max
