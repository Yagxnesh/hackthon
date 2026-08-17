"""
Inference module with optional Test-Time Augmentation (TTA).
Supports FAST mode (single pass) and QUALITY mode (4-fold TTA).
"""

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
import numpy as np
from typing import Optional


class RestorationInference:
    """
    Inference wrapper for SemiNAFNet.

    Modes:
    - FAST: Single forward pass
    - QUALITY: 4-fold TTA (original + 3 geometric augments), averaged
    """

    def __init__(self, model, device='cuda', use_amp=True):
        self.model = model.to(device)
        self.model.eval()
        self.device = torch.device(device)
        self.use_amp = use_amp and self.device.type == 'cuda'

    @torch.no_grad()
    def restore_fast(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Single forward pass restoration."""
        input_tensor = input_tensor.to(self.device)
        with autocast(enabled=self.use_amp):
            output = self.model(input_tensor)
        return output.float()

    @torch.no_grad()
    def restore_quality(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        TTA restoration: average of 4 geometric augments.
        Augments: original, hflip, vflip, hflip+vflip
        """
        input_tensor = input_tensor.to(self.device)
        outputs = []

        augments = [
            lambda x: x,                          # Original
            lambda x: torch.flip(x, [3]),          # Horizontal flip
            lambda x: torch.flip(x, [2]),          # Vertical flip
            lambda x: torch.flip(x, [2, 3]),       # Both flips
        ]

        inverse = [
            lambda x: x,
            lambda x: torch.flip(x, [3]),
            lambda x: torch.flip(x, [2]),
            lambda x: torch.flip(x, [2, 3]),
        ]

        for aug, inv in zip(augments, inverse):
            augmented = aug(input_tensor)
            with autocast(enabled=self.use_amp):
                out = self.model(augmented)
            out = inv(out.float())
            outputs.append(out)

        # Average
        return torch.stack(outputs).mean(dim=0)

    def restore(self, input_tensor: torch.Tensor,
                mode: str = 'fast') -> torch.Tensor:
        """
        Restore an image.

        Args:
            input_tensor: (B, 1, H, W) normalized input
            mode: 'fast' or 'quality'

        Returns:
            Restored tensor (B, 1, H*scale, W*scale)
        """
        if mode == 'quality':
            return self.restore_quality(input_tensor)
        else:
            return self.restore_fast(input_tensor)
