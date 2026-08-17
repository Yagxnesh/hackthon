"""
Scale-aware super-resolution head.
Supports ×2 upscaling for both 128→256 and 256→512.
"""

import torch
import torch.nn as nn
from .naf_blocks import PixelShuffleUpscale


class SRHead(nn.Module):
    """
    Super-resolution upsampling head using PixelShuffle.

    Supports scale factor of 2 (can be extended to 4 by cascading).
    """

    def __init__(self, in_channels: int, out_channels: int, scale_factor: int = 2):
        super().__init__()
        self.scale_factor = scale_factor

        if scale_factor == 2:
            self.upsample = PixelShuffleUpscale(in_channels, in_channels, 2)
        elif scale_factor == 4:
            # Cascade two ×2 upsamples for ×4
            self.upsample = nn.Sequential(
                PixelShuffleUpscale(in_channels, in_channels, 2),
                PixelShuffleUpscale(in_channels, in_channels, 2),
            )
        else:
            raise ValueError(f"Unsupported scale factor: {scale_factor}")

        self.output_conv = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        return self.output_conv(x)
