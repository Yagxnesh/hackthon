"""
SemiNAFNet — Joint Denoising + Super-Resolution restoration model
for semiconductor inspection imagery.

Architecture: NAFNet-inspired U-Net with:
- Multi-scale encoder/decoder with skip connections
- Noise-aware feature branch for OOD robustness
- PixelShuffle super-resolution head
- Residual reconstruction (output = bicubic(input) + learned_residual)
- Grayscale-native (single channel throughout)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .naf_blocks import (
    NAFBlock, DownsampleBlock, UpsampleBlock,
    PixelShuffleUpscale, NoiseAwareBranch, LayerNorm2d
)


class SemiNAFNet(nn.Module):
    """
    SemiNAFNet: Semiconductor-optimized NAFNet for joint restoration.

    Args:
        in_channels: Number of input channels (1 for grayscale).
        out_channels: Number of output channels (1 for grayscale).
        base_channels: Base channel width (C). Default: 32.
        enc_blocks: Number of NAFBlocks per encoder level. Default: [2, 2, 4].
        dec_blocks: Number of NAFBlocks per decoder level. Default: [2, 2].
        refinement_blocks: Number of NAFBlocks after upsampling. Default: 2.
        sr_scale: Super-resolution scale factor. Default: 2.
        use_noise_branch: Whether to use noise-aware feature branch. Default: True.
        drop_path_rate: Maximum drop-path rate (linearly increases). Default: 0.0.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        enc_blocks: list = None,
        dec_blocks: list = None,
        refinement_blocks: int = 2,
        sr_scale: int = 2,
        use_noise_branch: bool = True,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()

        if enc_blocks is None:
            enc_blocks = [2, 2, 4]
        if dec_blocks is None:
            dec_blocks = [2, 2]

        self.sr_scale = sr_scale
        self.use_noise_branch = use_noise_branch

        C = base_channels

        # --- Shallow Feature Extraction ---
        self.shallow_feat = nn.Conv2d(in_channels, C, kernel_size=3, padding=1, bias=True)

        # --- Multi-Scale Encoder ---
        # Calculate drop path rates for each block
        total_blocks = sum(enc_blocks) + sum(dec_blocks) + refinement_blocks
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, total_blocks)]
        block_idx = 0

        # Level 1: C channels, full resolution
        self.encoder1 = nn.Sequential(*[
            NAFBlock(C, drop_path_rate=dp_rates[block_idx + i])
            for i in range(enc_blocks[0])
        ])
        block_idx += enc_blocks[0]
        self.down1 = DownsampleBlock(C, C * 2)

        # Level 2: 2C channels, half resolution
        self.encoder2 = nn.Sequential(*[
            NAFBlock(C * 2, drop_path_rate=dp_rates[block_idx + i])
            for i in range(enc_blocks[1])
        ])
        block_idx += enc_blocks[1]
        self.down2 = DownsampleBlock(C * 2, C * 4)

        # Level 3 (bottleneck): 4C channels, quarter resolution
        self.bottleneck = nn.Sequential(*[
            NAFBlock(C * 4, drop_path_rate=dp_rates[block_idx + i])
            for i in range(enc_blocks[2])
        ])
        block_idx += enc_blocks[2]

        # --- Noise-Aware Branch ---
        if use_noise_branch:
            self.noise_branch = NoiseAwareBranch(C, C)
            self.noise_fusion = nn.Conv2d(C * 2, C, kernel_size=1, bias=True)

        # --- Multi-Scale Decoder ---
        self.up2 = UpsampleBlock(C * 4, C * 2)
        self.decoder2_fuse = nn.Conv2d(C * 4, C * 2, kernel_size=1, bias=True)  # Skip connection fusion
        self.decoder2 = nn.Sequential(*[
            NAFBlock(C * 2, drop_path_rate=dp_rates[block_idx + i])
            for i in range(dec_blocks[0])
        ])
        block_idx += dec_blocks[0]

        self.up1 = UpsampleBlock(C * 2, C)
        self.decoder1_fuse = nn.Conv2d(C * 2, C, kernel_size=1, bias=True)  # Skip connection fusion
        self.decoder1 = nn.Sequential(*[
            NAFBlock(C, drop_path_rate=dp_rates[block_idx + i])
            for i in range(dec_blocks[1])
        ])
        block_idx += dec_blocks[1]

        # --- Super-Resolution Upsampling ---
        self.sr_upsample = PixelShuffleUpscale(C, C, scale_factor=sr_scale)

        # --- High-Resolution Refinement ---
        self.refinement = nn.Sequential(*[
            NAFBlock(C, drop_path_rate=dp_rates[block_idx + i])
            for i in range(refinement_blocks)
        ])
        block_idx += refinement_blocks

        # --- Reconstruction Head ---
        self.output_conv = nn.Conv2d(C, out_channels, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input degraded image, shape (B, 1, H, W)

        Returns:
            Restored image, shape (B, 1, H*sr_scale, W*sr_scale)
        """
        # Store input for residual connection (bicubic upsampled)
        bicubic_up = F.interpolate(x, scale_factor=self.sr_scale, mode='bicubic',
                                   align_corners=False)

        # Shallow features
        shallow = self.shallow_feat(x)  # (B, C, H, W)

        # Encoder
        enc1 = self.encoder1(shallow)           # (B, C, H, W)
        enc2 = self.encoder2(self.down1(enc1))   # (B, 2C, H/2, W/2)
        bottleneck = self.bottleneck(self.down2(enc2))  # (B, 4C, H/4, W/4)

        # Decoder with skip connections
        dec2 = self.up2(bottleneck)  # (B, 2C, H/2, W/2)
        dec2 = self.decoder2_fuse(torch.cat([dec2, enc2], dim=1))
        dec2 = self.decoder2(dec2)

        dec1 = self.up1(dec2)  # (B, C, H, W)
        dec1 = self.decoder1_fuse(torch.cat([dec1, enc1], dim=1))
        dec1 = self.decoder1(dec1)

        # Noise-aware feature fusion
        if self.use_noise_branch:
            noise_feat = self.noise_branch(shallow)
            dec1 = self.noise_fusion(torch.cat([dec1, noise_feat], dim=1))

        # Super-resolution upsampling
        sr = self.sr_upsample(dec1)  # (B, C, H*scale, W*scale)

        # High-resolution refinement
        refined = self.refinement(sr)

        # Reconstruction: residual learning
        out = self.output_conv(refined)  # (B, 1, H*scale, W*scale)
        out = out + bicubic_up  # Residual connection

        return out

    def get_model_info(self) -> dict:
        """Return model metadata for logging."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'total_params_M': f'{total_params / 1e6:.2f}M',
            'sr_scale': self.sr_scale,
            'use_noise_branch': self.use_noise_branch,
        }


def build_model(config: dict = None) -> SemiNAFNet:
    """
    Build SemiNAFNet from a configuration dictionary.

    Args:
        config: Dictionary with model hyperparameters. If None, uses defaults.

    Returns:
        Instantiated SemiNAFNet model.
    """
    if config is None:
        config = {}

    model_cfg = config.get('model', {})

    model = SemiNAFNet(
        in_channels=model_cfg.get('in_channels', 1),
        out_channels=model_cfg.get('out_channels', 1),
        base_channels=model_cfg.get('base_channels', 32),
        enc_blocks=model_cfg.get('enc_blocks', [2, 2, 4]),
        dec_blocks=model_cfg.get('dec_blocks', [2, 2]),
        refinement_blocks=model_cfg.get('refinement_blocks', 2),
        sr_scale=model_cfg.get('sr_scale', 2),
        use_noise_branch=model_cfg.get('use_noise_branch', True),
        drop_path_rate=model_cfg.get('drop_path_rate', 0.0),
    )

    return model
