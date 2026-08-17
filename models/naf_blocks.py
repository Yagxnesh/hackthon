"""
NAFBlock building blocks for image restoration.
Adapted from NAFNet (ECCV 2022: "Simple Baselines for Image Restoration")
for grayscale semiconductor inspection imagery.

Key design: No nonlinear activation functions — uses SimpleGate (channel-split
element-wise multiplication) and Simplified Channel Attention (SCA) instead.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for 2D feature maps."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, correction=0)
        x = (x - mean) / torch.sqrt(var + self.eps)
        x = x * self.weight[None, :, None, None] + self.bias[None, :, None, None]
        return x


class SimpleGate(nn.Module):
    """
    Activation-free gating mechanism.
    Splits channels into two halves and performs element-wise multiplication.
    Effectively learns a soft gating without explicit activation functions.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SimplifiedChannelAttention(nn.Module):
    """
    Simplified Channel Attention (SCA).
    Uses global average pooling + 1x1 conv for channel recalibration.
    No MLP, no nonlinear activations — keeps the NAF philosophy.
    """

    def __init__(self, num_channels: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(num_channels, num_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.pool(x)  # (B, C, 1, 1)
        attn = self.conv(attn)  # (B, C, 1, 1)
        return x * attn


class NAFBlock(nn.Module):
    """
    NAF (Nonlinear Activation Free) Block.

    Structure:
        LayerNorm → 1×1 Conv (expand 2×) → 3×3 DWConv → SimpleGate → SCA → 1×1 Conv → Skip
        +
        LayerNorm → 1×1 Conv (expand 2×) → SimpleGate → 1×1 Conv → Skip (FFN branch)

    This is a dual-path block combining spatial mixing and channel mixing,
    both without any nonlinear activation functions.
    """

    def __init__(self, num_channels: int, dw_expand: int = 2, ffn_expand: int = 2,
                 drop_path_rate: float = 0.0):
        super().__init__()

        dw_channels = num_channels * dw_expand
        ffn_channels = num_channels * ffn_expand

        # Spatial mixing branch
        self.norm1 = LayerNorm2d(num_channels)
        self.conv1 = nn.Conv2d(num_channels, dw_channels, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_channels, dw_channels, kernel_size=3, padding=1,
                               groups=dw_channels, bias=True)  # Depthwise
        self.gate1 = SimpleGate()
        self.sca = SimplifiedChannelAttention(dw_channels // 2)
        self.conv3 = nn.Conv2d(dw_channels // 2, num_channels, kernel_size=1, bias=True)

        # Channel mixing branch (FFN-like)
        self.norm2 = LayerNorm2d(num_channels)
        self.conv4 = nn.Conv2d(num_channels, ffn_channels, kernel_size=1, bias=True)
        self.gate2 = SimpleGate()
        self.conv5 = nn.Conv2d(ffn_channels // 2, num_channels, kernel_size=1, bias=True)

        # Learnable scaling for residual (beta parameters from NAFNet)
        self.beta1 = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.beta2 = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

        # Drop path (stochastic depth)
        self.drop_path_rate = drop_path_rate

    def _drop_path(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_path_rate == 0.0:
            return x
        keep_prob = 1.0 - self.drop_path_rate
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.bernoulli(torch.full(shape, keep_prob, device=x.device, dtype=x.dtype))
        return x * mask / keep_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        # Spatial mixing
        y = self.norm1(x)
        y = self.conv1(y)
        y = self.conv2(y)
        y = self.gate1(y)
        y = self.sca(y)
        y = self.conv3(y)
        x = identity + self.beta1 * self._drop_path(y)

        # Channel mixing
        identity = x
        y = self.norm2(x)
        y = self.conv4(y)
        y = self.gate2(y)
        y = self.conv5(y)
        x = identity + self.beta2 * self._drop_path(y)

        return x


class DownsampleBlock(nn.Module):
    """Spatial downsampling via strided convolution."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UpsampleBlock(nn.Module):
    """Spatial upsampling via transposed convolution."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class PixelShuffleUpscale(nn.Module):
    """
    Learned upsampling via PixelShuffle (sub-pixel convolution).
    More parameter-efficient and produces fewer artifacts than transposed conv.
    """

    def __init__(self, in_channels: int, out_channels: int, scale_factor: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * (scale_factor ** 2),
                              kernel_size=3, padding=1, bias=True)
        self.shuffle = nn.PixelShuffle(scale_factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shuffle(self.conv(x))


class NoiseAwareBranch(nn.Module):
    """
    Lightweight noise estimation branch.
    Estimates noise-level features from the input to condition the restoration.
    This helps the model adapt to varying noise levels (important for OOD).
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(8),  # Compress spatially
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1,
                      groups=out_channels, bias=True),
            SimpleGate(),  # Halves channels
        )
        # The output has out_channels // 2 channels
        self.proj = nn.Conv2d(out_channels // 2, out_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        noise_feat = self.net(x)
        noise_feat = self.proj(noise_feat)
        # Upsample to match spatial dimensions of x
        noise_feat = F.interpolate(noise_feat, size=x.shape[2:], mode='bilinear',
                                   align_corners=False)
        return noise_feat
