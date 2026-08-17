"""
Loss functions for semiconductor image restoration.

Combined restoration objective:
    L_total = λ1 * L_Charbonnier + λ2 * L_SSIM + λ3 * L_gradient + λ4 * L_frequency + λ5 * L_data_consistency

Design principles:
- No GAN losses (prevents hallucination of fake semiconductor structures)
- Edge/structure preservation is critical for inspection accuracy
- Data consistency enforces physical plausibility
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CharbonnierLoss(nn.Module):
    """
    Charbonnier loss (differentiable L1).
    L = sqrt((pred - target)^2 + eps^2)
    More robust to outliers than L2, smoother than L1 at zero.
    """

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        loss = torch.sqrt(diff * diff + self.eps * self.eps)
        return loss.mean()


class SSIMLoss(nn.Module):
    """
    SSIM-based loss: 1 - SSIM(pred, target).
    Uses a Gaussian window for local statistics computation.
    """

    def __init__(self, window_size: int = 11, sigma: float = 1.5,
                 data_range: float = 1.0, channel: int = 1):
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.data_range = data_range
        self.channel = channel

        # Create Gaussian window
        gauss = torch.Tensor([
            math.exp(-(x - window_size // 2) ** 2 / (2 * sigma ** 2))
            for x in range(window_size)
        ])
        gauss = gauss / gauss.sum()
        window_1d = gauss.unsqueeze(1)
        window_2d = window_1d.mm(window_1d.t()).unsqueeze(0).unsqueeze(0)
        self.register_buffer('window', window_2d.expand(channel, 1, -1, -1).contiguous())

    def _ssim(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        C1 = (0.01 * self.data_range) ** 2
        C2 = (0.03 * self.data_range) ** 2

        mu_pred = F.conv2d(pred, self.window, padding=self.window_size // 2, groups=self.channel)
        mu_target = F.conv2d(target, self.window, padding=self.window_size // 2, groups=self.channel)

        mu_pred_sq = mu_pred * mu_pred
        mu_target_sq = mu_target * mu_target
        mu_cross = mu_pred * mu_target

        sigma_pred_sq = F.conv2d(pred * pred, self.window, padding=self.window_size // 2,
                                 groups=self.channel) - mu_pred_sq
        sigma_target_sq = F.conv2d(target * target, self.window, padding=self.window_size // 2,
                                   groups=self.channel) - mu_target_sq
        sigma_cross = F.conv2d(pred * target, self.window, padding=self.window_size // 2,
                               groups=self.channel) - mu_cross

        ssim_map = ((2 * mu_cross + C1) * (2 * sigma_cross + C2)) / \
                   ((mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2))

        return ssim_map.mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - self._ssim(pred, target)


class GradientLoss(nn.Module):
    """
    Sobel gradient-based edge preservation loss.
    Ensures the model preserves high-frequency structural details
    critical for semiconductor inspection.
    """

    def __init__(self):
        super().__init__()
        # Sobel kernels
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                               dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                               dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def _gradient(self, x: torch.Tensor) -> tuple:
        gx = F.conv2d(x, self.sobel_x, padding=1)
        gy = F.conv2d(x, self.sobel_y, padding=1)
        return gx, gy

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_gx, pred_gy = self._gradient(pred)
        target_gx, target_gy = self._gradient(target)

        loss_x = F.l1_loss(pred_gx, target_gx)
        loss_y = F.l1_loss(pred_gy, target_gy)

        return loss_x + loss_y


class FrequencyLoss(nn.Module):
    """
    FFT-domain frequency loss for high-frequency preservation.
    Computes L1 loss in the frequency domain to ensure
    fine semiconductor structures are reconstructed accurately.
    """

    def __init__(self, weight_high_freq: float = 1.0):
        super().__init__()
        self.weight_high_freq = weight_high_freq

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Compute 2D FFT
        pred_fft = torch.fft.rfft2(pred, norm='ortho')
        target_fft = torch.fft.rfft2(target, norm='ortho')

        # L1 loss on magnitude spectrum
        pred_mag = torch.abs(pred_fft)
        target_mag = torch.abs(target_fft)

        loss = F.l1_loss(pred_mag, target_mag)

        return loss


class DataConsistencyLoss(nn.Module):
    """
    Physically-motivated data consistency constraint.
    Enforces that downsampling the restored image approximately
    matches the observed degraded input.

    D(restored) ≈ degraded_input

    Uses Huber loss for robustness to noise in the observation.
    """

    def __init__(self, scale_factor: int = 2, delta: float = 0.1):
        super().__init__()
        self.scale_factor = scale_factor
        self.delta = delta

    def forward(self, restored: torch.Tensor, degraded: torch.Tensor) -> torch.Tensor:
        # Approximate degradation: blur + downsample
        # Use average pooling as a simple downsampling operator
        downsampled = F.avg_pool2d(restored, kernel_size=self.scale_factor,
                                   stride=self.scale_factor)

        # Huber loss (robust to noise)
        loss = F.huber_loss(downsampled, degraded, delta=self.delta)

        return loss


class CombinedRestorationLoss(nn.Module):
    """
    Combined restoration objective.

    L_total = λ1 * L_Charbonnier + λ2 * L_SSIM + λ3 * L_gradient
              + λ4 * L_frequency + λ5 * L_data_consistency
    """

    def __init__(
        self,
        charbonnier_weight: float = 1.0,
        ssim_weight: float = 0.1,
        gradient_weight: float = 0.05,
        frequency_weight: float = 0.05,
        consistency_weight: float = 0.01,
        charbonnier_eps: float = 1e-3,
        data_range: float = 1.0,
        sr_scale: int = 2,
    ):
        super().__init__()

        self.weights = {
            'charbonnier': charbonnier_weight,
            'ssim': ssim_weight,
            'gradient': gradient_weight,
            'frequency': frequency_weight,
            'consistency': consistency_weight,
        }

        self.charbonnier = CharbonnierLoss(eps=charbonnier_eps)
        self.ssim_loss = SSIMLoss(data_range=data_range)
        self.gradient = GradientLoss()
        self.frequency = FrequencyLoss()
        self.consistency = DataConsistencyLoss(scale_factor=sr_scale)

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                degraded_input: torch.Tensor = None) -> dict:
        """
        Compute combined loss.

        Args:
            pred: Restored image (B, 1, H_out, W_out)
            target: Ground truth (B, 1, H_out, W_out)
            degraded_input: Original degraded input (B, 1, H_in, W_in) for consistency loss

        Returns:
            Dictionary with 'total' loss and individual components.
        """
        losses = {}

        # Charbonnier (primary reconstruction loss)
        losses['charbonnier'] = self.charbonnier(pred, target)

        # SSIM (structural similarity)
        losses['ssim'] = self.ssim_loss(pred, target)

        # Gradient (edge preservation)
        losses['gradient'] = self.gradient(pred, target)

        # Frequency (high-frequency preservation)
        losses['frequency'] = self.frequency(pred, target)

        # Data consistency (physical plausibility)
        if degraded_input is not None and self.weights['consistency'] > 0:
            losses['consistency'] = self.consistency(pred, degraded_input)
        else:
            losses['consistency'] = torch.tensor(0.0, device=pred.device)

        # Weighted sum
        total = sum(self.weights[k] * losses[k] for k in losses)
        losses['total'] = total

        return losses


def build_loss(config: dict = None) -> CombinedRestorationLoss:
    """Build loss from config dictionary."""
    if config is None:
        config = {}

    loss_cfg = config.get('loss', {})

    return CombinedRestorationLoss(
        charbonnier_weight=loss_cfg.get('charbonnier_weight', 1.0),
        ssim_weight=loss_cfg.get('ssim_weight', 0.1),
        gradient_weight=loss_cfg.get('gradient_weight', 0.05),
        frequency_weight=loss_cfg.get('frequency_weight', 0.05),
        consistency_weight=loss_cfg.get('consistency_weight', 0.01),
        sr_scale=config.get('model', {}).get('sr_scale', 2),
    )
