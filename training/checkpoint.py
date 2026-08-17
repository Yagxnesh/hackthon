"""
Checkpoint management for training.
Saves/loads model, optimizer, scheduler, and scaler states.
"""

import os
from pathlib import Path
from typing import Optional

import torch


class CheckpointManager:
    """Manages saving and loading of model checkpoints."""

    def __init__(self, save_dir: str, max_keep: int = 5):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.max_keep = max_keep

    def save(self, model, optimizer, scheduler, scaler,
             epoch: int, metrics: dict, best_flags: dict = None):
        """Save checkpoint."""
        state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'scaler_state_dict': scaler.state_dict() if scaler else None,
            'metrics': metrics,
            # Add seed to metrics if it's there
        }

        # Save latest
        latest_path = self.save_dir / 'latest.pt'
        torch.save(state, latest_path)

        # Save best metrics
        if best_flags:
            if best_flags.get('is_best_psnr'):
                torch.save(state, self.save_dir / 'best_psnr.pt')
            if best_flags.get('is_best_ssim'):
                torch.save(state, self.save_dir / 'best_ssim.pt')
            if best_flags.get('is_best_lpips'):
                torch.save(state, self.save_dir / 'best_lpips.pt')
            if best_flags.get('is_best_ood'):
                torch.save(state, self.save_dir / 'best_ood.pt')
            if best_flags.get('is_best_combined'):
                torch.save(state, self.save_dir / 'best_combined.pt')

        # Save periodic (every 5 epochs)
        if epoch % 5 == 0:
            periodic_path = self.save_dir / f'epoch_{epoch:04d}.pt'
            torch.save(state, periodic_path)

    def load(self, path: str, model, optimizer=None, scheduler=None, scaler=None) -> int:
        """Load checkpoint and return the epoch number."""
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)

        model.load_state_dict(checkpoint['model_state_dict'])

        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if scheduler and checkpoint.get('scheduler_state_dict'):
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        if scaler and checkpoint.get('scaler_state_dict'):
            scaler.load_state_dict(checkpoint['scaler_state_dict'])

        return checkpoint.get('epoch', 0)

    def load_model_only(self, path: str, model):
        """Load only the model weights (for inference)."""
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)

        # Handle both full checkpoint and state_dict-only saves
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

    def get_best_path(self) -> Optional[str]:
        """Return path to best model if it exists."""
        best = self.save_dir / 'best_model.pt'
        return str(best) if best.exists() else None

    def get_latest_path(self) -> Optional[str]:
        """Return path to latest checkpoint if it exists."""
        latest = self.save_dir / 'latest.pt'
        return str(latest) if latest.exists() else None
