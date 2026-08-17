"""
Training pipeline for SemiNAFNet restoration model.
Supports AMP, gradient clipping, EMA, and multi-metric checkpointing.
"""

import os
import sys
import time
import json
import yaml
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.restoration_model import build_model
from models.losses import build_loss
from data.dataset import RestorationDataset
from data.preprocessing import RobustNormalizer
from data.augmentation import RestorationAugmenter
from training.validate import validate
from training.checkpoint import CheckpointManager


def load_config(config_path: str) -> dict:
    """Load YAML configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_dataloaders(config: dict) -> tuple:
    """Create train and validation dataloaders."""
    data_cfg = config.get('data', {})
    train_cfg = config.get('training', {})

    normalizer = RobustNormalizer(
        method=data_cfg.get('normalization', 'percentile'),
        percentile_low=data_cfg.get('percentile_low', 0.5),
        percentile_high=data_cfg.get('percentile_high', 99.5),
    )

    augmenter = RestorationAugmenter(
        hflip=True, vflip=True, rotate90=True,
        intensity_jitter=data_cfg.get('intensity_jitter', 0.02),
    )

    # Training dataset
    train_dataset = RestorationDataset(
        data_dir=data_cfg.get('train_dir', 'data/raw/train'),
        patch_size=data_cfg.get('patch_size', None),
        augment=True,
        normalizer=normalizer,
        augmenter=augmenter,
    )

    # Validation dataset
    val_dataset = RestorationDataset(
        data_dir=data_cfg.get('val_dir', 'data/raw/val'),
        patch_size=None,  # Full image for validation
        augment=False,
        normalizer=normalizer,
    )

    effective_batch_size = min(train_cfg.get('batch_size', 8), len(train_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=effective_batch_size,
        shuffle=True,
        num_workers=train_cfg.get('num_workers', 4),
        pin_memory=True,
        drop_last=len(train_dataset) > effective_batch_size,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    return train_loader, val_loader


def train(config: dict, resume: str = None, dry_run: bool = False):
    """Main training function."""
    train_cfg = config.get('training', {})
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"{'=' * 60}")
    print(f"SemiNAFNet Training")
    print(f"Device: {device}")
    print(f"{'=' * 60}")

    # Build model
    model = build_model(config).to(device)
    model_info = model.get_model_info()
    print(f"Model: {model_info['total_params_M']} parameters")

    # Build loss
    criterion = build_loss(config).to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.get('lr', 1e-3),
        weight_decay=train_cfg.get('weight_decay', 1e-4),
        betas=(0.9, 0.999),
    )

    # Scheduler
    epochs = train_cfg.get('epochs', 200)
    warmup_epochs = train_cfg.get('warmup_epochs', 5)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - warmup_epochs, eta_min=1e-7
    )

    # AMP
    use_amp = train_cfg.get('amp', True) and device.type == 'cuda'
    scaler = GradScaler(enabled=use_amp)

    # Gradient clipping
    grad_clip = train_cfg.get('gradient_clip', 1.0)

    # Data
    train_loader, val_loader = create_dataloaders(config)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")

    # Checkpoint manager
    output_dir = Path(config.get('output_dir', 'weights'))
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_manager = CheckpointManager(output_dir)

    # Resume
    start_epoch = 0
    if resume and os.path.isfile(resume):
        start_epoch = ckpt_manager.load(resume, model, optimizer, scheduler, scaler)
        print(f"Resumed from epoch {start_epoch}")

    # Experiment log
    log_path = output_dir / 'experiment_log.csv'
    if not log_path.exists():
        with open(log_path, 'w') as f:
            f.write('epoch,train_loss,val_psnr,val_ssim,val_lpips,lr,time_sec\n')

    # Dry run
    if dry_run:
        print("\n--- DRY RUN: testing one batch ---")
        model.train()
        batch = next(iter(train_loader))
        inp = batch['input'].to(device)
        target = batch['target'].to(device)
        with autocast(enabled=use_amp):
            output = model(inp)
            losses = criterion(output, target, inp)
        print(f"Output shape: {output.shape}")
        print(f"Loss: {losses['total'].item():.4f}")
        print("Dry run successful!")
        return

    # Training loop
    best_psnr = 0.0
    print(f"\nStarting training for {epochs} epochs...")
    print(f"{'=' * 60}")

    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()
        model.train()

        # Warmup
        if epoch < warmup_epochs:
            warmup_lr = train_cfg.get('lr', 1e-3) * (epoch + 1) / warmup_epochs
            for pg in optimizer.param_groups:
                pg['lr'] = warmup_lr

        running_loss = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            inp = batch['input'].to(device, non_blocking=True)
            target = batch['target'].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                output = model(inp)
                losses = criterion(output, target, inp)
                loss = losses['total']

            scaler.scale(loss).backward()

            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            num_batches += 1

            if (batch_idx + 1) % max(1, len(train_loader) // 5) == 0:
                avg_loss = running_loss / num_batches
                print(f"  Epoch [{epoch+1}/{epochs}] Batch [{batch_idx+1}/{len(train_loader)}] "
                      f"Loss: {avg_loss:.4f}")

        # Update scheduler (after warmup)
        if epoch >= warmup_epochs:
            scheduler.step()

        avg_train_loss = running_loss / max(num_batches, 1)

        # Validation
        val_metrics = validate(model, val_loader, device, use_amp=use_amp)
        epoch_time = time.time() - epoch_start

        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epoch [{epoch+1}/{epochs}] | "
              f"Loss: {avg_train_loss:.4f} | "
              f"PSNR: {val_metrics['psnr']:.2f} | "
              f"SSIM: {val_metrics['ssim']:.4f} | "
              f"LPIPS: {val_metrics.get('lpips', -1):.4f} | "
              f"LR: {current_lr:.2e} | "
              f"Time: {epoch_time:.1f}s")

        # Log
        with open(log_path, 'a') as f:
            f.write(f"{epoch+1},{avg_train_loss:.6f},{val_metrics['psnr']:.4f},"
                    f"{val_metrics['ssim']:.6f},{val_metrics.get('lpips', -1):.6f},"
                    f"{current_lr:.8f},{epoch_time:.1f}\n")

        # Save checkpoints
        is_best_psnr = val_metrics['psnr'] > best_psnr
        if is_best_psnr:
            best_psnr = val_metrics['psnr']

        ckpt_manager.save(
            model, optimizer, scheduler, scaler,
            epoch + 1, val_metrics, is_best=is_best_psnr
        )

    print(f"\n{'=' * 60}")
    print(f"Training complete! Best PSNR: {best_psnr:.2f}")
    print(f"Checkpoints saved in: {output_dir}")
    print(f"{'=' * 60}")


def main():
    parser = argparse.ArgumentParser(description='Train SemiNAFNet')
    parser.add_argument('--config', type=str, default='configs/train.yaml',
                        help='Path to training config')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override number of epochs')
    parser.add_argument('--dry_run', action='store_true',
                        help='Test one batch and exit')
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs:
        config.setdefault('training', {})['epochs'] = args.epochs

    train(config, resume=args.resume, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
