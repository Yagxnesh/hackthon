"""
Ablation study script.
Trains multiple model configurations for a few epochs to compare design choices.
"""

import os
import sys
import copy
import argparse
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from training.train import train, load_config


def run_ablation(base_config_path, output_dir):
    """Run ablation studies by varying specific hyperparameters."""
    base_config = load_config(base_config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Make training very short for ablation
    base_config['training']['epochs'] = 15
    base_config['training']['warmup_epochs'] = 2
    
    experiments = [
        # Base architecture
        {'name': 'baseline', 'updates': {}},
        
        # Architecture ablations
        {'name': 'no_noise_branch', 'updates': {'model': {'use_noise_branch': False}}},
        {'name': 'fewer_blocks', 'updates': {'model': {'enc_blocks': [1, 1, 2], 'dec_blocks': [1, 1]}}},
        {'name': 'wider_channels', 'updates': {'model': {'base_channels': 48}}},
        
        # Loss function ablations
        {'name': 'loss_l1_only', 'updates': {
            'loss': {'charbonnier_weight': 1.0, 'ssim_weight': 0.0, 'gradient_weight': 0.0, 'frequency_weight': 0.0, 'consistency_weight': 0.0}
        }},
        {'name': 'loss_no_gradient', 'updates': {'loss': {'gradient_weight': 0.0}}},
        {'name': 'loss_no_consistency', 'updates': {'loss': {'consistency_weight': 0.0}}},
        
        # Normalization ablations
        {'name': 'norm_minmax', 'updates': {'data': {'normalization': 'minmax'}}},
    ]
    
    results = []
    
    for exp in experiments:
        print(f"\n{'=' * 60}")
        print(f"Running Ablation: {exp['name']}")
        print(f"{'=' * 60}")
        
        cfg = copy.deepcopy(base_config)
        exp_dir = output_dir / exp['name']
        cfg['output_dir'] = str(exp_dir)
        
        # Apply updates
        for key, vals in exp['updates'].items():
            for k, v in vals.items():
                if key not in cfg:
                    cfg[key] = {}
                cfg[key][k] = v
                
        # Train
        train(cfg, dry_run=False)
        
        # Read results
        log_path = exp_dir / 'experiment_log.csv'
        if log_path.exists():
            df = pd.read_csv(log_path)
            best_psnr = df['val_psnr'].max()
            best_epoch = df.loc[df['val_psnr'].idxmax(), 'epoch']
            best_ssim = df.loc[df['val_psnr'].idxmax(), 'val_ssim']
            
            results.append({
                'experiment': exp['name'],
                'best_psnr': best_psnr,
                'best_ssim': best_ssim,
                'best_epoch': best_epoch,
            })
            
    # Save compilation
    res_df = pd.DataFrame(results)
    res_df = res_df.sort_values('best_psnr', ascending=False)
    print("\nABLATION RESULTS:")
    print(res_df.to_string(index=False))
    res_df.to_csv(output_dir / 'ablation_summary.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/train.yaml')
    parser.add_argument('--output_dir', default='results/ablation')
    args = parser.parse_args()
    
    run_ablation(args.config, args.output_dir)
