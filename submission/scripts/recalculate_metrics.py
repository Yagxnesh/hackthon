import os
import json
import torch
from pathlib import Path
import numpy as np
from PIL import Image

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.engine import KLAInferenceEngine

def calc_psnr(pred, target):
    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        return 100.0
    return 20 * np.log10(1.0 / np.sqrt(mse))

def calc_ssim(pred, target):
    from skimage.metrics import structural_similarity as ssim
    return ssim(pred, target, data_range=1.0)

def main():
    engine = KLAInferenceEngine(weights_path=str(PROJECT_ROOT / "weights" / "best_model.pt"), device="cuda" if torch.cuda.is_available() else "cpu")
    
    val_id_dir = PROJECT_ROOT / "data" / "raw" / "val_id"
    val_ood_dir = PROJECT_ROOT / "data" / "raw" / "val_ood"
    
    def evaluate_split(split_dir):
        input_dir = split_dir / "input"
        target_dir = split_dir / "target"
        
        if not input_dir.exists():
            return None
            
        files = list(input_dir.glob('*.npy'))
        
        psnrs = []
        ssims = []
        
        for f in files:
            tgt_f = target_dir / f.name
            if not tgt_f.exists():
                continue
            
            res = engine.process_image(f, mode='fast')
            pred = res['restored_array']
            
            # Load GT
            tgt = np.load(str(tgt_f)).astype(np.float32)
            if tgt.ndim == 3:
                tgt = tgt.mean(axis=2)
            # Normalize GT to [0,1] if not already
            if tgt.max() > 2.0:
                tgt = tgt / 255.0
                
            pred_norm = pred.copy()
            if pred_norm.max() > 2.0:
                pred_norm = pred_norm / 255.0
                
            # Ensure shape match
            if pred_norm.shape != tgt.shape:
                import cv2
                pred_norm = cv2.resize(pred_norm, (tgt.shape[1], tgt.shape[0]))
                
            psnrs.append(calc_psnr(pred_norm, tgt))
            ssims.append(calc_ssim(pred_norm, tgt))
            
        if not psnrs:
            return None
            
        return {
            "psnr": {
                "mean": float(np.mean(psnrs)),
                "median": float(np.median(psnrs)),
                "std": float(np.std(psnrs)),
                "min": float(np.min(psnrs)),
                "max": float(np.max(psnrs))
            },
            "ssim": {
                "mean": float(np.mean(ssims)),
                "median": float(np.median(ssims)),
                "std": float(np.std(ssims)),
                "min": float(np.min(ssims)),
                "max": float(np.max(ssims))
            }
        }
        
    id_metrics = evaluate_split(val_id_dir)
    ood_metrics = evaluate_split(val_ood_dir)
    
    out = {
        "val_id": id_metrics,
        "val_ood": ood_metrics
    }
    
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "final_validation_metrics.json", "w") as f:
        json.dump(out, f, indent=2)
        
    print("Metrics recalculated.")

if __name__ == "__main__":
    main()
