import os
import json
import csv
from pathlib import Path

def main():
    proj_root = Path(__file__).resolve().parent.parent
    log_path = proj_root / "weights" / "experiment_log.csv"
    
    provenance = {
        "training_epochs": 0,
        "best_epoch": 0,
        "best_val_psnr": 0.0,
        "best_val_ssim": 0.0,
        "reason_for_selection": "Highest validation PSNR",
        "data_used": "data/raw/train (2736 images)"
    }
    
    if log_path.exists():
        best_psnr = -1.0
        best_epoch = 0
        best_ssim = 0.0
        epochs = 0
        
        with open(log_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                epochs += 1
                psnr = float(row['val_psnr'])
                if psnr > best_psnr:
                    best_psnr = psnr
                    best_epoch = int(row['epoch'])
                    best_ssim = float(row['val_ssim'])
                    
        provenance["training_epochs"] = epochs
        provenance["best_epoch"] = best_epoch
        provenance["best_val_psnr"] = best_psnr
        provenance["best_val_ssim"] = best_ssim
        
        if epochs == 10:
            provenance["reason_for_selection"] = "The training log only contains 10 epochs. The 'best_model.pt' corresponds to the highest PSNR achieved in this short 10-epoch debug/sanity-check run. The model was NOT fully trained."
            
    out_dir = proj_root / "results"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "final_training_provenance.json", "w") as f:
        json.dump(provenance, f, indent=2)
        
    print("Provenance audited.")

if __name__ == "__main__":
    main()
