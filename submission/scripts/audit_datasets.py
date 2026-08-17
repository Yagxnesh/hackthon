import os
import json
import csv
from pathlib import Path
import numpy as np

def count_pairs(folder):
    path = Path(folder)
    if not path.exists():
        return 0, None, None
        
    noisy_files = list((path / 'NoisyLR').rglob('*.npy'))
    if not noisy_files:
        noisy_files = list((path / 'input').rglob('*.npy'))
        
    gt_files = list((path / 'GT').rglob('*.npy'))
    if not gt_files:
        gt_files = list((path / 'target').rglob('*.npy'))
        
    if not noisy_files or not gt_files:
        return 0, None, None
        
    # Get resolutions from the first pair
    noisy_shape = np.load(str(noisy_files[0])).shape
    gt_shape = np.load(str(gt_files[0])).shape
    
    return len(noisy_files), f"{noisy_shape[1]}x{noisy_shape[0]}", f"{gt_shape[1]}x{gt_shape[0]}"

def count_test(folder):
    path = Path(folder)
    if not path.exists():
        return 0, None
    files = list(path.rglob('*.npy'))
    if not files:
        return 0, None
    shape = np.load(str(files[0])).shape
    return len(files), f"{shape[1]}x{shape[0]}"

def main():
    results = []
    
    # Check original download
    orig_train_dir = r"C:\Users\Admin\Downloads\train"
    c_orig, res_in_orig, res_gt_orig = count_pairs(orig_train_dir)
    results.append({
        "Dataset": "Original Download",
        "Number of pairs": c_orig,
        "Input resolution": res_in_orig or "-",
        "GT resolution": res_gt_orig or "-",
        "Used for": "Raw Source"
    })
    
    # Check local train
    train_dir = Path("data/raw/train")
    c_train, res_in_tr, res_gt_tr = count_pairs(train_dir)
    results.append({
        "Dataset": "Training",
        "Number of pairs": c_train,
        "Input resolution": res_in_tr or "-",
        "GT resolution": res_gt_tr or "-",
        "Used for": "Model Training"
    })
    
    # Check local val_id
    val_id_dir = Path("data/raw/val_id")
    c_val, res_in_v, res_gt_v = count_pairs(val_id_dir)
    results.append({
        "Dataset": "Validation ID",
        "Number of pairs": c_val,
        "Input resolution": res_in_v or "-",
        "GT resolution": res_gt_v or "-",
        "Used for": "Model Selection / Metrics"
    })
    
    # Check local val_ood
    val_ood_dir = Path("data/raw/val_ood")
    c_ood, res_in_o, res_gt_o = count_pairs(val_ood_dir)
    results.append({
        "Dataset": "Validation OOD",
        "Number of pairs": c_ood,
        "Input resolution": res_in_o or "-",
        "GT resolution": res_gt_o or "-",
        "Used for": "Robustness Testing"
    })
    
    # Check test
    test_dir = r"C:\Users\Admin\Downloads\Test_NoisyLR"
    c_test, res_in_test = count_test(test_dir)
    results.append({
        "Dataset": "Final Test",
        "Number of pairs": c_test, # Actually just inputs
        "Input resolution": res_in_test or "-",
        "GT resolution": "-",
        "Used for": "Final Inference"
    })
    
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    
    # Write JSON
    with open(out_dir / "final_dataset_accounting.json", "w") as f:
        json.dump(results, f, indent=2)
        
    # Write CSV
    with open(out_dir / "final_dataset_accounting.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Dataset", "Number of pairs", "Input resolution", "GT resolution", "Used for"])
        writer.writeheader()
        writer.writerows(results)
        
    print("Dataset audit complete.")

if __name__ == "__main__":
    main()
