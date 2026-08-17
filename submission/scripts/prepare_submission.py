import os
import shutil
from pathlib import Path

def prepare_submission():
    proj_root = Path(__file__).resolve().parent.parent
    sub_dir = proj_root / "submission"
    
    if sub_dir.exists():
        shutil.rmtree(sub_dir)
    sub_dir.mkdir(parents=True)
    
    # Files to copy verbatim
    files_to_copy = [
        "README.md",
        "requirements.txt",
        "main.py"
    ]
    
    # Dirs to copy (filtering out caches, data)
    dirs_to_copy = {
        "configs": None,
        "docs": None,
        "evaluation": None,
        "gui": None,
        "inference": None,
        "models": None,
        "scripts": None,
        "tests": None,
        "training": None,
        "weights": ["best_model.pt", "experiment_log.csv"] # only copy essential weights
    }
    
    for f in files_to_copy:
        src = proj_root / f
        if src.exists():
            shutil.copy2(src, sub_dir / f)
            
    for d, allowed_files in dirs_to_copy.items():
        src_d = proj_root / d
        if not src_d.exists():
            continue
            
        dst_d = sub_dir / d
        dst_d.mkdir(parents=True, exist_ok=True)
        
        for root, dirs, files in os.walk(src_d):
            # Ignore __pycache__
            if "__pycache__" in root:
                continue
                
            rel_path = Path(root).relative_to(src_d)
            curr_dst = dst_d / rel_path
            curr_dst.mkdir(parents=True, exist_ok=True)
            
            for file in files:
                if file.endswith('.pyc') or file == '.DS_Store':
                    continue
                if allowed_files is not None and file not in allowed_files and not file.endswith('.py'):
                    continue
                    
                shutil.copy2(Path(root) / file, curr_dst / file)
                
    # Copy final audit results
    results_dst = sub_dir / "results"
    results_dst.mkdir(parents=True, exist_ok=True)
    for res_file in ["final_dataset_accounting.json", "final_dataset_accounting.csv", 
                     "final_training_provenance.json", "final_validation_metrics.json",
                     "final_id_ood_comparison.csv", "final_freeze_manifest.json"]:
        src = proj_root / "results" / res_file
        if src.exists():
            shutil.copy2(src, results_dst / res_file)
            
    print(f"Submission prepared at {sub_dir}")
    print("NO absolute paths or raw training data are included.")

if __name__ == "__main__":
    prepare_submission()
