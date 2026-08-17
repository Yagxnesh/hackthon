import os
from pathlib import Path
import json

def inspect_dir(path_str):
    path = Path(path_str)
    if not path.exists():
        return {"error": "Path does not exist"}
        
    info = {
        "num_files": 0,
        "extensions": {},
        "folder_structure": [],
        "sample_files": []
    }
    
    for root, dirs, files in os.walk(path):
        rel_root = Path(root).relative_to(path)
        if str(rel_root) != '.':
            info["folder_structure"].append(str(rel_root))
            
        for f in files:
            info["num_files"] += 1
            ext = Path(f).suffix.lower()
            info["extensions"][ext] = info["extensions"].get(ext, 0) + 1
            if len(info["sample_files"]) < 5:
                info["sample_files"].append(os.path.join(str(rel_root), f))
                
    return info

def main():
    train_dir = r"C:\Users\Admin\Downloads\train"
    test_dir = r"C:\Users\Admin\Downloads\Test_NoisyLR"
    
    train_info = inspect_dir(train_dir)
    test_info = inspect_dir(test_dir)
    
    result = {
        "train": train_info,
        "test": test_info
    }
    
    with open("dataset_inspection.json", "w") as f:
        json.dump(result, f, indent=2)

if __name__ == "__main__":
    main()
