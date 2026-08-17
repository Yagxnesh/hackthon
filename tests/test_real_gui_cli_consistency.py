import os
import torch
import numpy as np
from pathlib import Path
import subprocess
import shutil

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.engine import KLAInferenceEngine

def test_real_consistency():
    # Find a real image
    val_dir = PROJECT_ROOT / "data" / "raw" / "val_id" / "input"
    if not val_dir.exists():
        print("Val dir not found")
        return
        
    files = list(val_dir.glob("*.npy"))
    if not files:
        print("No files found")
        return
        
    test_img = files[0]
    
    out_dir_cli = PROJECT_ROOT / "results" / "cli_test"
    out_dir_gui = PROJECT_ROOT / "results" / "gui_test"
    
    out_dir_cli.mkdir(parents=True, exist_ok=True)
    out_dir_gui.mkdir(parents=True, exist_ok=True)
    
    # 1. Run Engine (GUI path)
    engine = KLAInferenceEngine(device="cuda" if torch.cuda.is_available() else "cpu")
    res = engine.process_image(test_img, mode='fast')
    pred_gui = res['restored_array']
    
    # 2. Run CLI path
    tmp_input = PROJECT_ROOT / "results" / "tmp_in"
    tmp_input.mkdir(exist_ok=True)
    shutil.copy2(test_img, tmp_input / test_img.name)
    
    cmd = [
        sys.executable, str(PROJECT_ROOT / "evaluation" / "evaluate.py"),
        "--input_dir", str(tmp_input),
        "--output_dir", str(out_dir_cli)
    ]
    subprocess.run(cmd, check=True)
    
    # Read CLI output
    from PIL import Image
    cli_out_path = out_dir_cli / f"{test_img.stem}.png"
    pred_cli = np.array(Image.open(str(cli_out_path))).astype(np.float32)
    
    # The GUI pred was float before save, so simulate save to compare exactly
    from inference.engine import save_image
    gui_out_path = out_dir_gui / f"{test_img.stem}.png"
    save_image(pred_gui, gui_out_path, res['original_max'])
    pred_gui_saved = np.array(Image.open(str(gui_out_path))).astype(np.float32)
    
    # Compare
    diff = np.abs(pred_gui_saved - pred_cli)
    max_diff = diff.max()
    mean_diff = diff.mean()
    rmse = np.sqrt(np.mean(diff ** 2))
    
    print(f"Max absolute difference: {max_diff}")
    print(f"Mean absolute difference: {mean_diff}")
    print(f"RMSE: {rmse}")
    
    assert max_diff == 0.0, "CLI and GUI outputs differ!"
    print("Real GUI/CLI consistency PASSED.")

if __name__ == "__main__":
    test_real_consistency()
