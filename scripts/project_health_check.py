import sys
import os
from pathlib import Path

def print_result(name, passed, message=""):
    status = "[PASS]" if passed else "[FAIL]"
    print(f"{status:6} {name}")
    if message and not passed:
        print(f"       -> {message}")
    elif message:
        print(f"       -> {message}")

def check_health():
    print("========================================")
    print("PROJECT HEALTH CHECK")
    print("========================================\n")
    
    all_passed = True
    
    # 1. Python Version
    py_ver = sys.version_info
    passed = py_ver.major == 3 and py_ver.minor >= 10
    print_result("Python 3.10+", passed, f"Current: {py_ver.major}.{py_ver.minor}")
    all_passed &= passed
    
    # 2. PyTorch & CUDA
    try:
        import torch
        passed = torch.cuda.is_available()
        msg = f"PyTorch {torch.__version__} | CUDA: {torch.version.cuda} | GPU: {torch.cuda.get_device_name(0) if passed else 'None'}"
        print_result("PyTorch & CUDA", passed, msg)
        all_passed &= passed
    except ImportError:
        print_result("PyTorch & CUDA", False, "PyTorch is not installed.")
        all_passed = False
        
    # 3. GUI Dependencies
    try:
        import PySide6
        print_result("GUI Dependencies (PySide6)", True, f"Version: {PySide6.__version__}")
    except ImportError:
        print_result("GUI Dependencies (PySide6)", False, "PySide6 is not installed.")
        all_passed = False
        
    # 4. Core Folders
    root = Path(__file__).resolve().parent.parent
    folders = ['configs', 'data', 'models', 'training', 'evaluation', 'tests']
    missing_folders = [f for f in folders if not (root / f).is_dir()]
    passed = len(missing_folders) == 0
    print_result("Required Directories", passed, f"Missing: {missing_folders}" if not passed else "All core directories present.")
    all_passed &= passed
    
    # 5. Core Scripts
    scripts = ['app.py', 'evaluation/evaluate.py', 'evaluation/benchmark.py']
    missing_scripts = [s for s in scripts if not (root / s).is_file()]
    passed = len(missing_scripts) == 0
    print_result("Required Scripts", passed, f"Missing: {missing_scripts}" if not passed else "All core scripts present.")
    all_passed &= passed
    
    # 6. Checkpoint Availability
    ckpt = root / 'results/final_training_gpu/latest.pt'
    passed = ckpt.exists()
    print_result("Model Checkpoint", passed, "Checkpoint found." if passed else "No checkpoint found. Model is untrained.")
    # We do NOT fail the entire health check if training hasn't finished, it's just a warning
    
    print("\n========================================")
    if all_passed:
        print("STATUS: ALL SYSTEMS GO. Project is healthy.")
    else:
        print("STATUS: WARNING / FAIL. Please fix the missing dependencies or files.")
    print("========================================")

if __name__ == "__main__":
    check_health()
