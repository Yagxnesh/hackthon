import os
import torch
import numpy as np
from pathlib import Path
from PIL import Image

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.engine import save_image

def test_save_image():
    # Known model outputs (denormalized values)
    test_values = [0.0, 0.25, 0.5, 0.75, 1.0]
    
    out_dir = PROJECT_ROOT / "results" / "intensity_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print("Testing output mapping logic:")
    print(f"Original Max passed to save_image is ~2.2 (from degraded image)")
    
    for val in test_values:
        # Create a dummy output array full of `val`
        img_np = np.full((10, 10), val, dtype=np.float32)
        
        # Test saving as PNG
        out_path = out_dir / f"test_{val}.png"
        save_image(img_np, out_path, original_max=2.2)
        
        # Read back
        saved_img = np.array(Image.open(out_path))
        saved_val = saved_img[0, 0]
        
        expected = int(val * 255)
        print(f"Model Output: {val:.2f} -> Saved PNG value: {saved_val} (Expected ~{expected})")
        
        # Assert within rounding error
        assert abs(saved_val - expected) <= 1, f"Mismatch: got {saved_val}, expected {expected}"
        
    print("Intensity pipeline test PASSED.")

if __name__ == "__main__":
    test_save_image()
