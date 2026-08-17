import os
import sys
from pathlib import Path
import pytest
import numpy as np
import torch

# Add root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.engine import KLAInferenceEngine, load_image

def test_inference_engine_consistency():
    """
    Test that KLAInferenceEngine produces identical numerical
    output regardless of how it's called (CLI path vs GUI path).
    """
    # 1. Setup Engine
    engine = KLAInferenceEngine()
    
    # Create a dummy image
    dummy_img = np.random.uniform(-0.3, 2.2, (128, 128)).astype(np.float32)
    dummy_img_path = str(PROJECT_ROOT / "tests" / "dummy_test_img.npy")
    np.save(dummy_img_path, dummy_img)
    
    # 2. Run Single Image (GUI Path)
    result_gui = engine.process_image(dummy_img_path)
    output_gui = result_gui['restored_array']
    
    # 3. Run Batch (CLI Path equivalent)
    # create a tiny temp dir
    import tempfile
    with tempfile.TemporaryDirectory() as d_in, tempfile.TemporaryDirectory() as d_out:
        np.save(os.path.join(d_in, "dummy_test_img.npy"), dummy_img)
        
        engine.process_directory(d_in, d_out)
        
        output_cli_path = os.path.join(d_out, "dummy_test_img.png")
        
        # We need to verify the output shape matches what we expect
        # PNG will be uint8/uint16
        from PIL import Image
        output_cli_img = np.array(Image.open(output_cli_path))
        
    # Scale GUI output to match the saved PNG (which scales by 255 for low-range images)
    output_gui_scaled = np.clip(output_gui * 255.0, 0, 255).astype(np.float32)
    output_cli_float = output_cli_img.astype(np.float32)
    
    # 4. Compare Outputs
    assert output_gui_scaled.shape == output_cli_float.shape, "Shape mismatch between GUI and CLI outputs"
    
    diff = np.abs(output_gui_scaled - output_cli_float)
    max_diff = np.max(diff)
    rmse = np.sqrt(np.mean(diff ** 2))
    
    assert rmse < 1.5, f"Numerical mismatch (RMSE={rmse:.4f})"
    assert max_diff < 5.0, f"Maximum difference too large ({max_diff:.4f})"
    
    # Clean up
    if os.path.exists(dummy_img_path):
        os.remove(dummy_img_path)
        
    print("Test passed: Engine consistency verified.")

if __name__ == "__main__":
    test_inference_engine_consistency()
