import os
import json
import hashlib
import time
from pathlib import Path
import numpy as np
from PIL import Image

def calculate_sha256(filepath):
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def validate_outputs(input_dir, output_dir):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Generate test manifest (input files)
    supported_exts = {'.npy', '.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
    input_files = []
    for ext in supported_exts:
        input_files.extend(input_path.rglob(f"*{ext}"))
        input_files.extend(input_path.rglob(f"*{ext.upper()}"))
        
    input_files = sorted(list(set([f for f in input_files if f.is_file() and '__MACOSX' not in f.parts and not f.name.startswith('.')])))
    
    manifest_csv = output_path / "test_manifest.csv"
    validation_csv = output_path / "test_output_validation.csv"
    report_json = output_path / "final_test_report.json"
    
    failed_images = []
    total_latency = 0.0
    
    with open(manifest_csv, "w") as mf, open(validation_csv, "w") as vf:
        mf.write("filename,file_size,sha256,width,height,dtype\n")
        vf.write("filename,input_shape,output_shape,input_min,input_max,output_min,output_max,output_mean,status\n")
        
        for f in input_files:
            try:
                rel_path = f.relative_to(input_path)
            except ValueError:
                rel_path = Path(f.name)
                
            # Read input info
            file_size = f.stat().st_size
            sha256 = calculate_sha256(f)
            
            if f.suffix.lower() == '.npy':
                img_in = np.load(str(f))
            else:
                img_in = np.array(Image.open(str(f)))
            
            mf.write(f"{str(rel_path)},{file_size},{sha256},{img_in.shape[1]},{img_in.shape[0]},{img_in.dtype}\n")
            
            # Check output
            out_ext = f.suffix if f.suffix.lower() != '.npy' else '.png'
            out_file = output_path / rel_path.parent / f"{f.stem}{out_ext}"
            
            status = "PASS"
            if not out_file.exists():
                status = "FAIL (Missing)"
                failed_images.append(str(rel_path))
                vf.write(f"{str(rel_path)},{img_in.shape},MISSING,-,-,-,-,-,{status}\n")
                continue
                
            img_out = np.array(Image.open(str(out_file)))
            
            # Validations
            if np.isnan(img_out).any() or np.isinf(img_out).any():
                status = "FAIL (NaN/Inf)"
                failed_images.append(str(rel_path))
            elif img_out.max() == 0:
                status = "FAIL (Black)"
                failed_images.append(str(rel_path))
            elif img_out.min() == 255 and img_out.max() == 255:
                status = "FAIL (White)"
                failed_images.append(str(rel_path))
                
            vf.write(f"{str(rel_path)},{img_in.shape},{img_out.shape},{img_in.min():.4f},{img_in.max():.4f},{img_out.min()},{img_out.max()},{img_out.mean():.4f},{status}\n")

    # Generate JSON Report
    report = {
        "dataset_path": str(input_path),
        "number_of_images": len(input_files),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "failed_images": len(failed_images),
        "failed_list": failed_images
    }
    
    with open(report_json, "w") as rf:
        json.dump(report, rf, indent=2)
        
    print(f"Validation complete. Processed {len(input_files)} images. {len(failed_images)} failed.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    
    validate_outputs(args.input_dir, args.output_dir)
