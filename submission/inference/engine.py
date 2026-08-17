"""
Core inference engine for SemiNAFNet.
Used by both the CLI (evaluate.py) and the GUI to guarantee output consistency.
"""

import os
import sys
import time
from pathlib import Path
from typing import Optional, List, Dict, Any, Union

import numpy as np
from PIL import Image
import torch
from torch.cuda.amp import autocast

# Ensure project root is in path to allow imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.restoration_model import build_model
from data.preprocessing import RobustNormalizer
from inference.infer import RestorationInference


def find_weights(weights_path: Optional[str] = None) -> Optional[str]:
    """Find model weights automatically."""
    if weights_path and os.path.isfile(weights_path):
        return weights_path

    search_dirs = [
        PROJECT_ROOT / 'weights',
        PROJECT_ROOT,
    ]

    for d in search_dirs:
        for name in ['best_model.pt', 'latest.pt', 'final_model.pt']:
            candidate = d / name
            if candidate.is_file():
                return str(candidate)

        if d.is_dir():
            pt_files = sorted(d.glob('*.pt'))
            if pt_files:
                return str(pt_files[-1])

    return None


def load_image(path: Union[str, Path]) -> np.ndarray:
    """Load a single grayscale image, preserving original data."""
    path = Path(path)
    if path.suffix.lower() == '.npy':
        img = np.load(str(path)).astype(np.float32)
    else:
        img = np.array(Image.open(str(path))).astype(np.float32)

    if img.ndim == 3:
        img = img.mean(axis=2)

    return img


def save_image(img: np.ndarray, path: Union[str, Path], original_max: float = 255.0):
    """Save restored image, mapping back to uint8 or uint16."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # If the image is in [0, X] where X <= 2.5 (e.g. [0, 1] or [0, 2.2]), we must map it to [0, 255] for PNG
    if img.max() <= 5.0 and path.suffix.lower() != '.npy':
        img = img * 255.0

    if original_max > 255:
        img_save = np.clip(img, 0, 65535).astype(np.uint16)
    else:
        img_save = np.clip(img, 0, 255).astype(np.uint8)

    Image.fromarray(img_save).save(str(path))


class KLAInferenceEngine:
    """
    Centralized inference engine for SemiNAFNet.
    Guarantees consistency between CLI and GUI.
    """

    def __init__(self, weights_path: Optional[str] = None, device: Optional[str] = None):
        self.device = self._setup_device(device)
        self.weights_file = find_weights(weights_path)
        self.model = self._load_model()
        self.inferencer = RestorationInference(self.model, device=str(self.device), use_amp=True)
        self.normalizer = RobustNormalizer(method='percentile')
        
    def _setup_device(self, device: Optional[str]) -> torch.device:
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        return torch.device(device)

    def _load_model(self) -> torch.nn.Module:
        model = build_model()
        self.model_info = model.get_model_info()
        
        if self.weights_file:
            checkpoint = torch.load(self.weights_file, map_location='cpu', weights_only=False)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
                
        model = model.to(self.device)
        model.eval()
        return model

    def get_model_info(self) -> Dict[str, Any]:
        """Return model metadata."""
        return {
            'weights_file': self.weights_file,
            'device': str(self.device),
            'parameters_M': self.model_info['total_params_M']
        }

    def process_image(self, img_path: Union[str, Path], mode: str = 'fast') -> Dict[str, Any]:
        """
        Process a single image and return the restored image array and metadata.
        """
        img_path = Path(img_path)
        img = load_image(img_path)
        original_max = img.max()

        img_norm = self.normalizer.normalize(img)
        norm_min, norm_max = self.normalizer.get_params()

        tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).float()
        
        start_time = time.perf_counter()
        
        # Inference via RestorationInference wrapper (supports fast and quality TTA)
        output = self.inferencer.restore(tensor, mode=mode)
        
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
            
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        output_np = output.squeeze().cpu().numpy()
        output_denorm = self.normalizer.denormalize(output_np, norm_min, norm_max)

        return {
            'input_array': img,
            'restored_array': output_denorm,
            'input_size': img.shape,
            'output_size': output_np.shape,
            'original_max': original_max,
            'inference_time_ms': elapsed_ms,
            'filename': img_path.name
        }

    def process_directory(self, input_dir: str, output_dir: str, mode: str = 'fast', 
                          progress_callback=None) -> Dict[str, Any]:
        """
        Process a directory of images.
        Provides an optional progress_callback for GUI integration.
        """
        input_path = Path(input_dir)
        out_path = Path(output_dir)
        
        supported_exts = {'.png', '.tif', '.tiff', '.bmp', '.jpg', '.jpeg', '.npy'}
        
        # Search recursively
        all_files = []
        for ext in supported_exts:
            all_files.extend(input_path.rglob(f"*{ext}"))
            all_files.extend(input_path.rglob(f"*{ext.upper()}"))
            
        # Filter out __MACOSX or hidden files and make unique
        image_files = sorted(list(set([
            f for f in all_files
            if f.is_file() and '__MACOSX' not in f.parts and not f.name.startswith('.')
        ])))
        
        if not image_files:
            return {'error': f'No supported images found in {input_dir}'}
        
        results = []
        total_time_ms = 0.0
        
        for i, img_file in enumerate(image_files):
            res = self.process_image(img_file, mode=mode)
            
            # Preserve relative path
            try:
                rel_path = img_file.relative_to(input_path)
            except ValueError:
                rel_path = Path(img_file.name)
                
            out_ext = img_file.suffix if img_file.suffix.lower() != '.npy' else '.png'
            out_file = out_path / rel_path.parent / f"{img_file.stem}{out_ext}"
            
            save_image(res['restored_array'], out_file, res['original_max'])
            
            total_time_ms += res['inference_time_ms']
            results.append({
                'filename': str(rel_path),
                'input_size': f"{res['input_size'][0]}x{res['input_size'][1]}",
                'output_size': f"{res['output_size'][0]}x{res['output_size'][1]}",
                'inference_time_ms': res['inference_time_ms']
            })
            
            # Call progress callback if provided
            if progress_callback:
                progress_callback(i + 1, len(image_files), res)
                
        return {
            'total_images': len(image_files),
            'total_time_s': total_time_ms / 1000.0,
            'average_time_ms': total_time_ms / len(image_files) if image_files else 0.0,
            'results': results,
            'output_dir': str(out_path)
        }

