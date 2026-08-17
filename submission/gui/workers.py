import time
from typing import Dict, Any, List

from PySide6.QtCore import QThread, Signal
from inference.engine import KLAInferenceEngine

class SingleInferenceWorker(QThread):
    """Worker to process a single image in the background."""
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, engine: KLAInferenceEngine, img_path: str, mode: str = 'fast'):
        super().__init__()
        self.engine = engine
        self.img_path = img_path
        self.mode = mode

    def run(self):
        try:
            result = self.engine.process_image(self.img_path, mode=self.mode)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


class BatchInferenceWorker(QThread):
    """Worker to process a directory of images in the background."""
    progress = Signal(int, int, dict)  # current, total, last_result
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, engine: KLAInferenceEngine, input_dir: str, output_dir: str, mode: str = 'fast'):
        super().__init__()
        self.engine = engine
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.mode = mode

    def run(self):
        try:
            def callback(current: int, total: int, res: dict):
                self.progress.emit(current, total, res)

            results = self.engine.process_directory(
                self.input_dir, 
                self.output_dir, 
                mode=self.mode, 
                progress_callback=callback
            )
            
            if 'error' in results:
                self.error.emit(results['error'])
            else:
                self.finished.emit(results)
                
        except Exception as e:
            self.error.emit(str(e))


class MetricCalculationWorker(QThread):
    """Worker to compute metrics between restored and ground truth."""
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, restored_array, gt_array):
        super().__init__()
        self.restored = restored_array
        self.gt = gt_array

    def run(self):
        try:
            import numpy as np
            from evaluation.metrics import calculate_psnr, calculate_ssim
            import torch
            
            # Arrays are expected to be float32, possibly [0, 1] or [0, 255]
            # Convert both to [0, 1] for metric calculation
            
            r_norm = self.restored
            g_norm = self.gt
            
            if r_norm.max() > 2.0:
                r_norm = r_norm / 255.0
            if g_norm.max() > 2.0:
                g_norm = g_norm / 255.0
                
            r_norm = np.clip(r_norm, 0, 1)
            g_norm = np.clip(g_norm, 0, 1)
            
            psnr = calculate_psnr(r_norm, g_norm, data_range=1.0)
            ssim = calculate_ssim(r_norm, g_norm, data_range=1.0)
            
            mae = np.mean(np.abs(r_norm - g_norm))
            rmse = np.sqrt(np.mean((r_norm - g_norm)**2))
            
            diff_map = np.abs(r_norm - g_norm)
            
            self.finished.emit({
                'psnr': psnr,
                'ssim': ssim,
                'mae': mae,
                'rmse': rmse,
                'diff_map': diff_map
            })
        except Exception as e:
            self.error.emit(str(e))
