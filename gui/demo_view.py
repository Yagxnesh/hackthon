import os
from pathlib import Path
import numpy as np
import cv2
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, 
    QFileDialog, QFrame, QMessageBox, QGridLayout
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont

from gui.image_viewer import SyncImageViewer
from gui.workers import SingleInferenceWorker
from inference.engine import load_image
from evaluation.metrics import compute_psnr, compute_ssim

class DemoView(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.engine = main_window.engine
        
        self.current_img_path = None
        self.current_gt_path = None
        self.restored_img = None
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 30, 30, 30)
        
        header = QLabel("KLA AI-Based Restoration — Demo Mode")
        header.setFont(QFont("Arial", 28, QFont.Bold))
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)
        
        # Grid layout for Viewers
        grid = QGridLayout()
        
        # 1. Input
        self.lbl_in = QLabel("DEGRADED INPUT")
        self.lbl_in.setAlignment(Qt.AlignCenter)
        self.viewer_in = SyncImageViewer()
        grid.addWidget(self.lbl_in, 0, 0)
        grid.addWidget(self.viewer_in, 1, 0)
        
        # 2. Bicubic Baseline
        self.lbl_bicubic = QLabel("BICUBIC BASELINE")
        self.lbl_bicubic.setAlignment(Qt.AlignCenter)
        self.viewer_bicubic = SyncImageViewer()
        grid.addWidget(self.lbl_bicubic, 0, 1)
        grid.addWidget(self.viewer_bicubic, 1, 1)
        
        # 3. SemiNAFNet (AI)
        self.lbl_out = QLabel("SEMINAFNET RESTORATION")
        self.lbl_out.setAlignment(Qt.AlignCenter)
        self.lbl_out.setStyleSheet("color: #00e676; font-weight: bold;")
        self.viewer_out = SyncImageViewer()
        grid.addWidget(self.lbl_out, 0, 2)
        grid.addWidget(self.viewer_out, 1, 2)
        
        # 4. Ground Truth
        self.lbl_gt = QLabel("GROUND TRUTH (If Available)")
        self.lbl_gt.setAlignment(Qt.AlignCenter)
        self.viewer_gt = SyncImageViewer()
        grid.addWidget(self.lbl_gt, 0, 3)
        grid.addWidget(self.viewer_gt, 1, 3)
        
        layout.addLayout(grid, stretch=1)
        
        # Sync all viewers
        self.viewer_in.view_changed.connect(self.viewer_bicubic.sync_view)
        self.viewer_in.view_changed.connect(self.viewer_out.sync_view)
        self.viewer_in.view_changed.connect(self.viewer_gt.sync_view)
        
        self.viewer_out.view_changed.connect(self.viewer_in.sync_view)
        
        # Metrics Panel
        self.metrics_label = QLabel("Metrics: N/A")
        self.metrics_label.setFont(QFont("Arial", 14))
        self.metrics_label.setAlignment(Qt.AlignCenter)
        self.metrics_label.setStyleSheet("background-color: #222; padding: 10px; border-radius: 5px;")
        layout.addWidget(self.metrics_label)
        
        # Controls
        c_layout = QHBoxLayout()
        
        self.btn_load = QPushButton("Load Image")
        self.btn_load.setFont(QFont("Arial", 14))
        self.btn_load.clicked.connect(self.load_image)
        self.btn_load.setMinimumHeight(50)
        c_layout.addWidget(self.btn_load)
        
        self.btn_run = QPushButton("Run Restoration")
        self.btn_run.setFont(QFont("Arial", 14, QFont.Bold))
        self.btn_run.clicked.connect(self.run_demo)
        self.btn_run.setEnabled(False)
        self.btn_run.setMinimumHeight(50)
        self.btn_run.setStyleSheet("background-color: #0088cc; color: white;")
        c_layout.addWidget(self.btn_run)
        
        self.btn_save = QPushButton("Save Restored Image")
        self.btn_save.setFont(QFont("Arial", 14))
        self.btn_save.clicked.connect(self.save_image)
        self.btn_save.setEnabled(False)
        self.btn_save.setMinimumHeight(50)
        c_layout.addWidget(self.btn_save)
        
        layout.addLayout(c_layout)
        
        self.lbl_status = QLabel("Ready")
        self.lbl_status.setAlignment(Qt.AlignCenter)
        self.lbl_status.setFont(QFont("Arial", 14, italic=True))
        layout.addWidget(self.lbl_status)
        
    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Degraded Image", "", "Image Files (*.png *.jpg *.tif *.tiff *.npy)"
        )
        if file_path:
            self.current_img_path = file_path
            try:
                img = load_image(file_path)
                self.viewer_in.set_image(img)
                self.viewer_bicubic.set_image(None)
                self.viewer_out.set_image(None)
                self.viewer_gt.set_image(None)
                self.restored_img = None
                self.btn_save.setEnabled(False)
                
                # Check for GT
                path_obj = Path(file_path)
                gt_name = path_obj.name.replace("noisy", "clean")
                if "noisy" not in path_obj.name:
                    gt_name = path_obj.name.replace("degraded", "clean")
                    
                gt_path = path_obj.parent / gt_name
                if not gt_path.exists():
                    gt_path = path_obj.parent.parent / "clean" / path_obj.name
                    
                if gt_path.exists():
                    self.current_gt_path = str(gt_path)
                    gt_img = load_image(str(gt_path))
                    self.viewer_gt.set_image(gt_img)
                    self.metrics_label.setText(f"Loaded {path_obj.name} | GT Found.")
                else:
                    self.current_gt_path = None
                    self.metrics_label.setText(f"Loaded {path_obj.name} | No GT available.")
                    
                self.lbl_status.setText("Ready.")
                self.btn_run.setEnabled(True)
            except Exception as e:
                self.lbl_status.setText(f"Error loading: {e}")
                
    def run_demo(self):
        if not self.current_img_path:
            return
            
        self.btn_run.setEnabled(False)
        self.btn_load.setEnabled(False)
        self.btn_save.setEnabled(False)
        self.lbl_status.setText("Running Neural Inference...")
        
        self.worker = SingleInferenceWorker(self.engine, self.current_img_path, 'quality')
        self.worker.finished.connect(self.on_finished)
        self.worker.start()
        
    def on_finished(self, res):
        self.restored_img = res['restored_array']
        self.viewer_out.set_image(self.restored_img)
        
        # Calculate Bicubic
        inp_img = load_image(self.current_img_path)
        h, w = inp_img.shape[:2]
        
        # If model outputs 2x resolution
        out_h, out_w = self.restored_img.shape[:2]
        if out_h != h or out_w != w:
            bicubic = cv2.resize(inp_img, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        else:
            bicubic = inp_img.copy()
            
        self.viewer_bicubic.set_image(bicubic)
        
        # Metrics
        metric_str = f"Input: {w}x{h} | Output: {out_w}x{out_h} | Latency: {res['inference_time_ms']:.1f} ms"
        
        if self.current_gt_path:
            gt_img = load_image(self.current_gt_path)
            # Ensure GT is same shape
            if gt_img.shape[:2] != self.restored_img.shape[:2]:
                gt_img = cv2.resize(gt_img, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
                
            model_psnr = compute_psnr(self.restored_img, gt_img)
            model_ssim = compute_ssim(self.restored_img, gt_img)
            
            bicubic_psnr = compute_psnr(bicubic, gt_img)
            bicubic_ssim = compute_ssim(bicubic, gt_img)
            
            metric_str += f" || SemiNAFNet PSNR: {model_psnr:.2f} (Bicubic: {bicubic_psnr:.2f}) | SSIM: {model_ssim:.4f}"
            
        self.metrics_label.setText(metric_str)
        self.lbl_status.setText("Restoration complete.")
        self.lbl_status.setStyleSheet("color: #00e676;")
        
        self.btn_run.setEnabled(True)
        self.btn_load.setEnabled(True)
        self.btn_save.setEnabled(True)

    def save_image(self):
        if self.restored_img is None:
            return
            
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Restored Image", "restored.png", "PNG Image (*.png)"
        )
        if file_path:
            cv2.imwrite(file_path, cv2.cvtColor(self.restored_img, cv2.COLOR_RGB2BGR) if len(self.restored_img.shape)==3 else self.restored_img)
            self.lbl_status.setText(f"Saved to {file_path}")
