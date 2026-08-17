import os
import numpy as np
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, 
    QFileDialog, QComboBox, QGroupBox, QFormLayout, QFrame,
    QProgressBar, QMessageBox
)
from PySide6.QtCore import Qt

from gui.image_viewer import SyncImageViewer
from gui.workers import SingleInferenceWorker, MetricCalculationWorker

class RestorationView(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.engine = main_window.engine
        
        self.current_img_path = None
        self.input_array = None
        self.restored_array = None
        self.gt_array = None
        
        self.init_ui()
        
    def init_ui(self):
        main_layout = QVBoxLayout(self)
        
        # --- Top Control Bar ---
        control_group = QGroupBox("Inference Controls")
        control_layout = QHBoxLayout()
        
        self.btn_load = QPushButton("Upload Image")
        self.btn_load.setMinimumHeight(40)
        self.btn_load.setStyleSheet("background-color: #555555; color: white; font-weight: bold; border-radius: 5px; padding: 0 15px;")
        self.btn_load.clicked.connect(self.load_image)
        
        self.btn_load_gt = QPushButton("Load Ground Truth (Optional)")
        self.btn_load_gt.setMinimumHeight(40)
        self.btn_load_gt.setStyleSheet("background-color: #555555; color: white; font-weight: bold; border-radius: 5px; padding: 0 15px;")
        self.btn_load_gt.clicked.connect(self.load_gt)
        self.btn_load_gt.setEnabled(False)
        
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["fast", "quality"])
        self.combo_mode.setMinimumHeight(40)
        self.combo_mode.setStyleSheet("background-color: #333333; color: white; border-radius: 5px; padding: 0 10px;")
        
        self.btn_restore = QPushButton("Run Restoration")
        self.btn_restore.setMinimumHeight(40)
        self.btn_restore.clicked.connect(self.run_restoration)
        self.btn_restore.setEnabled(False)
        self.btn_restore.setStyleSheet("background-color: #005c99; font-weight: bold; color: white; border-radius: 5px; padding: 0 15px;")

        self.btn_save = QPushButton("Save Output")
        self.btn_save.setMinimumHeight(40)
        self.btn_save.clicked.connect(self.save_output)
        self.btn_save.setEnabled(False)
        self.btn_save.setStyleSheet("background-color: #008822; font-weight: bold; color: white; border-radius: 5px; padding: 0 15px;")
        
        control_layout.addWidget(self.btn_load)
        control_layout.addWidget(self.btn_load_gt)
        control_layout.addWidget(QLabel("Mode:"))
        control_layout.addWidget(self.combo_mode)
        control_layout.addWidget(self.btn_restore)
        control_layout.addWidget(self.btn_save)
        control_layout.addStretch()
        
        control_group.setLayout(control_layout)
        main_layout.addWidget(control_group)
        
        # --- Image Viewers ---
        viewers_layout = QHBoxLayout()
        
        # Input Viewer
        input_container = QVBoxLayout()
        self.lbl_input = QLabel("Degraded Input")
        self.lbl_input.setAlignment(Qt.AlignCenter)
        self.viewer_input = SyncImageViewer()
        input_container.addWidget(self.lbl_input)
        input_container.addWidget(self.viewer_input)
        
        # Restored Viewer
        restored_container = QVBoxLayout()
        self.lbl_restored = QLabel("SemiNAFNet Restored")
        self.lbl_restored.setAlignment(Qt.AlignCenter)
        self.viewer_restored = SyncImageViewer()
        restored_container.addWidget(self.lbl_restored)
        restored_container.addWidget(self.viewer_restored)
        
        # GT Viewer
        self.gt_container_widget = QWidget()
        gt_container = QVBoxLayout(self.gt_container_widget)
        gt_container.setContentsMargins(0,0,0,0)
        self.lbl_gt = QLabel("Ground Truth")
        self.lbl_gt.setAlignment(Qt.AlignCenter)
        self.viewer_gt = SyncImageViewer()
        gt_container.addWidget(self.lbl_gt)
        gt_container.addWidget(self.viewer_gt)
        self.gt_container_widget.hide() # Hidden until GT is loaded
        
        viewers_layout.addLayout(input_container)
        viewers_layout.addLayout(restored_container)
        viewers_layout.addWidget(self.gt_container_widget)
        
        main_layout.addLayout(viewers_layout, stretch=1)
        
        # Synchronization
        self.viewer_input.view_changed.connect(self.viewer_restored.sync_view)
        self.viewer_input.view_changed.connect(self.viewer_gt.sync_view)
        self.viewer_restored.view_changed.connect(self.viewer_input.sync_view)
        self.viewer_restored.view_changed.connect(self.viewer_gt.sync_view)
        self.viewer_gt.view_changed.connect(self.viewer_input.sync_view)
        self.viewer_gt.view_changed.connect(self.viewer_restored.sync_view)
        
        # --- Bottom Panel (Details & Metrics) ---
        bottom_layout = QHBoxLayout()
        
        # Details Panel
        details_group = QGroupBox("Image Details")
        self.details_layout = QFormLayout()
        self.lbl_file = QLabel("-")
        self.lbl_size = QLabel("-")
        self.lbl_in_range = QLabel("-")
        self.lbl_out_range = QLabel("-")
        self.lbl_latency = QLabel("-")
        
        self.details_layout.addRow("File:", self.lbl_file)
        self.details_layout.addRow("Size:", self.lbl_size)
        self.details_layout.addRow("Input Range:", self.lbl_in_range)
        self.details_layout.addRow("Output Range:", self.lbl_out_range)
        self.details_layout.addRow("Latency:", self.lbl_latency)
        details_group.setLayout(self.details_layout)
        
        # Metrics Panel
        metrics_group = QGroupBox("Metrics (Requires GT)")
        self.metrics_layout = QFormLayout()
        self.lbl_psnr = QLabel("N/A")
        self.lbl_ssim = QLabel("N/A")
        
        self.lbl_psnr.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.lbl_ssim.setStyleSheet("font-size: 16px; font-weight: bold;")
        
        self.metrics_layout.addRow("PSNR:", self.lbl_psnr)
        self.metrics_layout.addRow("SSIM:", self.lbl_ssim)
        metrics_group.setLayout(self.metrics_layout)
        
        bottom_layout.addWidget(details_group, stretch=1)
        bottom_layout.addWidget(metrics_group, stretch=1)
        
        main_layout.addLayout(bottom_layout)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.hide()
        main_layout.addWidget(self.progress_bar)
        
    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Degraded Image", "", "Image Files (*.png *.jpg *.tif *.tiff *.npy)"
        )
        if file_path:
            self.current_img_path = file_path
            self.lbl_file.setText(os.path.basename(file_path))
            
            # Use engine's loader directly to update input view
            from inference.engine import load_image
            try:
                self.input_array = load_image(file_path)
                self.viewer_input.set_image(self.input_array)
                self.lbl_size.setText(f"{self.input_array.shape[0]}x{self.input_array.shape[1]}")
                self.lbl_in_range.setText(f"[{self.input_array.min():.2f}, {self.input_array.max():.2f}]")
                
                self.btn_restore.setEnabled(True)
                self.btn_load_gt.setEnabled(True)
                self.btn_save.setEnabled(False)
                
                # Clear previous outputs
                self.viewer_restored.set_image(None)
                self.viewer_gt.set_image(None)
                self.gt_array = None
                self.gt_container_widget.hide()
                self.reset_metrics()
                
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load image:\n{e}")
                
    def load_gt(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Ground Truth Image", "", "Image Files (*.png *.jpg *.tif *.tiff *.npy)"
        )
        if file_path:
            from inference.engine import load_image
            try:
                self.gt_array = load_image(file_path)
                self.viewer_gt.set_image(self.gt_array)
                self.gt_container_widget.show()
                self.calculate_metrics_if_possible()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load GT:\n{e}")

    def reset_metrics(self):
        self.lbl_psnr.setText("N/A")
        self.lbl_ssim.setText("N/A")
        self.lbl_psnr.setStyleSheet("font-size: 16px; font-weight: bold; color: white;")
        self.lbl_ssim.setStyleSheet("font-size: 16px; font-weight: bold; color: white;")

    def run_restoration(self):
        if not self.current_img_path:
            return
            
        self.btn_restore.setEnabled(False)
        self.progress_bar.setRange(0, 0) # Indeterminate
        self.progress_bar.show()
        
        mode = self.combo_mode.currentText()
        
        self.worker = SingleInferenceWorker(self.engine, self.current_img_path, mode)
        self.worker.finished.connect(self.on_restoration_finished)
        self.worker.error.connect(self.on_restoration_error)
        self.worker.start()
        
    def on_restoration_finished(self, result):
        self.progress_bar.hide()
        self.btn_restore.setEnabled(True)
        
        self.restored_array = result['restored_array']
        self.viewer_restored.set_image(self.restored_array)
        
        self.lbl_out_range.setText(f"[{self.restored_array.min():.2f}, {self.restored_array.max():.2f}]")
        self.lbl_latency.setText(f"{result['inference_time_ms']:.1f} ms")
        self.lbl_size.setText(f"{result['input_size'][0]}x{result['input_size'][1]} → {result['output_size'][0]}x{result['output_size'][1]}")
        
        self.btn_save.setEnabled(True)
        self.calculate_metrics_if_possible()

    def save_output(self):
        if self.restored_array is None:
            return
        import cv2
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Restored Image", "restored_output.png", "PNG Image (*.png);;JPEG Image (*.jpg)"
        )
        if file_path:
            out_img = cv2.cvtColor(self.restored_array, cv2.COLOR_RGB2BGR) if len(self.restored_array.shape) == 3 else self.restored_array
            cv2.imwrite(file_path, out_img)
            QMessageBox.information(self, "Success", f"Image saved successfully to:\n{file_path}")
        
    def on_restoration_error(self, err_msg):
        self.progress_bar.hide()
        self.btn_restore.setEnabled(True)
        QMessageBox.critical(self, "Inference Error", f"Restoration failed:\n{err_msg}")
        
    def calculate_metrics_if_possible(self):
        if self.restored_array is not None and self.gt_array is not None:
            # Need to resize GT to output size if they don't match?
            # For simplicity assume they match or we let the worker fail gracefully
            if self.restored_array.shape != self.gt_array.shape:
                self.lbl_psnr.setText("Size Mismatch")
                return
                
            self.metric_worker = MetricCalculationWorker(self.restored_array, self.gt_array)
            self.metric_worker.finished.connect(self.on_metrics_calculated)
            self.metric_worker.start()
            
    def on_metrics_calculated(self, metrics):
        self.lbl_psnr.setText(f"{metrics['psnr']:.2f} dB")
        self.lbl_ssim.setText(f"{metrics['ssim']:.4f}")
        self.lbl_psnr.setStyleSheet("font-size: 16px; font-weight: bold; color: #00e676;")
        self.lbl_ssim.setStyleSheet("font-size: 16px; font-weight: bold; color: #00e676;")
