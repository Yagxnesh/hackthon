import os
from pathlib import Path

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, 
    QFileDialog, QListWidget, QGroupBox, QFormLayout, QAbstractItemView
)
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt
import numpy as np

class DatasetView(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.current_dir = None
        self.image_files = []
        
        self.init_ui()
        
    def init_ui(self):
        layout = QHBoxLayout(self)
        
        # Left Panel: Explorer
        left_panel = QWidget()
        l_layout = QVBoxLayout(left_panel)
        
        controls = QGroupBox("Dataset Selection")
        c_layout = QVBoxLayout()
        
        self.btn_load = QPushButton("Select Dataset Folder")
        self.btn_load.clicked.connect(self.load_dataset)
        c_layout.addWidget(self.btn_load)
        
        self.lbl_info = QLabel("No dataset loaded.")
        c_layout.addWidget(self.lbl_info)
        controls.setLayout(c_layout)
        l_layout.addWidget(controls)
        
        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list_widget.currentRowChanged.connect(self.on_selection_changed)
        l_layout.addWidget(self.list_widget)
        
        layout.addWidget(left_panel, stretch=1)
        
        # Right Panel: Preview and Stats
        right_panel = QWidget()
        r_layout = QVBoxLayout(right_panel)
        
        preview_group = QGroupBox("Image Preview")
        p_layout = QVBoxLayout()
        self.lbl_preview = QLabel("Select an image...")
        self.lbl_preview.setAlignment(Qt.AlignCenter)
        self.lbl_preview.setMinimumSize(400, 400)
        p_layout.addWidget(self.lbl_preview)
        preview_group.setLayout(p_layout)
        r_layout.addWidget(preview_group, stretch=1)
        
        stats_group = QGroupBox("Image Statistics")
        s_layout = QFormLayout()
        self.lbl_stat_name = QLabel("-")
        self.lbl_stat_size = QLabel("-")
        self.lbl_stat_min = QLabel("-")
        self.lbl_stat_max = QLabel("-")
        self.lbl_stat_mean = QLabel("-")
        
        s_layout.addRow("Filename:", self.lbl_stat_name)
        s_layout.addRow("Resolution:", self.lbl_stat_size)
        s_layout.addRow("Intensity Min:", self.lbl_stat_min)
        s_layout.addRow("Intensity Max:", self.lbl_stat_max)
        s_layout.addRow("Intensity Mean:", self.lbl_stat_mean)
        stats_group.setLayout(s_layout)
        r_layout.addWidget(stats_group)
        
        layout.addWidget(right_panel, stretch=2)
        
    def load_dataset(self):
        d = QFileDialog.getExistingDirectory(self, "Select Dataset Directory")
        if d:
            self.current_dir = Path(d)
            supported = {'.png', '.tif', '.tiff', '.jpg', '.jpeg', '.npy'}
            self.image_files = sorted([
                f for f in self.current_dir.iterdir()
                if f.is_file() and f.suffix.lower() in supported
            ])
            
            self.lbl_info.setText(f"Loaded {len(self.image_files)} images from:\n{d}")
            self.list_widget.clear()
            for f in self.image_files:
                self.list_widget.addItem(f.name)
                
    def on_selection_changed(self, idx):
        if idx < 0 or idx >= len(self.image_files):
            return
            
        file_path = self.image_files[idx]
        from inference.engine import load_image
        
        try:
            img = load_image(file_path)
            
            # Stats
            self.lbl_stat_name.setText(file_path.name)
            self.lbl_stat_size.setText(f"{img.shape[0]} x {img.shape[1]}")
            self.lbl_stat_min.setText(f"{img.min():.4f}")
            self.lbl_stat_max.setText(f"{img.max():.4f}")
            self.lbl_stat_mean.setText(f"{img.mean():.4f}")
            
            # Preview
            if img.dtype != np.uint8:
                if img.max() <= 1.0:
                    disp = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                else:
                    mi, ma = img.min(), img.max()
                    disp = ((img - mi) / (ma - mi) * 255).astype(np.uint8) if ma > mi else np.zeros_like(img, dtype=np.uint8)
            else:
                disp = img
                
            disp = np.require(disp, requirements=['C_CONTIGUOUS'])
            h, w = disp.shape
            qimg = QImage(disp.data, w, h, w, QImage.Format_Grayscale8)
            pixmap = QPixmap.fromImage(qimg)
            
            # Scaled to fit label
            scaled_pixmap = pixmap.scaled(self.lbl_preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.lbl_preview.setPixmap(scaled_pixmap)
            
            # Keep ref
            self._disp_ref = disp
            
        except Exception as e:
            self.lbl_preview.setText(f"Error loading image: {e}")
