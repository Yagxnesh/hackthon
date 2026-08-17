import torch
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
    QGroupBox, QFormLayout, QGridLayout, QFrame
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont

class DashboardView(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.engine = main_window.engine
        
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        title = QLabel("Dashboard")
        title.setFont(QFont("Arial", 24, QFont.Bold))
        layout.addWidget(title)
        
        # Grid layout for cards
        grid = QGridLayout()
        
        # --- Model Card ---
        model_group = QGroupBox("Model Information")
        m_form = QFormLayout()
        
        info = self.engine.get_model_info()
        
        m_form.addRow("Architecture:", QLabel("SemiNAFNet"))
        m_form.addRow("Parameters:", QLabel(f"{info['parameters_M']} M"))
        m_form.addRow("Supported Input:", QLabel("128x128, 256x256"))
        m_form.addRow("Supported Output:", QLabel("256x256, 512x512"))
        m_form.addRow("Tasks:", QLabel("Speckle Noise, Gaussian, SR"))
        
        model_group.setLayout(m_form)
        grid.addWidget(model_group, 0, 0)
        
        # --- Hardware Card ---
        hw_group = QGroupBox("Hardware Status")
        h_form = QFormLayout()
        
        has_cuda = torch.cuda.is_available()
        h_form.addRow("CUDA Available:", QLabel("Yes" if has_cuda else "No"))
        if has_cuda:
            h_form.addRow("GPU Name:", QLabel(torch.cuda.get_device_name(0)))
            mem_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            h_form.addRow("VRAM Total:", QLabel(f"{mem_total:.1f} GB"))
            
        h_form.addRow("Current Device:", QLabel(info['device']))
        
        hw_group.setLayout(h_form)
        grid.addWidget(hw_group, 0, 1)
        
        # --- Metrics Card ---
        met_group = QGroupBox("Current Best Metrics")
        met_form = QFormLayout()
        
        # We read these dynamically or display placeholders
        met_form.addRow("ID Validation PSNR:", QLabel("Not evaluated yet"))
        met_form.addRow("ID Validation SSIM:", QLabel("Not evaluated yet"))
        met_form.addRow("OOD Validation PSNR:", QLabel("Not evaluated yet"))
        met_form.addRow("OOD Validation SSIM:", QLabel("Not evaluated yet"))
        
        met_group.setLayout(met_form)
        grid.addWidget(met_group, 1, 0, 1, 2)
        
        layout.addLayout(grid)
        layout.addStretch()
