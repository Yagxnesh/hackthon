import os
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, 
    QFileDialog, QFrame
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont

from gui.image_viewer import SyncImageViewer
from gui.workers import SingleInferenceWorker

class DemoView(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.engine = main_window.engine
        
        self.current_img_path = None
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(50, 50, 50, 50)
        
        # Header
        header = QLabel("KLA AI-Based Restoration — Demo Mode")
        header.setFont(QFont("Arial", 36, QFont.Bold))
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)
        
        # Viewers
        v_layout = QHBoxLayout()
        
        # Input
        i_container = QVBoxLayout()
        self.lbl_in = QLabel("DEGRADED INPUT")
        self.lbl_in.setFont(QFont("Arial", 20, QFont.Bold))
        self.lbl_in.setAlignment(Qt.AlignCenter)
        self.viewer_in = SyncImageViewer()
        i_container.addWidget(self.lbl_in)
        i_container.addWidget(self.viewer_in)
        v_layout.addLayout(i_container)
        
        # Arrow / Process
        self.lbl_arrow = QLabel("➔")
        self.lbl_arrow.setFont(QFont("Arial", 48, QFont.Bold))
        self.lbl_arrow.setAlignment(Qt.AlignCenter)
        self.lbl_arrow.setFixedWidth(100)
        v_layout.addWidget(self.lbl_arrow)
        
        # Output
        o_container = QVBoxLayout()
        self.lbl_out = QLabel("AI RESTORATION")
        self.lbl_out.setFont(QFont("Arial", 20, QFont.Bold))
        self.lbl_out.setAlignment(Qt.AlignCenter)
        self.viewer_out = SyncImageViewer()
        o_container.addWidget(self.lbl_out)
        o_container.addWidget(self.viewer_out)
        v_layout.addLayout(o_container)
        
        layout.addLayout(v_layout, stretch=1)
        
        self.viewer_in.view_changed.connect(self.viewer_out.sync_view)
        self.viewer_out.view_changed.connect(self.viewer_in.sync_view)
        
        # Controls
        c_layout = QHBoxLayout()
        c_layout.addStretch()
        
        self.btn_load = QPushButton("Load Demo Image")
        self.btn_load.setFont(QFont("Arial", 16))
        self.btn_load.clicked.connect(self.load_image)
        self.btn_load.setMinimumHeight(60)
        self.btn_load.setMinimumWidth(250)
        c_layout.addWidget(self.btn_load)
        
        self.btn_run = QPushButton("Run Restoration")
        self.btn_run.setFont(QFont("Arial", 16))
        self.btn_run.clicked.connect(self.run_demo)
        self.btn_run.setEnabled(False)
        self.btn_run.setMinimumHeight(60)
        self.btn_run.setMinimumWidth(250)
        self.btn_run.setStyleSheet("background-color: #0088cc; font-weight: bold; color: white;")
        c_layout.addWidget(self.btn_run)
        
        c_layout.addStretch()
        layout.addLayout(c_layout)
        
        # Status text for animation
        self.lbl_status = QLabel("")
        self.lbl_status.setFont(QFont("Arial", 18, QFont.Italic))
        self.lbl_status.setAlignment(Qt.AlignCenter)
        self.lbl_status.setStyleSheet("color: #aaaaaa;")
        layout.addWidget(self.lbl_status)
        
    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Demo Image", "", "Image Files (*.png *.jpg *.tif *.tiff *.npy)"
        )
        if file_path:
            self.current_img_path = file_path
            from inference.engine import load_image
            try:
                img = load_image(file_path)
                self.viewer_in.set_image(img)
                self.viewer_out.set_image(None)
                self.lbl_status.setText("Ready.")
                self.btn_run.setEnabled(True)
            except Exception as e:
                self.lbl_status.setText(f"Error loading: {e}")
                
    def run_demo(self):
        if not self.current_img_path:
            return
            
        self.btn_run.setEnabled(False)
        self.btn_load.setEnabled(False)
        
        # Simple text animation while we wait
        messages = [
            "Detecting degradation...",
            "Noise-aware feature extraction...",
            "Super-resolution reconstruction...",
            "Structure-preserving refinement..."
        ]
        
        self.animation_step = 0
        self.timer = QTimer()
        self.timer.timeout.connect(lambda: self._anim_tick(messages))
        self.timer.start(500)
        
        self.worker = SingleInferenceWorker(self.engine, self.current_img_path, 'fast')
        self.worker.finished.connect(self.on_finished)
        self.worker.start()
        
    def _anim_tick(self, messages):
        if self.animation_step < len(messages):
            self.lbl_status.setText(messages[self.animation_step])
            self.animation_step += 1
            
    def on_finished(self, res):
        self.timer.stop()
        self.viewer_out.set_image(res['restored_array'])
        self.lbl_status.setText(f"Restoration complete in {res['inference_time_ms']:.1f} ms.")
        self.lbl_status.setStyleSheet("color: #00e676;")
        
        self.btn_run.setEnabled(True)
        self.btn_load.setEnabled(True)
