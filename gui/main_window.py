import sys
from pathlib import Path
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QListWidget, QStackedWidget, QLabel, QFrame, QPushButton
)
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QFont

# We will import the views as they are created
from gui.dashboard import DashboardView
from gui.restoration_view import RestorationView
from gui.batch_view import BatchView
from gui.dataset_view import DatasetView
from gui.benchmark_view import BenchmarkView
from gui.training_view import TrainingView
from gui.demo_view import DemoView
from gui.final_test_view import FinalTestView

from inference.engine import KLAInferenceEngine

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SEMINAFNET — Semiconductor Image Restoration")
        
        # Initialize the global engine
        # We start it lazily or immediately depending on requirements
        self.engine = KLAInferenceEngine()
        
        self.init_ui()
        
    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Sidebar
        self.sidebar_widget = QWidget()
        self.sidebar_widget.setFixedWidth(250)
        self.sidebar_widget.setStyleSheet("background-color: #2b2b2b;")
        
        self.sidebar_layout = QVBoxLayout(self.sidebar_widget)
        self.sidebar_layout.setContentsMargins(10, 20, 10, 20)
        self.sidebar_layout.setSpacing(10)
        
        nav_items = [
            "Dashboard",
            "Single Image Restoration",
            "Batch Restoration",
            "Dataset Explorer",
            "Benchmark",
            "Training",
            "Demo Mode",
            "Final Test Inference"
        ]
        
        # Title section above sidebar buttons
        title_label = QLabel("SEMINAFNET")
        title_label.setFont(QFont("Arial", 18, QFont.Bold))
        title_label.setStyleSheet("color: white; background-color: transparent;")
        title_label.setAlignment(Qt.AlignCenter)
        
        subtitle_label = QLabel("AI-Powered Restoration")
        subtitle_label.setFont(QFont("Arial", 10))
        subtitle_label.setStyleSheet("color: #aaaaaa; background-color: transparent; margin-bottom: 20px;")
        subtitle_label.setAlignment(Qt.AlignCenter)
        
        self.sidebar_layout.addWidget(title_label)
        self.sidebar_layout.addWidget(subtitle_label)
        
        # Main content area
        self.content_stack = QStackedWidget()
        self.content_stack.setStyleSheet("background-color: #1e1e1e; color: #ffffff;")
        
        self.pages = {}
        self.buttons = []
        
        for idx, item in enumerate(nav_items):
            # Create clear explicit buttons
            btn = QPushButton(item)
            btn.setFixedHeight(50)
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #3f3f3f;
                    color: white;
                    font-size: 14px;
                    border-radius: 5px;
                    text-align: left;
                    padding-left: 15px;
                }
                QPushButton:hover {
                    background-color: #4f4f4f;
                }
                QPushButton:checked {
                    background-color: #007acc;
                    font-weight: bold;
                }
            """)
            btn.setCheckable(True)
            if idx == 0:
                btn.setChecked(True)
            
            # Connect the button click
            btn.clicked.connect(lambda checked, index=idx: self.switch_page(index))
            self.buttons.append(btn)
            self.sidebar_layout.addWidget(btn)
            
            # Create corresponding page
            if item == "Dashboard":
                page = DashboardView(self)
            elif item == "Single Image Restoration":
                page = RestorationView(self)
            elif item == "Batch Restoration":
                page = BatchView(self)
            elif item == "Dataset Explorer":
                page = DatasetView(self)
            elif item == "Benchmark":
                page = BenchmarkView(self)
            elif item == "Training":
                page = TrainingView(self)
            elif item == "Demo Mode":
                page = DemoView(self)
            elif item == "Final Test Inference":
                page = FinalTestView(self)
            else:
                page = QWidget()
                
            self.content_stack.addWidget(page)
            self.pages[item] = page
            
        self.sidebar_layout.addStretch()
            
        main_layout.addWidget(self.sidebar_widget)
        
        # Divider
        divider = QFrame()
        divider.setFrameShape(QFrame.VLine)
        divider.setFrameShadow(QFrame.Sunken)
        main_layout.addWidget(divider)
        
        main_layout.addWidget(self.content_stack, stretch=1)
        
    def switch_page(self, index):
        # Uncheck all buttons except the selected one
        for i, btn in enumerate(self.buttons):
            btn.setChecked(i == index)
            
        # Switch the stacked widget
        self.content_stack.setCurrentIndex(index)
