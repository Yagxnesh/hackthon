import sys
from pathlib import Path
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QListWidget, QStackedWidget, QLabel, QFrame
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
        self.sidebar = QListWidget()
        self.sidebar.setFixedWidth(250)
        self.sidebar.setObjectName("Sidebar")
        
        # We can style the sidebar nicely
        self.sidebar.setStyleSheet("""
            QListWidget {
                background-color: #2b2b2b;
                color: #e0e0e0;
                border: none;
                font-size: 14px;
            }
            QListWidget::item {
                padding: 15px 20px;
                border-bottom: 1px solid #333333;
            }
            QListWidget::item:selected {
                background-color: #007acc;
                color: white;
                border-left: 4px solid #005c99;
            }
            QListWidget::item:hover:!selected {
                background-color: #3f3f3f;
            }
        """)
        
        nav_items = [
            "Dashboard",
            "Single Image Restoration",
            "Batch Restoration",
            "Dataset Explorer",
            "Metrics & Comparison",
            "Benchmark",
            "Training Monitor",
            "Experiment Results",
            "Demo Mode",
            "Final Test Inference"
        ]
        
        self.sidebar.addItems(nav_items)
        
        # Title section above sidebar
        sidebar_container = QWidget()
        sidebar_layout = QVBoxLayout(sidebar_container)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(0)
        
        title_label = QLabel("SEMINAFNET")
        title_label.setFont(QFont("Arial", 18, QFont.Bold))
        title_label.setStyleSheet("color: white; background-color: #1e1e1e; padding: 20px 15px;")
        
        subtitle_label = QLabel("AI-Powered Restoration")
        subtitle_label.setFont(QFont("Arial", 10))
        subtitle_label.setStyleSheet("color: #aaaaaa; background-color: #1e1e1e; padding: 0px 15px 20px 15px;")
        
        sidebar_layout.addWidget(title_label)
        sidebar_layout.addWidget(subtitle_label)
        sidebar_layout.addWidget(self.sidebar)
        
        # Main content area
        self.content_stack = QStackedWidget()
        self.content_stack.setStyleSheet("background-color: #1e1e1e; color: #ffffff;")
        
        # Placeholders for views
        self.pages = {}
        for idx, item in enumerate(nav_items):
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
            elif item == "Training Monitor":
                page = TrainingView(self)
            elif item == "Demo Mode":
                page = DemoView(self)
            elif item == "Final Test Inference":
                page = FinalTestView(self)
            else:
                page = QWidget()
                layout = QVBoxLayout(page)
                label = QLabel(f"Placeholder for {item}")
                label.setAlignment(Qt.AlignCenter)
                label.setFont(QFont("Arial", 24))
                layout.addWidget(label)
                
            self.content_stack.addWidget(page)
            self.pages[item] = page
            
        main_layout.addWidget(sidebar_container)
        
        # Divider
        divider = QFrame()
        divider.setFrameShape(QFrame.VLine)
        divider.setFrameShadow(QFrame.Sunken)
        main_layout.addWidget(divider)
        
        main_layout.addWidget(self.content_stack, stretch=1)
        
        # Connect sidebar to stack
        self.sidebar.currentRowChanged.connect(self.content_stack.setCurrentIndex)
        self.sidebar.setCurrentRow(0)
