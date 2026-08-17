import subprocess
import os
from pathlib import Path

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, 
    QTextEdit, QMessageBox, QGroupBox, QComboBox
)
from PySide6.QtCore import QThread, Signal

class TrainingWorker(QThread):
    output_ready = Signal(str)
    finished = Signal(int)
    error = Signal(str)
    
    def __init__(self, config_path: str):
        super().__init__()
        self.config_path = config_path
        self.process = None
        
    def run(self):
        try:
            # Need to get root directory
            project_root = Path(__file__).resolve().parent.parent
            script_path = project_root / 'training' / 'train.py'
            
            cmd = ["python", "-u", str(script_path), "--config", self.config_path]
            
            self.process = subprocess.Popen(
                cmd, 
                stdout=subprocess.PIPE, 
                stderr=subprocess.STDOUT,
                text=True,
                cwd=str(project_root)
            )
            
            for line in iter(self.process.stdout.readline, ""):
                self.output_ready.emit(line)
                if self.isInterruptionRequested():
                    self.process.terminate()
                    break
                    
            self.process.stdout.close()
            ret = self.process.wait()
            self.finished.emit(ret)
            
        except Exception as e:
            self.error.emit(str(e))
            
    def stop(self):
        self.requestInterruption()
        if self.process:
            self.process.terminate()

class TrainingView(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.worker = None
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        controls = QGroupBox("Training Configuration")
        c_layout = QHBoxLayout()
        
        c_layout.addWidget(QLabel("Config File:"))
        self.combo_config = QComboBox()
        self.combo_config.addItems(["configs/train.yaml"])
        c_layout.addWidget(self.combo_config)
        
        self.btn_start = QPushButton("Start Training")
        self.btn_start.clicked.connect(self.start_training)
        self.btn_start.setStyleSheet("background-color: #005c99; font-weight: bold;")
        
        self.btn_stop = QPushButton("Stop Training")
        self.btn_stop.clicked.connect(self.stop_training)
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("background-color: #990000; font-weight: bold;")
        
        c_layout.addWidget(self.btn_start)
        c_layout.addWidget(self.btn_stop)
        c_layout.addStretch()
        controls.setLayout(c_layout)
        layout.addWidget(controls)
        
        # Log View
        log_group = QGroupBox("Training Logs")
        l_layout = QVBoxLayout()
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        self.console.setStyleSheet("background-color: #1e1e1e; color: #d4d4d4; font-family: Consolas, monospace;")
        l_layout.addWidget(self.console)
        log_group.setLayout(l_layout)
        
        layout.addWidget(log_group, stretch=1)
        
    def start_training(self):
        config_path = self.combo_config.currentText()
        
        # SAFETY CHECK: Do not allow final test data in training
        try:
            import yaml
            project_root = Path(__file__).resolve().parent.parent
            full_config_path = project_root / config_path
            with open(full_config_path, 'r') as f:
                cfg = yaml.safe_load(f)
                train_dir = str(cfg.get('data', {}).get('train_dir', ''))
                if "Test_NoisyLR" in train_dir or "test_noisylr" in train_dir.lower():
                    QMessageBox.critical(
                        self, "Error", 
                        "This directory is designated as the final competition test dataset and cannot be used for training or validation."
                    )
                    return
        except Exception as e:
            pass  # If yaml parsing fails, let the training script handle it or fail there
            
        reply = QMessageBox.question(
            self, "Confirm Training", 
            "Training can take several hours and will overwrite the current best model if it improves. Continue?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.No:
            return
            
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.console.clear()
        
        self.worker = TrainingWorker(config_path)
        self.worker.output_ready.connect(self.on_output)
        self.worker.finished.connect(self.on_finished)
        self.worker.error.connect(self.on_error)
        self.worker.start()
        
    def stop_training(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.console.append("\n[GUI] Sent termination signal...")
            self.btn_stop.setEnabled(False)
            
    def on_output(self, text):
        # QScrollBar
        scrollbar = self.console.verticalScrollBar()
        is_at_bottom = scrollbar.value() == scrollbar.maximum()
        
        self.console.insertPlainText(text)
        
        if is_at_bottom:
            scrollbar.setValue(scrollbar.maximum())
            
    def on_finished(self, retcode):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        if retcode == 0:
            self.console.append("\n[GUI] Training finished successfully.")
        else:
            self.console.append(f"\n[GUI] Training exited with code {retcode}.")
            
    def on_error(self, err):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        QMessageBox.critical(self, "Error", f"Failed to start training: {err}")
