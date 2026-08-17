import time
import torch
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, 
    QSpinBox, QGroupBox, QFormLayout, QComboBox
)
from PySide6.QtCore import QThread, Signal

class BenchmarkWorker(QThread):
    finished = Signal(dict)
    progress = Signal(str)
    error = Signal(str)
    
    def __init__(self, engine, warmup, runs, mode):
        super().__init__()
        self.engine = engine
        self.warmup = warmup
        self.runs = runs
        self.mode = mode
        
    def run(self):
        try:
            device = self.engine.device
            model = self.engine.model
            use_amp = True if device.type == 'cuda' else False
            
            # Dummy tensor (256x256 scaled to appropriate size if needed, we'll just use 128x128 as baseline)
            dummy_input = torch.randn(1, 1, 128, 128).to(device)
            
            self.progress.emit(f"Running {self.warmup} warmup iterations...")
            with torch.no_grad():
                from torch.cuda.amp import autocast
                for _ in range(self.warmup):
                    with autocast(enabled=use_amp):
                        if self.mode == 'fast':
                            _ = model(dummy_input)
                        else:
                            _ = self.engine.inferencer.restore_quality(dummy_input)
            if device.type == 'cuda':
                torch.cuda.synchronize()
                
            self.progress.emit(f"Running {self.runs} benchmark iterations...")
            latencies = []
            
            for _ in range(self.runs):
                start = time.perf_counter()
                with torch.no_grad():
                    with autocast(enabled=use_amp):
                        if self.mode == 'fast':
                            _ = model(dummy_input)
                        else:
                            _ = self.engine.inferencer.restore_quality(dummy_input)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                end = time.perf_counter()
                latencies.append((end - start) * 1000.0)
                
            import numpy as np
            res = {
                'avg': np.mean(latencies),
                'median': np.median(latencies),
                'p95': np.percentile(latencies, 95),
                'min': np.min(latencies),
                'max': np.max(latencies),
                'throughput': 1000.0 / np.mean(latencies)
            }
            self.finished.emit(res)
            
        except Exception as e:
            self.error.emit(str(e))

class BenchmarkView(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.engine = main_window.engine
        
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        group = QGroupBox("Benchmark Configuration")
        form = QFormLayout()
        
        self.spin_warmup = QSpinBox()
        self.spin_warmup.setRange(0, 100)
        self.spin_warmup.setValue(10)
        
        self.spin_runs = QSpinBox()
        self.spin_runs.setRange(1, 1000)
        self.spin_runs.setValue(100)
        
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["fast", "quality"])
        
        form.addRow("Warmup Iterations:", self.spin_warmup)
        form.addRow("Benchmark Iterations:", self.spin_runs)
        form.addRow("Mode:", self.combo_mode)
        
        self.btn_run = QPushButton("Run Benchmark")
        self.btn_run.clicked.connect(self.run_benchmark)
        self.btn_run.setStyleSheet("background-color: #005c99; font-weight: bold;")
        form.addRow("", self.btn_run)
        
        group.setLayout(form)
        layout.addWidget(group)
        
        self.lbl_status = QLabel("Ready.")
        layout.addWidget(self.lbl_status)
        
        res_group = QGroupBox("Benchmark Results")
        r_form = QFormLayout()
        self.lbl_avg = QLabel("-")
        self.lbl_median = QLabel("-")
        self.lbl_p95 = QLabel("-")
        self.lbl_throughput = QLabel("-")
        
        r_form.addRow("Average Latency:", self.lbl_avg)
        r_form.addRow("Median Latency:", self.lbl_median)
        r_form.addRow("95th Percentile:", self.lbl_p95)
        r_form.addRow("Throughput:", self.lbl_throughput)
        
        res_group.setLayout(r_form)
        layout.addWidget(res_group, stretch=1)
        
    def run_benchmark(self):
        self.btn_run.setEnabled(False)
        self.lbl_avg.setText("-")
        self.lbl_median.setText("-")
        self.lbl_p95.setText("-")
        self.lbl_throughput.setText("-")
        
        self.worker = BenchmarkWorker(
            self.engine, 
            self.spin_warmup.value(), 
            self.spin_runs.value(),
            self.combo_mode.currentText()
        )
        self.worker.progress.connect(self.lbl_status.setText)
        self.worker.finished.connect(self.on_finished)
        self.worker.error.connect(self.on_error)
        self.worker.start()
        
    def on_finished(self, res):
        self.lbl_status.setText("Benchmark complete.")
        self.btn_run.setEnabled(True)
        self.lbl_avg.setText(f"{res['avg']:.2f} ms")
        self.lbl_median.setText(f"{res['median']:.2f} ms")
        self.lbl_p95.setText(f"{res['p95']:.2f} ms")
        self.lbl_throughput.setText(f"{res['throughput']:.1f} FPS")
        
    def on_error(self, err):
        self.lbl_status.setText(f"Error: {err}")
        self.btn_run.setEnabled(True)
