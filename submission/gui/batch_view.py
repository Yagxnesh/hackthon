import os
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, 
    QFileDialog, QComboBox, QGroupBox, QFormLayout, QProgressBar,
    QMessageBox, QTableWidget, QTableWidgetItem, QHeaderView
)
from PySide6.QtCore import Qt

from gui.workers import BatchInferenceWorker

class BatchView(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.engine = main_window.engine
        
        self.input_dir = None
        self.output_dir = None
        
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        control_group = QGroupBox("Batch Inference Controls")
        c_layout = QFormLayout()
        
        # Directories
        dir_layout = QHBoxLayout()
        self.lbl_in_dir = QLabel("No input directory selected")
        self.btn_in_dir = QPushButton("Select Input Folder")
        self.btn_in_dir.clicked.connect(self.select_input_dir)
        
        self.lbl_out_dir = QLabel("No output directory selected")
        self.btn_out_dir = QPushButton("Select Output Folder")
        self.btn_out_dir.clicked.connect(self.select_output_dir)
        
        c_layout.addRow(self.btn_in_dir, self.lbl_in_dir)
        c_layout.addRow(self.btn_out_dir, self.lbl_out_dir)
        
        # Mode
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["fast", "quality"])
        c_layout.addRow("Inference Mode:", self.combo_mode)
        
        # Run Button
        self.btn_run = QPushButton("Run Batch Inference")
        self.btn_run.clicked.connect(self.run_batch)
        self.btn_run.setEnabled(False)
        self.btn_run.setStyleSheet("background-color: #005c99; font-weight: bold; padding: 10px;")
        c_layout.addRow("", self.btn_run)
        
        control_group.setLayout(c_layout)
        layout.addWidget(control_group)
        
        # Progress
        progress_group = QGroupBox("Progress")
        p_layout = QVBoxLayout()
        
        self.lbl_status = QLabel("Ready")
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        
        p_layout.addWidget(self.lbl_status)
        p_layout.addWidget(self.progress_bar)
        progress_group.setLayout(p_layout)
        layout.addWidget(progress_group)
        
        # Results Table
        table_group = QGroupBox("Batch Results")
        t_layout = QVBoxLayout()
        
        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["Filename", "Input Size", "Output Size", "Latency (ms)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        
        t_layout.addWidget(self.table)
        table_group.setLayout(t_layout)
        layout.addWidget(table_group, stretch=1)
        
    def select_input_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select Input Directory")
        if d:
            self.input_dir = d
            self.lbl_in_dir.setText(d)
            self.check_ready()
            
    def select_output_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if d:
            self.output_dir = d
            self.lbl_out_dir.setText(d)
            self.check_ready()
            
    def check_ready(self):
        if self.input_dir and self.output_dir:
            self.btn_run.setEnabled(True)
            
    def run_batch(self):
        self.btn_run.setEnabled(False)
        self.table.setRowCount(0)
        self.lbl_status.setText("Starting batch inference...")
        
        mode = self.combo_mode.currentText()
        
        self.worker = BatchInferenceWorker(self.engine, self.input_dir, self.output_dir, mode)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_finished)
        self.worker.error.connect(self.on_error)
        self.worker.start()
        
    def on_progress(self, current, total, res):
        if self.progress_bar.maximum() != total:
            self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
        
        self.lbl_status.setText(f"Processing {current}/{total}: {res['filename']}")
        
        # Add to table
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QTableWidgetItem(res['filename']))
        self.table.setItem(row, 1, QTableWidgetItem(f"{res['input_size'][0]}x{res['input_size'][1]}"))
        self.table.setItem(row, 2, QTableWidgetItem(f"{res['output_size'][0]}x{res['output_size'][1]}"))
        self.table.setItem(row, 3, QTableWidgetItem(f"{res['inference_time_ms']:.1f}"))
        
        # Auto scroll to bottom
        self.table.scrollToBottom()
        
    def on_finished(self, results):
        self.btn_run.setEnabled(True)
        self.lbl_status.setText(
            f"Complete! Processed {results['total_images']} images in {results['total_time_s']:.2f}s "
            f"(Avg: {results['average_time_ms']:.1f} ms/image)."
        )
        QMessageBox.information(self, "Batch Complete", "Batch inference finished successfully!")
        
    def on_error(self, err_msg):
        self.btn_run.setEnabled(True)
        self.lbl_status.setText("Error occurred.")
        QMessageBox.critical(self, "Batch Error", f"Batch inference failed:\n{err_msg}")
