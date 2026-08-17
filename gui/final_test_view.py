import os
from pathlib import Path

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, 
    QFileDialog, QGroupBox, QFormLayout, QProgressBar, QMessageBox
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont

from gui.workers import BatchInferenceWorker

class FinalTestView(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.engine = main_window.engine
        
        self.input_dir = None
        self.output_dir = str(Path.home() / "Downloads" / "KLA_Final_Test_Outputs")
        
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        header = QLabel("FINAL COMPETITION TEST INFERENCE")
        header.setFont(QFont("Arial", 24, QFont.Bold))
        header.setStyleSheet("color: #ff3333;")
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)
        
        warning = QLabel(
            "WARNING: The data selected here will be treated as UNSEEN COMPETITION TEST DATA.\n"
            "It will NOT be used for training, validation, model selection, or tuning.\n"
            "Metrics (PSNR/SSIM) will NOT be calculated."
        )
        warning.setStyleSheet("color: #ffaa00; font-weight: bold; background-color: #331100; padding: 15px; border: 1px solid #ff3300;")
        warning.setAlignment(Qt.AlignCenter)
        layout.addWidget(warning)
        
        # Controls
        control_group = QGroupBox("Final Inference Configuration")
        c_layout = QFormLayout()
        
        self.btn_in = QPushButton("Select Test Dataset (e.g. Test_NoisyLR)")
        self.btn_in.clicked.connect(self.select_input)
        self.lbl_in = QLabel("No directory selected")
        c_layout.addRow(self.btn_in, self.lbl_in)
        
        self.btn_out = QPushButton("Select Output Directory")
        self.btn_out.clicked.connect(self.select_output)
        self.lbl_out = QLabel(self.output_dir)
        c_layout.addRow(self.btn_out, self.lbl_out)
        
        info = self.engine.get_model_info()
        c_layout.addRow("Frozen Model:", QLabel(str(info['weights_file'])))
        c_layout.addRow("Parameters:", QLabel(f"{info['parameters_M']} M"))
        c_layout.addRow("Device:", QLabel(str(info['device'])))
        
        control_group.setLayout(c_layout)
        layout.addWidget(control_group)
        
        # Action
        self.btn_run = QPushButton("RUN FINAL TEST")
        self.btn_run.setFont(QFont("Arial", 16, QFont.Bold))
        self.btn_run.setStyleSheet("background-color: #990000; color: white; padding: 15px;")
        self.btn_run.clicked.connect(self.run_final_test)
        self.btn_run.setEnabled(False)
        layout.addWidget(self.btn_run)
        
        # Progress
        progress_group = QGroupBox("Inference Progress")
        p_layout = QVBoxLayout()
        self.lbl_status = QLabel("Ready.")
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        p_layout.addWidget(self.lbl_status)
        p_layout.addWidget(self.progress_bar)
        progress_group.setLayout(p_layout)
        layout.addWidget(progress_group)
        
        # Results Summary
        res_group = QGroupBox("Final Test Summary")
        r_layout = QFormLayout()
        self.lbl_total = QLabel("-")
        self.lbl_avg = QLabel("-")
        self.lbl_time = QLabel("-")
        r_layout.addRow("Images Processed:", self.lbl_total)
        r_layout.addRow("Average Latency:", self.lbl_avg)
        r_layout.addRow("Total Time:", self.lbl_time)
        res_group.setLayout(r_layout)
        layout.addWidget(res_group, stretch=1)
        
    def select_input(self):
        d = QFileDialog.getExistingDirectory(self, "Select Final Test Directory")
        if d:
            d_lower = Path(d).name.lower()
            if "train" in d_lower or "val" in d_lower:
                QMessageBox.critical(
                    self, "Error", 
                    "This directory appears to be the training/validation set and cannot be used for the final test."
                )
                return
                
            self.input_dir = d
            self.lbl_in.setText(d)
            if "Test_NoisyLR" in Path(d).name:
                self.btn_run.setEnabled(True)
            else:
                reply = QMessageBox.question(
                    self, "Confirm Test Dataset", 
                    f"The selected folder '{Path(d).name}' does not contain 'Test_NoisyLR'. Treat it as unseen test data anyway?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No
                )
                if reply == QMessageBox.Yes:
                    self.btn_run.setEnabled(True)
                else:
                    self.input_dir = None
                    self.lbl_in.setText("No directory selected")
                    
    def select_output(self):
        d = QFileDialog.getExistingDirectory(self, "Select Final Output Directory")
        if d:
            self.output_dir = d
            self.lbl_out.setText(d)
            
    def run_final_test(self):
        reply = QMessageBox.question(
            self, "CONFIRM FINAL TEST", 
            "Are you sure you want to run the final inference?\n"
            "This will process the entire folder and save to the output directory.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.No:
            return
            
        self.btn_run.setEnabled(False)
        self.lbl_status.setText("Running final test inference...")
        
        self.worker = BatchInferenceWorker(self.engine, self.input_dir, self.output_dir, mode='quality')
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_finished)
        self.worker.error.connect(self.on_error)
        self.worker.start()
        
    def on_progress(self, current, total, res):
        if self.progress_bar.maximum() != total:
            self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
        self.lbl_status.setText(f"Processing {current}/{total}: {res['filename']}")
        
    def on_finished(self, results):
        self.lbl_status.setText("Final Inference Complete.")
        self.lbl_total.setText(str(results['total_images']))
        self.lbl_avg.setText(f"{results['average_time_ms']:.1f} ms")
        self.lbl_time.setText(f"{results['total_time_s']:.2f} s")
        
        QMessageBox.information(
            self, "Final Test Complete", 
            f"Successfully processed {results['total_images']} images.\n"
            f"Outputs saved to: {results['output_dir']}"
        )
        
    def on_error(self, err_msg):
        self.btn_run.setEnabled(True)
        self.lbl_status.setText("Error occurred.")
        QMessageBox.critical(self, "Inference Error", str(err_msg))
