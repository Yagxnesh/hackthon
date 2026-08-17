"""
Main entry point for the KLA SemiNAFNet GUI.
"""

import sys
import os
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QIcon
import qdarkstyle

from gui.main_window import MainWindow

def main():
    app = QApplication(sys.path)
    app.setApplicationName("SEMINAFNET")
    app.setOrganizationName("KLA Hackathon")
    
    # Optional: apply dark theme
    app.setStyleSheet(qdarkstyle.load_stylesheet(qt_api='pyside6'))
    
    window = MainWindow()
    window.resize(1400, 900)
    window.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
