from PySide6.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsPixmapItem
from PySide6.QtCore import Qt, Signal, QRectF
from PySide6.QtGui import QImage, QPixmap, QPainter, QWheelEvent, QMouseEvent
import numpy as np

class SyncImageViewer(QGraphicsView):
    """
    A professional image viewer supporting zoom, pan, and synchronization
    with other viewers (e.g., Input, Restored, GT).
    """
    view_changed = Signal(QRectF)  # Emitted when viewport changes (pan/zoom)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.pixmap_item = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmap_item)
        
        # Setup viewing properties
        self.setRenderHint(QPainter.Antialiasing, False)  # Disable AA for accurate pixel view
        self.setRenderHint(QPainter.SmoothPixmapTransform, False) # Nearest neighbor for sharp pixels
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        
        # State
        self._zoom = 0
        self.is_syncing = False
        
    def set_image(self, image_data: np.ndarray):
        """Set image from numpy array (grayscale float or uint)."""
        if image_data is None:
            self.pixmap_item.setPixmap(QPixmap())
            return
            
        # Convert to uint8 for QImage
        if image_data.dtype != np.uint8:
            if image_data.max() <= 1.0: # assume [0,1] float
                display_data = (np.clip(image_data, 0, 1) * 255).astype(np.uint8)
            else:
                # scale to 0-255 based on min/max for visualization
                img_min = image_data.min()
                img_max = image_data.max()
                if img_max > img_min:
                    display_data = ((image_data - img_min) / (img_max - img_min) * 255).astype(np.uint8)
                else:
                    display_data = np.zeros_like(image_data, dtype=np.uint8)
        else:
            display_data = image_data
            
        h, w = display_data.shape
        # QImage Format_Grayscale8 requires bytes aligned to 32 bits per row.
        # numpy arrays are usually contiguous, but just in case:
        display_data = np.require(display_data, requirements=['C_CONTIGUOUS'])
        
        qimg = QImage(display_data.data, w, h, w, QImage.Format_Grayscale8)
        # Keep a reference to the numpy array so it doesn't get garbage collected
        self._display_data_ref = display_data 
        
        self.pixmap_item.setPixmap(QPixmap.fromImage(qimg))
        self.scene.setSceneRect(QRectF(self.pixmap_item.pixmap().rect()))
        self.fit_to_screen()
        
    def fit_to_screen(self):
        self.fitInView(self.scene.sceneRect(), Qt.KeepAspectRatio)
        self._zoom = 0
        self._emit_view_changed()

    def zoom_1to1(self):
        self.resetTransform()
        self._zoom = 0
        self._emit_view_changed()

    def wheelEvent(self, event: QWheelEvent):
        if event.angleDelta().y() > 0:
            factor = 1.25
            self._zoom += 1
        else:
            factor = 0.8
            self._zoom -= 1
            
        self.scale(factor, factor)
        self._emit_view_changed()

    def mouseReleaseEvent(self, event: QMouseEvent):
        super().mouseReleaseEvent(event)
        self._emit_view_changed()

    def _emit_view_changed(self):
        if not self.is_syncing:
            rect = self.mapToScene(self.viewport().rect()).boundingRect()
            self.view_changed.emit(rect)

    def sync_view(self, rect: QRectF):
        """Called by other viewers to synchronize."""
        self.is_syncing = True
        self.fitInView(rect, Qt.KeepAspectRatio)
        self.is_syncing = False
