"""
True Binary Waterfall Widget
256 rows, dynamic bins, no grid, no reshape
"""

from PyQt5.QtWidgets import QWidget
from PyQt5.QtCore import Qt, pyqtSignal, QRect
from PyQt5.QtGui import QPainter, QColor, QImage
import numpy as np
from core.true_byte_waterfall_engine import build_waterfall, WaterfallConfig, get_bin_index_for_offset


class WaterfallWidget(QWidget):
    """True binary waterfall visualization."""
    
    # Signals
    offset_changed = pyqtSignal(int)  # Emitted when user clicks to scrub
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._data = b''
        self._config = None
        self._matrix = None  # Shape: (256, n_bins)
        self._current_offset = 0
        self._data_len = 0
        
        # Rendering
        self._image = None
        self._min_intensity = 0.0
        self._max_intensity = 1.0
        
        self.setMinimumSize(800, 600)
        self.setMouseTracking(True)
    
    def set_data(self, data: bytes):
        """Set binary data and rebuild waterfall."""
        self._data = data
        self._data_len = len(data)
        self._rebuild_waterfall()
    
    def set_config(self, config: WaterfallConfig):
        """Set waterfall configuration and rebuild."""
        self._config = config
        self._rebuild_waterfall()
    
    def set_current_offset(self, offset: int):
        """Set current playback offset for highlighting."""
        self._current_offset = max(0, min(offset, self._data_len - 1))
        self.update()  # Repaint to show highlight
    
    def _rebuild_waterfall(self):
        """Rebuild waterfall matrix from data and config."""
        if not self._data or not self._config:
            self._matrix = None
            self._image = None
            self.update()
            return
        
        try:
            # Build waterfall matrix
            self._matrix = build_waterfall(self._data, self._config)
            
            # Calculate intensity range
            if self._matrix.size > 0:
                self._min_intensity = float(self._matrix.min())
                self._max_intensity = float(self._matrix.max())
            else:
                self._min_intensity = 0.0
                self._max_intensity = 1.0
            
            # Rebuild image
            self._update_image()
            self.update()
        except Exception as e:
            print(f"Error rebuilding waterfall: {e}")
            self._matrix = None
            self._image = None
            self.update()
    
    def _update_image(self):
        """Update QImage from matrix."""
        if self._matrix is None or self._matrix.size == 0:
            self._image = None
            return
        
        height, width = self._matrix.shape  # (256, n_bins)
        
        # Normalize to [0, 255] for display
        if self._max_intensity > self._min_intensity:
            normalized = (self._matrix - self._min_intensity) / (self._max_intensity - self._min_intensity)
            normalized = np.clip(normalized, 0.0, 1.0)
        else:
            normalized = np.zeros_like(self._matrix, dtype=np.float32)
        
        # Convert to uint8
        img_data = (normalized * 255).astype(np.uint8)
        
        # Create QImage (grayscale)
        self._image = QImage(img_data.data, width, height, width, QImage.Format_Grayscale8)
        self._image = self._image.copy()  # Make copy to avoid memory issues
    
    def paintEvent(self, event):
        """Paint waterfall."""
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.black)
        
        if self._image is None:
            painter.setPen(Qt.white)
            painter.drawText(self.rect(), Qt.AlignCenter, "No data loaded")
            return
        
        # Get widget dimensions
        widget_width = self.width()
        widget_height = self.height()
        
        # Get image dimensions
        img_width = self._image.width()
        img_height = self._image.height()
        
        if img_width == 0 or img_height == 0:
            return
        
        # Fill entire widget height, scale width proportionally
        # This ensures waterfall extends fully vertically
        scale_y = widget_height / img_height
        scaled_width = int(img_width * scale_y)
        scaled_height = widget_height
        
        # If scaled width is wider than widget, center horizontally
        # Otherwise, fill entire width
        x_offset = 0  # Initialize for playhead calculation
        if scaled_width > widget_width:
            # Image is wider - center it
            x_offset = (widget_width - scaled_width) // 2
            target_rect = QRect(x_offset, 0, scaled_width, scaled_height)
            source_rect = QRect(0, 0, img_width, img_height)
            painter.drawImage(target_rect, self._image, source_rect)
        else:
            # Image fits or is narrower - fill entire widget width
            target_rect = QRect(0, 0, widget_width, scaled_height)
            source_rect = QRect(0, 0, img_width, img_height)
            painter.drawImage(target_rect, self._image, source_rect)
        
        # Draw current offset highlight
        if self._config and self._data_len > 0:
            try:
                bin_idx = get_bin_index_for_offset(self._current_offset, self._data_len, self._config)
                n_bins = self._matrix.shape[1] if self._matrix is not None else 0
                
                if 0 <= bin_idx < n_bins:
                    # Calculate column position based on new scaling
                    if scaled_width > widget_width:
                        # Image is wider - use x_offset and scaled_width
                        col_x = x_offset + int((bin_idx / n_bins) * scaled_width)
                    else:
                        # Image fits widget width - use full widget width
                        col_x = int((bin_idx / n_bins) * widget_width)
                    
                    # Draw vertical line from top to bottom of scaled image
                    painter.setPen(QColor(255, 0, 0, 200))  # Red, semi-transparent
                    painter.drawLine(col_x, 0, col_x, scaled_height)
            except Exception as e:
                print(f"Error drawing offset highlight: {e}")
    
    def mousePressEvent(self, event):
        """Handle mouse click for scrubbing."""
        if self._image is None or not self._config or self._data_len == 0:
            return
        
        # Calculate which bin was clicked
        widget_width = self.width()
        widget_height = self.height()
        
        img_width = self._image.width()
        img_height = self._image.height()
        
        if img_width == 0 or img_height == 0:
            return
        
        # Use same scaling as paintEvent: fill widget height
        scale_y = widget_height / img_height
        scaled_width = int(img_width * scale_y)
        
        # Get click position relative to image
        if scaled_width > widget_width:
            # Image is wider - center it
            x_offset = (widget_width - scaled_width) // 2
            click_x = event.x() - x_offset
            if click_x < 0 or click_x >= scaled_width:
                return
            # Convert to bin index using scaled width
            bin_idx = int((click_x / scaled_width) * img_width)
        else:
            # Image fits widget width - use full widget width
            click_x = event.x()
            if click_x < 0 or click_x >= widget_width:
                return
            # Convert to bin index using widget width
            bin_idx = int((click_x / widget_width) * img_width)
        
        if self._matrix is not None:
            n_bins = self._matrix.shape[1]
            bin_idx = max(0, min(bin_idx, n_bins - 1))
            
            # Calculate offset from bin
            bin_size = self._data_len // n_bins if n_bins > 0 else 0
            if bin_size > 0:
                offset = bin_idx * bin_size
                self.set_current_offset(offset)
                self.offset_changed.emit(offset)
