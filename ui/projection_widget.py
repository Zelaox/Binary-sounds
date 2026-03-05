"""
Binary Image Projection Widget

Visualizes raw bytes as a pixel grid:
    data -> reshape(rows, row_width)
    byte -> RGB via palette LUT

No histogram, no waterfall – pure binary image projection.
"""

from PyQt5.QtWidgets import QWidget
from PyQt5.QtCore import Qt, pyqtSignal, QSize, QRect
from PyQt5.QtGui import QPainter, QColor, QImage, QPixmap
import numpy as np
import math

from core.binary_image_projection_engine import (
    ProjectionConfig,
    build_projection,
    build_projection_slice,
    offset_to_row_col,
    row_col_to_offset,
)
from core.file_data_manager import FileDataManager
from ui.view_config import ProjectionViewConfig
from ui.safety_config import ProjectionSafetyConfig


class ProjectionWidget(QWidget):
    """
    RGB projection of binary data.

    - 1 byte = 1 pixel
    - Fixed row width (from ProjectionConfig)
    - Color from registry-driven palette
    """

    # Emitted when user clicks / scrubs to a new offset
    offset_changed = pyqtSignal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._data: bytes = b""
        self._file_path: str | None = None
        self._file_manager: FileDataManager | None = None
        self._config: ProjectionConfig | None = None
        self._view_cfg: ProjectionViewConfig | None = None
        self._safety_cfg: ProjectionSafetyConfig | None = None

        # Store full RGB array instead of QImage
        self._rgb_array: np.ndarray | None = None  # Shape: (height, width, 3) uint8
        self._height_rows: int = 0   # raw height (rows)
        self._row_width: int = 0     # raw width (bytes per row)
        self._data_len: int = 0

        self._scaled_width: int = 0
        self._scaled_height: int = 0
        self._effective_pixel_scale_y: int = 1  # May differ from view_cfg.pixel_scale_y if auto_fit

        self._current_offset: int = 0
        self._last_playhead_row: int = -1  # Track previous playhead row for partial repaint (linear mode)
        # For coordinate-transform projections we track geometry instead of rows
        self._transform_bounds: tuple[float, float, float, float] | None = None  # (min_x, min_y, max_x, max_y)
        self._transform_params: dict | None = None  # Cached merged params used for transform projection
        self._cached_background: QPixmap | None = None  # Cache background pixmap
        self._cached_scale: tuple[int, int] | None = None  # (pixel_scale_x, effective_pixel_scale_y)
        
        # Viewport-based rendering cache
        self._viewport_rows: tuple[int, int] | None = None  # Cached visible row range
        self._viewport_cache: QPixmap | None = None  # Cached viewport pixmap
        self._viewport_cache_range: tuple[int, int] | None = None  # Cached row range

        self.setMouseTracking(True)

    # ------------------------------------------------------------------ API
    def set_data(self, data: bytes) -> None:
        """Set raw binary data and rebuild projection."""
        self._data = data or b""
        self._data_len = len(self._data)
        self._file_path = None
        self._file_manager = None
        self._rebuild_projection()
    
    def set_file_manager(self, file_manager: FileDataManager) -> None:
        """Set file data manager for memory-mapped access."""
        # Close old manager if exists
        if self._file_manager:
            try:
                self._file_manager.close()
            except Exception:
                pass
        
        self._file_manager = file_manager
        if file_manager:
            self._data_len = file_manager.get_data_length()
            self._data = b""  # Clear in-memory data
        self._rebuild_projection()
    
    def set_file_path(self, file_path: str) -> None:
        """Set file path (for memory mapping)."""
        self._file_path = file_path

    def set_config(self, config: ProjectionConfig) -> None:
        """Set projection configuration and rebuild."""
        self._config = config
        self._rebuild_projection()

    def set_view_config(self, view_cfg: ProjectionViewConfig) -> None:
        """Set view (scaling) configuration and update geometry."""
        if view_cfg.pixel_scale_x < 1 or view_cfg.pixel_scale_y < 1:
            raise ValueError(
                f"pixel_scale_x and pixel_scale_y must be >= 1, "
                f"got ({view_cfg.pixel_scale_x}, {view_cfg.pixel_scale_y})"
            )
        # Store old scale to detect changes
        old_scale_x = self._view_cfg.pixel_scale_x if self._view_cfg else 1
        old_scale_y = self._effective_pixel_scale_y if self._view_cfg else 1
        
        self._view_cfg = view_cfg
        # Invalidate viewport cache when view config changes
        self._viewport_cache = None
        self._viewport_cache_range = None
        self._cached_scale = None
        self._update_scaled_metrics()
        self.updateGeometry()
        
        # If scale changed, repaint playhead at new position
        new_scale_x = view_cfg.pixel_scale_x
        new_scale_y = self._effective_pixel_scale_y
        if (old_scale_x != new_scale_x or old_scale_y != new_scale_y) and self._last_playhead_row >= 0:
            # Scale changed - repaint playhead at new position
            self._repaint_playhead_row(self._last_playhead_row)
        
        self.update()
    
    def set_safety_config(self, safety_cfg: ProjectionSafetyConfig) -> None:
        """Set safety configuration and update geometry."""
        if safety_cfg.max_scaled_width < 1 or safety_cfg.max_scaled_height < 1 or safety_cfg.max_total_pixels < 1:
            raise ValueError(
                f"Safety limits must be >= 1, "
                f"got max_w={safety_cfg.max_scaled_width}, "
                f"max_h={safety_cfg.max_scaled_height}, "
                f"max_total={safety_cfg.max_total_pixels}"
            )
        if safety_cfg.policy not in ('strict', 'auto_fit_height'):
            raise ValueError(
                f"Safety policy must be 'strict' or 'auto_fit_height', "
                f"got '{safety_cfg.policy}'"
            )
        self._safety_cfg = safety_cfg
        # Invalidate cache when safety config changes
        self._cached_background = None
        self._cached_scale = None
        self._update_scaled_metrics()
        self.updateGeometry()
        self.update()

    def set_current_offset(self, offset: int) -> None:
        """Set current playback offset for highlighting. Uses partial repaint for performance."""
        try:
            offset = int(offset)
            if self._data_len <= 0:
                old_row = self._last_playhead_row
                self._current_offset = 0
                self._last_playhead_row = -1
                if old_row >= 0:
                    self._repaint_playhead_row(old_row)
                return
            
            old_offset = self._current_offset
            self._current_offset = max(0, min(offset, self._data_len - 1))
            
            # Determine projection type
            projection_type = getattr(self._config, 'projection_type', 'linear') if self._config else 'linear'
            is_transform = projection_type != 'linear' and projection_type
            
            if is_transform:
                # For coordinate transforms, geometry is not aligned to rows.
                # Use full widget update so playhead follows actual coordinates.
                if self._current_offset != old_offset:
                    self.update()
            else:
                # Linear projection - row-based playhead for performance
                if self._row_width > 0 and self._config is not None:
                    current_row, _ = offset_to_row_col(self._current_offset, self._row_width)
                    old_row = self._last_playhead_row
                    self._last_playhead_row = current_row
                    
                    # Only repaint if row changed
                    if current_row != old_row:
                        # Repaint only the affected rows (old and new playhead positions)
                        if old_row >= 0:
                            self._repaint_playhead_row(old_row)
                        if current_row >= 0:
                            self._repaint_playhead_row(current_row)
                else:
                    # Fallback to full update if we can't calculate row
                    self.update()
        except (ValueError, TypeError):
            # Invalid offset - clamp to 0
            old_row = self._last_playhead_row
            self._current_offset = 0
            self._last_playhead_row = -1
            if old_row >= 0:
                self._repaint_playhead_row(old_row)
    
    def get_current_row(self) -> int | None:
        """Get current row index from current offset. Returns None if no data/config."""
        if self._data_len <= 0 or self._row_width <= 0 or self._config is None:
            return None
        row, _ = offset_to_row_col(self._current_offset, self._row_width)
        return row
    
    def get_scaled_row_y(self) -> int | None:
        """Get scaled Y position of current row. Returns None if no data/config/view."""
        row = self.get_current_row()
        if row is None:
            return None
        return row * self._effective_pixel_scale_y
    
    def _get_viewport_info(self) -> tuple[int, int]:
        """
        Get current viewport position and height from scroll area.
        
        Returns:
            tuple[int, int]: (scroll_y, viewport_height) in pixels
        """
        # Get parent scroll area
        parent = self.parent()
        if parent and hasattr(parent, 'verticalScrollBar'):
            # Parent is QScrollArea
            scroll_y = parent.verticalScrollBar().value()
            viewport = parent.viewport()
            viewport_height = viewport.height() if viewport else self.height()
            return (scroll_y, viewport_height)
        
        # Fallback: use widget size
        return (0, self.height())
    
    def _get_viewport_row_range(self) -> tuple[int, int]:
        """
        Calculate visible row range from scroll position.
        
        Returns:
            tuple[int, int]: (start_row, end_row) - inclusive
        """
        if self._row_width <= 0 or self._view_cfg is None:
            return (0, 0)
        
        scroll_y, viewport_height = self._get_viewport_info()
        sy = self._effective_pixel_scale_y
        
        if sy <= 0:
            sy = 1
        
        # Calculate row range from scroll position
        start_row = max(0, scroll_y // sy)
        # Add extra row for partial visibility
        end_row = min(self._height_rows, (scroll_y + viewport_height) // sy + 1)
        
        return (start_row, end_row)

    # ----------------------------------------------------------------- internals
    def _rebuild_projection(self) -> None:
        """
        Rebuild projection metadata (not full RGB array).
        For viewport-based rendering, we don't build the full array here.
        """
        if self._config is None:
            self._rgb_array = None
            self._height_rows = 0
            self._row_width = 0
            self._scaled_width = 0
            self._scaled_height = 0
            self._cached_background = None
            self._cached_scale = None
            self._viewport_cache = None
            self._viewport_cache_range = None
            self._last_playhead_row = -1
            self.updateGeometry()
            self.update()
            return
        
        # Calculate total height in rows from data length
        if self._file_manager:
            self._data_len = self._file_manager.get_data_length()
        elif self._data:
            self._data_len = len(self._data)
        else:
            self._data_len = 0
        
        if self._data_len == 0:
            self._height_rows = 0
            self._row_width = self._config.row_width
            self._rgb_array = None
            self._cached_background = None
            self._cached_scale = None
            self._viewport_cache = None
            self._viewport_cache_range = None
            self._update_scaled_metrics()
            self.updateGeometry()
            self.update()
            return
        
        # Check if using coordinate transform projection
        projection_type = getattr(self._config, 'projection_type', 'linear')
        is_transform = projection_type != 'linear' and projection_type
        
        if is_transform:
            # For coordinate transforms, build full projection
            # Get full data
            if self._file_manager:
                full_data = self._file_manager.get_data_slice(0, self._data_len)
            elif self._data:
                full_data = self._data
            else:
                full_data = b''
            
            # Get sections from parent if available
            sections = None
            if hasattr(self.parent(), '_sections'):
                sections = self.parent()._sections
            
            # Build full projection
            try:
                self._rgb_array = build_projection(full_data, self._config, sections)
                if self._rgb_array.size > 0:
                    self._height_rows, self._row_width, _ = self._rgb_array.shape
                else:
                    self._height_rows = 0
                    self._row_width = 512  # Default for transforms
            except Exception as e:
                print(f"Error building transform projection: {e}")
                self._rgb_array = None
                self._height_rows = 0
                self._row_width = 512
        else:
            # Linear projection - use row_width
            self._row_width = self._config.row_width
            self._height_rows = math.ceil(self._data_len / self._row_width) if self._row_width > 0 else 0
            self._rgb_array = None  # Will be built on-demand for viewport
        
        # Invalidate all caches
        self._cached_background = None
        self._cached_scale = None
        self._viewport_cache = None
        self._viewport_cache_range = None
        self._transform_bounds = None
        self._transform_params = None
        
        try:
            self._update_scaled_metrics()
            # Force widget size update to ensure full rendering
            self.setMinimumSize(self._scaled_width, self._scaled_height)
            self.resize(self._scaled_width, self._scaled_height)
            self.updateGeometry()
            # Force viewport cache rebuild
            if is_transform:
                # For transforms, rebuild full cache
                # Also cache transform parameters and bounds for playhead geometry
                from core.projection_transforms import PROJECTION_TRANSFORMS
                if self._config is None:
                    raise ValueError("Projection config must be set for transform projection")
                if self._config.projection_type not in PROJECTION_TRANSFORMS:
                    raise KeyError(
                        f"Projection '{self._config.projection_type}' not found in PROJECTION_TRANSFORMS registry"
                    )
                transform = PROJECTION_TRANSFORMS[self._config.projection_type]
                default_params = transform.get_default_params()
                user_params = self._config.projection_params or {}
                self._transform_params = {**default_params, **user_params}
                self._transform_bounds = transform.get_bounds(self._data_len, self._transform_params)
                self._rebuild_full_cache()
            else:
                # For linear, use viewport cache
                self._rebuild_viewport_cache()
        except ValueError as exc:
            # Safety limit violations - surface error but don't crash
            error_msg = str(exc)
            print(f"Projection safety limit exceeded: {error_msg}")
            # Store partial state for error display
            self._height_rows = 0
            if rgb.size == 0:
                self._rgb_array = None
                self._height_rows = 0
                self._row_width = self._config.row_width
            else:
                height, width, _ = rgb.shape
                self._height_rows = int(height)
                self._row_width = int(width)

                # Ensure contiguous array for efficient slicing
                if not rgb.flags["C_CONTIGUOUS"]:
                    rgb = np.ascontiguousarray(rgb)
                
                # Store full RGB array (not QImage)
                self._rgb_array = rgb
                # Invalidate cache on rebuild
                self._cached_background = None
                self._cached_scale = None

            self._update_scaled_metrics()
            # Force widget size update to ensure full rendering
            self.setMinimumSize(self._scaled_width, self._scaled_height)
            self.resize(self._scaled_width, self._scaled_height)
            self.updateGeometry()
            # Force full repaint to ensure new layout is visible
            self.update()
        except ValueError as exc:
            # Safety limit violations - surface error but don't crash
            error_msg = str(exc)
            print(f"Projection safety limit exceeded: {error_msg}")
            # Store partial state for error display
            self._rgb_array = None
            self._height_rows = 0
            self._row_width = 0
            self._scaled_width = 0
            self._scaled_height = 0
            self._cached_background = None
            self._cached_scale = None
            self._last_playhead_row = -1
            self.updateGeometry()
            self.update()
            # Re-raise to allow MainWindow to show status message
            raise
        except Exception as exc:
            print(f"Error rebuilding projection: {exc}")
            self._rgb_array = None
            self._height_rows = 0
            self._row_width = 0
            self._scaled_width = 0
            self._scaled_height = 0
            self._cached_background = None
            self._cached_scale = None
            self._last_playhead_row = -1
            self.updateGeometry()
            self.update()

    def _update_scaled_metrics(self) -> None:
        """Recalculate scaled dimensions using view config and safety policy."""
        if self._view_cfg is None or self._row_width <= 0 or self._height_rows <= 0:
            self._scaled_width = 0
            self._scaled_height = 0
            self._effective_pixel_scale_y = 1
            self.setMinimumSize(0, 0)
            return

        if self._safety_cfg is None:
            raise ValueError("Safety config must be set before updating scaled metrics")

        sx = int(self._view_cfg.pixel_scale_x)
        sy = int(self._view_cfg.pixel_scale_y)

        if sx < 1 or sy < 1:
            raise ValueError(f"Invalid pixel scales ({sx}, {sy}); must be >= 1")

        # Compute ideal scaled dimensions
        ideal_scaled_width = self._row_width * sx
        ideal_scaled_height = self._height_rows * sy
        ideal_total_pixels = ideal_scaled_width * ideal_scaled_height * 3

        # Apply safety policy
        if self._safety_cfg.policy == 'strict':
            # Strict: check limits and fail if exceeded
            if ideal_scaled_width > self._safety_cfg.max_scaled_width:
                raise ValueError(
                    f"Scaled width {ideal_scaled_width} exceeds limit "
                    f"{self._safety_cfg.max_scaled_width}"
                )
            if ideal_scaled_height > self._safety_cfg.max_scaled_height:
                raise ValueError(
                    f"Scaled height {ideal_scaled_height} exceeds limit "
                    f"{self._safety_cfg.max_scaled_height}"
                )
            if ideal_total_pixels > self._safety_cfg.max_total_pixels:
                raise ValueError(
                    f"Total pixels {ideal_total_pixels:,} exceeds limit "
                    f"{self._safety_cfg.max_total_pixels:,}"
                )
            # All checks passed - use ideal scales
            self._scaled_width = ideal_scaled_width
            self._scaled_height = ideal_scaled_height
            self._effective_pixel_scale_y = sy

        elif self._safety_cfg.policy == 'auto_fit_height':
            # Auto-fit: adjust vertical scale to fit within limits
            # This policy NEVER fails - it always adjusts to fit
            effective_sy = sy
            
            # Check height limit first
            if ideal_scaled_height > self._safety_cfg.max_scaled_height:
                # Reduce vertical scale to fit height limit
                effective_sy = max(1, self._safety_cfg.max_scaled_height // self._height_rows)
            
            # Recompute with effective scale
            effective_scaled_height = self._height_rows * effective_sy
            effective_scaled_width = self._row_width * sx
            effective_total_pixels = effective_scaled_width * effective_scaled_height * 3
            
            # Check width limit - if exceeded, reduce horizontal scale too
            if effective_scaled_width > self._safety_cfg.max_scaled_width:
                # Reduce horizontal scale (but this affects the view config, so we'll reduce vertical more)
                # Instead, reduce vertical scale further to compensate
                max_allowed_width_rows = self._safety_cfg.max_scaled_width // sx
                if max_allowed_width_rows < self._row_width:
                    # Width is the constraint - reduce vertical scale to fit total pixels
                    effective_sy = max(1, self._safety_cfg.max_total_pixels // (self._row_width * sx * 3) // self._height_rows)
                    effective_scaled_height = self._height_rows * effective_sy
                    effective_scaled_width = self._row_width * sx
                    effective_total_pixels = effective_scaled_width * effective_scaled_height * 3
            
            # Check total pixels limit (may need further reduction)
            if effective_total_pixels > self._safety_cfg.max_total_pixels:
                # Reduce vertical scale further to satisfy total pixel limit
                max_allowed_height = self._safety_cfg.max_total_pixels // (effective_scaled_width * 3)
                if max_allowed_height >= 1:
                    effective_sy = max(1, max_allowed_height // self._height_rows)
                    effective_scaled_height = self._height_rows * effective_sy
                    effective_total_pixels = effective_scaled_width * effective_scaled_height * 3
                else:
                    # Even with scale=1, it's too large - use scale=1 anyway (minimum)
                    effective_sy = 1
                    effective_scaled_height = self._height_rows
                    effective_total_pixels = effective_scaled_width * effective_scaled_height * 3
            
            # Ensure we have at least scale=1
            effective_sy = max(1, effective_sy)
            effective_scaled_height = self._height_rows * effective_sy
            
            self._scaled_width = effective_scaled_width
            self._scaled_height = effective_scaled_height
            self._effective_pixel_scale_y = effective_sy
        else:
            raise ValueError(f"Unknown safety policy: {self._safety_cfg.policy}")

        self.setMinimumSize(self._scaled_width, self._scaled_height)

    def _rebuild_full_cache(self) -> None:
        """Rebuild full projection cache for coordinate transforms."""
        if self._rgb_array is None or self._rgb_array.size == 0:
            self._cached_background = None
            return
        
        height, width, _ = self._rgb_array.shape
        
        # Ensure contiguous
        if not self._rgb_array.flags["C_CONTIGUOUS"]:
            self._rgb_array = np.ascontiguousarray(self._rgb_array)
        
        # Create QImage from full array
        image = QImage(
            self._rgb_array.data,
            width,
            height,
            width * 3,
            QImage.Format_RGB888,
        )
        
        # Convert to QPixmap
        self._cached_background = QPixmap.fromImage(image)
        self._cached_scale = (int(self._view_cfg.pixel_scale_x), self._effective_pixel_scale_y) if self._view_cfg else (1, 1)
    
    def _rebuild_viewport_cache(self) -> None:
        """Rebuild viewport pixmap cache from visible rows only (linear projection only)."""
        # Check if using transform projection - if so, use full cache instead
        projection_type = getattr(self._config, 'projection_type', 'linear')
        if projection_type != 'linear' and projection_type:
            self._rebuild_full_cache()
            return
        
        if self._view_cfg is None or self._row_width <= 0 or self._data_len == 0:
            self._viewport_cache = None
            self._viewport_cache_range = None
            return
        
        # Get visible row range
        start_row, end_row = self._get_viewport_row_range()
        
        if start_row >= end_row or start_row >= self._height_rows:
            self._viewport_cache = None
            self._viewport_cache_range = None
            return
        
        # Check if cache is still valid
        if (self._viewport_cache is not None and 
            self._viewport_cache_range == (start_row, end_row) and
            self._cached_scale == (int(self._view_cfg.pixel_scale_x), self._effective_pixel_scale_y)):
            return  # Cache still valid
        
        try:
            # Calculate byte range for visible rows
            start_offset = start_row * self._row_width
            num_rows = end_row - start_row
            slice_size = num_rows * self._row_width
            # Clamp to actual data length
            slice_size = min(slice_size, self._data_len - start_offset)
            
            if slice_size <= 0:
                self._viewport_cache = None
                self._viewport_cache_range = None
                return
            
            # Get data slice
            if self._file_manager:
                data_slice = self._file_manager.get_data_slice(start_offset, slice_size)
            elif self._data:
                data_slice = self._data[start_offset:start_offset + slice_size]
            else:
                self._viewport_cache = None
                self._viewport_cache_range = None
                return
            
            # Get sections from parent if available
            sections = None
            if hasattr(self.parent(), '_sections'):
                sections = self.parent()._sections
            
            # Build projection for slice
            rgb_slice = build_projection_slice(
                data_slice,
                start_offset,
                self._row_width,
                self._config,
                sections
            )
            
            if rgb_slice.size == 0:
                self._viewport_cache = None
                self._viewport_cache_range = None
                return
            
            slice_height, slice_width, _ = rgb_slice.shape
            
            # Ensure contiguous
            if not rgb_slice.flags["C_CONTIGUOUS"]:
                rgb_slice = np.ascontiguousarray(rgb_slice)
            
            # Create QImage from slice
            slice_image = QImage(
                rgb_slice.data,
                slice_width,
                slice_height,
                slice_width * 3,
                QImage.Format_RGB888,
            )
            
            # Convert to QPixmap (no scaling here - Qt will scale during draw)
            self._viewport_cache = QPixmap.fromImage(slice_image)
            self._viewport_cache_range = (start_row, end_row)
            self._cached_scale = (int(self._view_cfg.pixel_scale_x), self._effective_pixel_scale_y)
            
        except Exception as e:
            print(f"Error rebuilding viewport cache: {e}")
            self._viewport_cache = None
            self._viewport_cache_range = None
    
    def _repaint_playhead_row(self, row: int) -> None:
        """Repaint only a specific row (for playhead updates)."""
        if row < 0 or row >= self._height_rows or self._view_cfg is None:
            return
        
        sy = self._effective_pixel_scale_y
        if sy <= 0:
            sy = 1
        
        y = row * sy
        # Repaint a small region around the playhead line (with some padding)
        dirty_rect = QRect(0, max(0, y - 1), self._scaled_width, sy + 2)
        self.update(dirty_rect)
    
    # ---------------------------------------------------------------- painting
    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        
        # Get the region that needs repainting
        dirty_rect = event.rect()
        
        # Fill only the dirty region with black (not entire widget)
        painter.fillRect(dirty_rect, Qt.black)

        if self._data_len == 0 or self._scaled_width <= 0 or self._scaled_height <= 0:
            painter.setPen(Qt.white)
            painter.drawText(dirty_rect, Qt.AlignCenter, "No data loaded")
            return

        # Draw scaled image according to view config
        if self._view_cfg is None:
            # View config must be set by the caller before painting
            painter.setPen(Qt.white)
            painter.drawText(dirty_rect, Qt.AlignCenter, "No view config")
            return

        # Check if using coordinate transform projection
        projection_type = getattr(self._config, 'projection_type', 'linear')
        is_transform = projection_type != 'linear' and projection_type
        
        if is_transform:
            # For coordinate transforms, use full cached background
            if self._cached_background is None:
                self._rebuild_full_cache()
            
            if self._cached_background is not None:
                # Draw full image with scaling
                sx = int(self._view_cfg.pixel_scale_x)
                sy = self._effective_pixel_scale_y
                source_rect = QRect(0, 0, self._cached_background.width(), self._cached_background.height())
                target_width = source_rect.width() * sx
                target_height = source_rect.height() * sy
                target_rect = QRect(0, 0, target_width, target_height)
                painter.drawPixmap(target_rect, self._cached_background, source_rect)
        else:
            # Linear projection - use viewport cache
            sy = self._effective_pixel_scale_y
            if sy <= 0:
                sy = 1
            
            current_scale = (int(self._view_cfg.pixel_scale_x), sy)
            current_viewport_range = self._get_viewport_row_range()
            
            cache_valid = (
                self._viewport_cache is not None
                and self._viewport_cache_range == current_viewport_range
                and self._cached_scale == current_scale
            )
            
            if not cache_valid:
                self._rebuild_viewport_cache()
            
            # Draw viewport pixmap with scaling (Qt handles it, QScrollArea handles clipping)
            if self._viewport_cache is not None and self._viewport_cache_range is not None:
                start_row, end_row = self._viewport_cache_range
                source_rect = QRect(0, 0, self._viewport_cache.width(), self._viewport_cache.height())
                target_width = source_rect.width() * current_scale[0]
                target_height = source_rect.height() * current_scale[1]
                # Position at correct Y based on start_row
                target_y = start_row * sy
                target_rect = QRect(0, target_y, target_width, target_height)
                painter.drawPixmap(target_rect, self._viewport_cache, source_rect)

        # Draw current offset highlight
        if (
            self._data_len > 0
            and self._row_width > 0
            and self._view_cfg is not None
            and self._scaled_height > 0
        ):
            # Use geometry-aware playhead for coordinate transforms,
            # and row-based horizontal line for linear projection.
            projection_type = getattr(self._config, 'projection_type', 'linear') if self._config else 'linear'
            is_transform = projection_type != 'linear' and projection_type
            
            if is_transform:
                try:
                    self._draw_transform_playhead(painter, dirty_rect)
                except Exception as exc:
                    print(f"Error drawing transform playhead: {exc}")
            else:
                try:
                    row, col = offset_to_row_col(self._current_offset, self._row_width)
                    if 0 <= row < self._height_rows:
                        y = row * self._effective_pixel_scale_y
                        # Only draw if playhead is in dirty region
                        if dirty_rect.y() <= y < dirty_rect.y() + dirty_rect.height():
                            # Full row line (horizontal line at row position)
                            painter.setPen(QColor(255, 0, 0, 200))
                            painter.drawLine(0, y, self._scaled_width, y)
                except Exception as exc:
                    print(f"Error drawing offset highlight: {exc}")

    def _draw_transform_playhead(self, painter: QPainter, dirty_rect: QRect) -> None:
        """Draw geometry-aware playhead for coordinate transform projections."""
        if self._config is None or self._view_cfg is None:
            return
        if self._data_len <= 0 or self._height_rows <= 0 or self._row_width <= 0:
            return
        
        projection_type = getattr(self._config, 'projection_type', 'linear')
        if not projection_type or projection_type == 'linear':
            return
        
        from core.projection_transforms import PROJECTION_TRANSFORMS
        
        if projection_type not in PROJECTION_TRANSFORMS:
            raise KeyError(
                f"Projection '{projection_type}' not found in PROJECTION_TRANSFORMS registry"
            )
        
        # Get current byte value
        if self._file_manager is not None:
            chunk = self._file_manager.get_data_slice(self._current_offset, 1)
            if not chunk:
                return
            byte_value = chunk[0]
        elif self._data and self._current_offset < len(self._data):
            byte_value = self._data[self._current_offset]
        else:
            return
        
        transform = PROJECTION_TRANSFORMS[projection_type]
        
        # Use cached params/bounds if available, otherwise compute
        if self._transform_params is None or self._transform_bounds is None:
            default_params = transform.get_default_params()
            user_params = self._config.projection_params or {}
            self._transform_params = {**default_params, **user_params}
            self._transform_bounds = transform.get_bounds(self._data_len, self._transform_params)
        
        params = self._transform_params
        min_x, min_y, max_x, max_y = self._transform_bounds
        
        if max_x <= min_x or max_y <= min_y:
            return
        
        # Get continuous coordinates from transform
        x, y = transform.project(self._current_offset, int(byte_value), params)
        
        # Map to pixel indices using same bounds logic as rasterizer
        width = self._row_width
        height = self._height_rows
        
        nx = (x - min_x) / (max_x - min_x)
        ny = (y - min_y) / (max_y - min_y)
        ix = int(max(0, min(width - 1, round(nx * (width - 1)))))
        iy = int(max(0, min(height - 1, round(ny * (height - 1)))))
        
        # Map to screen coordinates with scaling
        sx = int(self._view_cfg.pixel_scale_x)
        sy = self._effective_pixel_scale_y
        if sx <= 0 or sy <= 0:
            return
        
        screen_x = ix * sx
        screen_y = iy * sy
        
        # Only draw if within dirty region
        if not (
            dirty_rect.x() <= screen_x < dirty_rect.x() + dirty_rect.width()
            and dirty_rect.y() <= screen_y < dirty_rect.y() + dirty_rect.height()
        ):
            return
        
        # Draw a small circle at the projected position
        radius = max(2, min(sx, sy))
        painter.setPen(QColor(255, 0, 0, 230))
        painter.drawEllipse(QRect(screen_x - radius, screen_y - radius, radius * 2, radius * 2))

    # --------------------------------------------------------- events
    def resizeEvent(self, event) -> None:  # type: ignore[override]
        """Handle widget resize - invalidate background cache."""
        super().resizeEvent(event)
        # Note: We don't invalidate cache on resize since we render full image
        # QScrollArea will handle clipping automatically
    
    # --------------------------------------------------------- interaction
    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if (
            self._rgb_array is None
            or self._config is None
            or self._data_len == 0
            or self._view_cfg is None
        ):
            return

        x = event.x()
        y = event.y()

        if x < 0 or y < 0:
            return

        sx = int(self._view_cfg.pixel_scale_x)
        sy = self._effective_pixel_scale_y

        if sx <= 0 or sy <= 0:
            return

        col = int(x) // sx
        row = int(y) // sy

        if col >= self._row_width or row >= self._height_rows:
            return

        offset = row_col_to_offset(row, col, self._row_width)
        if offset >= self._data_len:
            offset = self._data_len - 1

        self.set_current_offset(offset)
        self.offset_changed.emit(offset)

    # --------------------------------------------------------- sizing hints
    def sizeHint(self) -> QSize:  # type: ignore[override]
        if self._scaled_width > 0 and self._scaled_height > 0:
            return QSize(self._scaled_width, self._scaled_height)
        return QSize(0, 0)

    def minimumSizeHint(self) -> QSize:  # type: ignore[override]
        return self.sizeHint()

