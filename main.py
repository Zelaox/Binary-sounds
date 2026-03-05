"""
Binary Image Projection Viewer
Registry-driven, no hardcodes in config, no fallbacks, fail fast.
"""

import sys
import os
import logging
from datetime import datetime
from pathlib import Path
import numpy as np

# Set up logger for main UI
logger = logging.getLogger('main_ui')
if not logger.handlers:
    logs_dir = Path('logs')
    logs_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = logs_dir / f'main_ui_{timestamp}.log'
    
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    file_handler.setLevel(logging.DEBUG)
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(
        '[UI] %(asctime)s.%(msecs)03d %(levelname)s: %(message)s',
        datefmt='%H:%M:%S'
    ))
    console_handler.setLevel(logging.INFO)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.setLevel(logging.DEBUG)
    
    logger.info(f"Main UI logging initialized: {log_file}")
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QVBoxLayout,
    QWidget,
    QMenuBar,
    QAction,
    QFileDialog,
    QStatusBar,
    QScrollArea,
    QDialog,
    QDesktopWidget,
    QMessageBox,
)
from PyQt5.QtCore import QElapsedTimer

from core.binary_image_projection_engine import (
    ProjectionConfig,
    validate_color_palettes,
    build_projection,
)
from core.audio_generation_engine import (
    AudioConfig,
    validate_audio_generators,
    generate_audio,
)
from core.binary_parser_engine import (
    detect_format,
    validate_binary_parsers,
)
from registries.color_palettes import register_color_palettes, COLOR_PALETTES
from registries.audio_generators import register_audio_generators
from registries.byte_sample_mappers import register_byte_sample_mappers
from registries.binary_parsers import register_binary_parsers
from registries.layout_presets import (
    register_layout_presets,
    get_row_width,
    get_default_params,
    validate_layout_presets,
)
from registries.section_colors import (
    register_section_colors,
    get_section_color,
    get_default_section_color_params,
    validate_section_colors,
)
from core.binary_parser_engine import parse_binary
from core.audio_playback_manager import AudioPlaybackManager
from ui.projection_widget import ProjectionWidget
from ui.settings_dialog import SettingsDialog
from ui.playback_controls import PlaybackControls
from ui.view_config import ProjectionViewConfig
from ui.safety_config import ProjectionSafetyConfig


class MainWindow(QMainWindow):
    """Main application window for the Binary Image Projection Viewer."""

    def __init__(self):
        super().__init__()

        self._data = b''
        self._file_path: str | None = None
        self._file_manager = None  # FileDataManager instance
        self._projection_cfg = self._create_default_projection_config()
        self._view_cfg = self._create_default_view_config()
        self._safety_cfg = self._create_default_safety_config()
        self._audio_cfg = self._create_default_audio_config()
        self._audio_manager: AudioPlaybackManager | None = None
        self._playhead_update_timer = QElapsedTimer()  # For throttling playhead updates
        self._playhead_update_timer.start()
        self._current_preset_name: str | None = None
        self._preset_params: dict = {}  # Store preset-specific params
        self._sections: list = []  # Store sections from parser
        self._detected_format: str | None = None  # Store detected format name
        self._parser_result: dict | None = None  # Store parser result for info providers
        self._enable_resource_discovery: bool = False  # Resource discovery enabled
        self._resource_detectors: list = []  # Selected graphics detectors
        self._reference_strategies: list = []  # Selected reference strategies
        self._discovered_resources: list = []  # Discovered resources

        self.setWindowTitle("Binary Image Projection Viewer")
        self.setGeometry(100, 100, 1200, 800)

        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Projection widget inside scroll area (vertical/horizontal as needed)
        self._scroll_area = QScrollArea()
        self._scroll_area.setWidgetResizable(False)

        self.projection = ProjectionWidget()
        self.projection.set_config(self._projection_cfg)
        self.projection.set_view_config(self._view_cfg)
        self.projection.set_safety_config(self._safety_cfg)
        self.projection.offset_changed.connect(self._on_projection_offset_changed)

        self._scroll_area.setWidget(self.projection)
        layout.addWidget(self._scroll_area, stretch=1)

        # Playback controls
        self.playback = PlaybackControls()
        self.playback.offset_changed.connect(self._on_playback_offset_changed)
        self.playback.play_paused.connect(self._on_play_paused)
        layout.addWidget(self.playback)

        # Menu bar
        self._create_menu_bar()

        # Status bar
        self.statusBar().showMessage("Ready")

    def _create_default_projection_config(self) -> ProjectionConfig:
        """Create default projection configuration (no defaults in dataclass)."""
        return ProjectionConfig(
            row_width=256,
            color_palette="rainbow",
            palette_params={"saturation": 1.0, "value": 1.0},
        )

    def _create_default_view_config(self) -> ProjectionViewConfig:
        """Create default view (scaling) configuration."""
        return ProjectionViewConfig(pixel_scale_x=4, pixel_scale_y=4)
    
    def _create_default_safety_config(self) -> ProjectionSafetyConfig:
        """Create default safety configuration based on system capabilities."""
        # Auto-detect screen resolution
        try:
            desktop = QDesktopWidget()
            screen_geometry = desktop.screenGeometry()
            screen_width = screen_geometry.width()
            screen_height = screen_geometry.height()
        except Exception:
            # Fallback to reasonable defaults if detection fails
            screen_width = 1920
            screen_height = 1080
        
        # Set max dimensions very generously - allow large images for scrolling
        # Use much larger multipliers (20x) or reasonable absolute maximums
        # The viewport rendering means we don't need to worry about huge heights
        max_scaled_width = max(screen_width * 20, 131072)  # At least 131k pixels wide
        max_scaled_height = max(screen_height * 20, 131072)  # At least 131k pixels tall
        
        # Estimate available memory (rough heuristic)
        # With viewport rendering, we can handle much larger images
        # Assume we can use up to 4GB for image data
        # Each pixel is 3 bytes (RGB), so: max_total_pixels = 4GB / 3 bytes
        try:
            import psutil
            available_memory = psutil.virtual_memory().available
            # Use up to 50% of available memory, but at least 2GB worth
            memory_limit = max(available_memory // 2, 2 * 1024 * 1024 * 1024)
            max_total_pixels = int(memory_limit / 3)  # RGB = 3 bytes per pixel
        except ImportError:
            # Fallback: 4GB worth of pixels
            max_total_pixels = int((4 * 1024 * 1024 * 1024) / 3)  # ~1.4 billion pixels
        
        # Use auto_fit_height policy by default so it adjusts automatically
        return ProjectionSafetyConfig(
            max_scaled_width=max_scaled_width,
            max_scaled_height=max_scaled_height,
            max_total_pixels=max_total_pixels,
            policy="auto_fit_height",  # Auto-adjust instead of failing
            policy_params={},
        )
    
    def _create_default_audio_config(self) -> AudioConfig:
        """Create default audio configuration."""
        return AudioConfig(
            generator="direct_byte_to_sample",  # Still needed for compatibility, but not used when use_transform_audio=True
            generator_params={"sample_rate": 44100},
            use_transform_audio=True,  # Transform-audio is mandatory
            transform_params={}  # Will be populated from projection settings
        )
    
    def _create_menu_bar(self):
        """Create menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("File")
        
        open_action = QAction("Open File...", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._open_file)
        file_menu.addAction(open_action)
        
        # Save projection image as PNG
        save_image_action = QAction("Save Projection as PNG...", self)
        save_image_action.setShortcut("Ctrl+S")
        save_image_action.triggered.connect(self._save_projection_image)
        file_menu.addAction(save_image_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Settings menu
        settings_menu = menubar.addMenu("Settings")

        projection_settings_action = QAction("Projection Settings...", self)
        projection_settings_action.triggered.connect(self._open_settings)
        settings_menu.addAction(projection_settings_action)
        
        # View menu
        view_menu = menubar.addMenu("View")
        
        file_info_action = QAction("File Information...", self)
        file_info_action.triggered.connect(self._show_file_info)
        view_menu.addAction(file_info_action)
        
        # Help menu
        help_menu = menubar.addMenu("Help")
        
        dictionary_action = QAction("Dictionary...", self)
        dictionary_action.setShortcut("F1")
        dictionary_action.triggered.connect(self._show_help_dictionary)
        help_menu.addAction(dictionary_action)
    
    def _open_file(self):
        """Open binary file."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Binary File", "", "All Files (*)"
        )
        
        if path:
            try:
                # Check file size (used for diagnostics and strategy decisions)
                file_size = Path(path).stat().st_size
                
                # Always use memory-mapped file access (no size limit)
                # Close old file manager if exists
                if self._file_manager:
                    try:
                        self._file_manager.close()
                    except Exception:
                        pass
                
                # Create file manager with memory-mapped strategy
                from registries.file_data_strategies import (
                    create_file_data_manager,
                    get_default_file_data_params
                )
                
                default_params = get_default_file_data_params()['memory_mapped']
                file_params = {**default_params, 'file_path': path}
                
                self._file_manager = create_file_data_manager('memory_mapped', file_params)
                self._file_path = path
                
                file_size = self._file_manager.get_data_length()
                if file_size == 0:
                    self.statusBar().showMessage("File is empty")
                    self._file_manager.close()
                    self._file_manager = None
                    return
                
                # For small files, also load into memory for compatibility
                # (some parts of code may still expect self._data)
                if file_size < 10 * 1024 * 1024:  # < 10MB
                    self._data = self._file_manager.get_data_slice(0, file_size)
                else:
                    self._data = b''  # Large files: use file manager only

                # Detect binary format using available bytes (full data or header slice)
                detected_format = None
                try:
                    if self._data:
                        detect_bytes = self._data
                    else:
                        # Use a header slice from the memory-mapped file
                        header_size = min(1024 * 1024, file_size)  # Up to 1MB for detection
                        detect_bytes = self._file_manager.get_data_slice(0, header_size)
                    detected_format = detect_format(detect_bytes) if detect_bytes else None
                except Exception:
                    detected_format = None
                self._detected_format = detected_format
                
                # Parse binary format and store result for info providers
                self._parser_result = None
                self._sections = []
                if detected_format:
                    try:
                        parse_data = self._data if self._data else self._file_manager.get_data_slice(0, min(1024*1024, file_size))
                        if parse_data:
                            self._parser_result = parse_binary(parse_data, detected_format)
                            # Extract sections from parser result
                            if self._parser_result and 'sections' in self._parser_result:
                                self._sections = self._parser_result['sections']
                    except Exception as e:
                        print(f"Parser error: {e}")
                        self._parser_result = None
                        self._sections = []

                # Apply layout preset if available
                if self._current_preset_name:
                    try:
                        # Merge user params with defaults
                        default_params = get_default_params(self._current_preset_name)
                        user_params = self._preset_params.get(self._current_preset_name, {})
                        preset_params = {**default_params, **user_params}  # User params override defaults
                        row_width = get_row_width(
                            self._current_preset_name,
                            self._data,
                            preset_params
                        )
                        self._projection_cfg = ProjectionConfig(
                            row_width=row_width,
                            color_palette=self._projection_cfg.color_palette,
                            palette_params=self._projection_cfg.palette_params,
                        )
                    except Exception as e:
                        print(f"Preset error during file load: {e}")
                        # Continue with existing config

                try:
                    # Set file manager for projection widget
                    if self._file_manager:
                        self.projection.set_file_manager(self._file_manager)
                    else:
                        self.projection.set_data(self._data)
                    self.projection.set_config(self._projection_cfg)
                    self.projection.set_view_config(self._view_cfg)
                    self.projection.set_safety_config(self._safety_cfg)
                    
                    # Update playback row width for vertical playback mapping
                    if hasattr(self._projection_cfg, 'row_width'):
                        self.playback.set_row_width(self._projection_cfg.row_width)
                except ValueError as e:
                    # Safety limit violation
                    self.statusBar().showMessage(
                        f"Projection too large for current safety limits: {e}. "
                        f"Adjust settings (policy: {self._safety_cfg.policy})"
                    )
                    print(f"Projection error: {e}")
                    return
                
                # Set max offset from file manager or data
                if self._file_manager:
                    self.playback.set_max_offset(self._file_manager.get_data_length())
                else:
                    self.playback.set_max_offset(len(self._data))
                
                # Initialize audio manager for new data
                # Note: Audio manager still requires full data in memory
                # For large files, audio generation may be disabled
                try:
                    if self._audio_manager:
                        # Disconnect old signals
                        try:
                            self._audio_manager.position_changed.disconnect()
                            self._audio_manager.playback_finished.disconnect()
                        except Exception:
                            pass
                    
                    # For transform-aware audio, file_manager and projection_cfg are required
                    if self._audio_cfg.use_transform_audio:
                        if self._file_manager is None:
                            print("Audio manager init skipped: file_manager required for transform-aware audio")
                            self._audio_manager = None
                        elif self._projection_cfg is None:
                            print("Audio manager init skipped: projection_cfg required for transform-aware audio")
                            self._audio_manager = None
                        else:
                            print(f"Initializing transform-aware audio: projection={self._projection_cfg.projection_type}")
                            self._audio_manager = AudioPlaybackManager(
                                self._data if self._data else b'',  # data can be None for transform mode
                                self._audio_cfg,
                                self,
                                file_manager=self._file_manager,
                                projection_cfg=self._projection_cfg
                            )
                            self._audio_manager.position_changed.connect(self._on_audio_position_changed)
                            self._audio_manager.playback_finished.connect(self._on_audio_finished)
                    else:
                        # Legacy raw byte mode (should not happen since use_transform_audio=True is default)
                        audio_data = self._data if self._data else (self._file_manager.get_data_slice(0, self._file_manager.get_data_length()) if self._file_manager else b'')
                        if audio_data:
                            self._audio_manager = AudioPlaybackManager(audio_data, self._audio_cfg, self)
                            self._audio_manager.position_changed.connect(self._on_audio_position_changed)
                            self._audio_manager.playback_finished.connect(self._on_audio_finished)
                        else:
                            self._audio_manager = None
                except Exception as e:
                    # Audio manager init failed - continue without audio
                    print(f"Audio manager init failed: {e}")
                    self._audio_manager = None
                
                # Optionally run resource discovery
                if self._enable_resource_discovery and self._resource_detectors:
                    try:
                        from core.graphics_discovery_engine import scan_for_graphics
                        from core.reference_analyzer import analyze_references
                        from core.resource_registry import DISCOVERED_RESOURCES, clear_resources, get_unreferenced_resources
                        from core.resource_section_mapper import resources_to_sections
                        
                        # Clear previous resources
                        clear_resources()
                        
                        # Get data for scanning
                        scan_data = self._data if self._data else (self._file_manager.get_data_slice(0, min(100 * 1024 * 1024, file_size)) if self._file_manager else b'')
                        
                        if scan_data:
                            # Scan for graphics
                            scan_params = {
                                'scan': {
                                    'chunk_size': 1024,
                                    'overlap_size': 256,
                                    'min_confidence': 0.5,
                                    'max_resources': 1000,
                                }
                            }
                            
                            discovered = scan_for_graphics(
                                scan_data,
                                self._resource_detectors,
                                scan_params
                            )
                            
                            # Analyze references if strategies specified
                            if self._reference_strategies and discovered:
                                analyze_references(
                                    scan_data,
                                    discovered,
                                    self._reference_strategies,
                                    {}
                                )
                            
                            # Get all resources (including unreferenced)
                            self._discovered_resources = list(DISCOVERED_RESOURCES.values())
                            
                            # Convert to sections and merge with parser sections
                            resource_sections = resources_to_sections(self._discovered_resources)
                            if resource_sections:
                                # Merge with existing sections
                                self._sections.extend(resource_sections)
                                
                                # Update projection config with resource sections
                                if self._projection_cfg.enable_section_tinting:
                                    from registries.section_colors import get_default_section_color_params
                                    default_params = get_default_section_color_params()
                                    section_colors = {}
                                    for section in self._sections:
                                        section_type = section.get('type', 'unknown')
                                        if section_type not in section_colors:
                                            color_params = default_params.get(section_type, default_params['unknown'])
                                            section_colors[section_type] = (
                                                color_params['r'],
                                                color_params['g'],
                                                color_params['b'],
                                            )
                                    self._projection_cfg = ProjectionConfig(
                                        row_width=self._projection_cfg.row_width,
                                        color_palette=self._projection_cfg.color_palette,
                                        palette_params=self._projection_cfg.palette_params,
                                        section_colors=section_colors,
                                        enable_section_tinting=True,
                                    )
                                    self.projection.set_config(self._projection_cfg)
                            
                            num_unused = len(get_unreferenced_resources())
                            self.statusBar().showMessage(
                                f"Loaded: {Path(path).name} ({file_size:,} bytes) - "
                                f"Discovered {len(discovered)} resources ({num_unused} unused)"
                            )
                        else:
                            if detected_format:
                                format_info = f"Format: {detected_format.upper()}"
                                self.statusBar().showMessage(
                                    f"Loaded: {Path(path).name} ({file_size:,} bytes) - {format_info}"
                                )
                            else:
                                self.statusBar().showMessage(
                                    f"Loaded: {Path(path).name} ({file_size:,} bytes)"
                                )
                    except Exception as e:
                        print(f"Resource discovery error: {e}")
                        if detected_format:
                            format_info = f"Format: {detected_format.upper()}"
                            self.statusBar().showMessage(
                                f"Loaded: {Path(path).name} ({file_size:,} bytes) - {format_info}"
                            )
                        else:
                            self.statusBar().showMessage(
                                f"Loaded: {Path(path).name} ({file_size:,} bytes)"
                            )
                else:
                    if detected_format:
                        format_info = f"Format: {detected_format.upper()}"
                        self.statusBar().showMessage(
                            f"Loaded: {Path(path).name} ({file_size:,} bytes) - {format_info}"
                        )
                    else:
                        self.statusBar().showMessage(
                            f"Loaded: {Path(path).name} ({file_size:,} bytes)"
                        )
            except FileNotFoundError:
                self.statusBar().showMessage(f"File not found: {path}")
            except PermissionError:
                self.statusBar().showMessage(f"Permission denied: {path}")
            except MemoryError:
                self.statusBar().showMessage(f"Out of memory loading file: {path}")
            except Exception as e:
                self.statusBar().showMessage(f"Error loading file: {e}")
    
    def _apply_preset_live(self, preset_name: str, params: dict = None) -> None:
        """
        Apply layout preset during runtime.
        Stops audio, rebuilds projection, preserves scroll position.
        """
        if not self._data:
            return  # No data loaded
        
        # Stop audio if playing
        was_playing = False
        if self._audio_manager and self._audio_manager.is_playing():
            was_playing = True
            self._audio_manager.pause()
        
        # Save current scroll position
        scroll_y = self._scroll_area.verticalScrollBar().value()
        current_offset = self.projection._current_offset
        
        # Calculate new row_width
        try:
            # Merge user params with defaults
            default_params = get_default_params(preset_name)
            user_params = params or self._preset_params.get(preset_name, {})
            preset_params = {**default_params, **user_params}  # User params override defaults
            row_width = get_row_width(preset_name, self._data, preset_params)
            
            # Update config
            self._current_preset_name = preset_name
            self._preset_params[preset_name] = preset_params
            
            # Rebuild section colors if tinting is enabled
            section_colors = self._projection_cfg.section_colors
            if self._projection_cfg.enable_section_tinting and self._sections:
                default_params = get_default_section_color_params()
                section_colors = {}
                for section in self._sections:
                    section_type = section.get('type', 'unknown')
                    if section_type not in section_colors:
                        color_params = default_params.get(section_type, default_params['unknown'])
                        section_colors[section_type] = (
                            color_params['r'],
                            color_params['g'],
                            color_params['b'],
                        )
            
            self._projection_cfg = ProjectionConfig(
                row_width=row_width,
                color_palette=self._projection_cfg.color_palette,
                palette_params=self._projection_cfg.palette_params,
                section_colors=section_colors,
                enable_section_tinting=self._projection_cfg.enable_section_tinting,
            )
            
            # Rebuild projection (invalidates cache automatically)
            # set_config calls _rebuild_projection which rebuilds RGB array and invalidates cache
            self.projection.set_config(self._projection_cfg)
            # Force full repaint to ensure new layout is visible
            self.projection.update()
            
            # Restore scroll position (approximate - may need adjustment)
            # Calculate new Y position for same offset
            new_scaled_y = self.projection.get_scaled_row_y()
            if new_scaled_y is not None:
                # Try to maintain relative position
                self._scroll_area.verticalScrollBar().setValue(scroll_y)
            
            # Restore playhead position
            self.projection.set_current_offset(current_offset)
            self.playback.set_current_offset(current_offset)
            
        except Exception as e:
            print(f"Live preset switch error: {e}")
            # Restore audio if it was playing
            if was_playing:
                self._audio_manager.resume()
            raise
    
    def _show_help_dictionary(self):
        """Show help dictionary dialog."""
        from ui.help_dictionary_dialog import HelpDictionaryDialog
        dialog = HelpDictionaryDialog(self)
        dialog.exec_()
    
    def _show_file_info(self):
        """Show file information dialog."""
        from ui.file_info_dialog import FileInfoDialog
        dialog = FileInfoDialog(self)
        dialog.exec_()
    
    def _save_projection_image(self):
        """Save current projection as a PNG image."""
        # Ensure data is available
        if self._file_manager:
            data_len = self._file_manager.get_data_length()
            if data_len <= 0:
                QMessageBox.warning(self, "Save Image", "No data loaded.")
                return
            data = self._file_manager.get_data_slice(0, data_len)
        elif self._data:
            data = self._data
        else:
            QMessageBox.warning(self, "Save Image", "No data loaded.")
            return
        
        # Build full projection using current config
        try:
            validate_color_palettes()
            rgb_image = build_projection(data, self._projection_cfg, self._sections or None)
        except Exception as exc:
            QMessageBox.critical(self, "Save Image Error", str(exc))
            return
        
        if rgb_image is None or rgb_image.size == 0:
            QMessageBox.warning(self, "Save Image", "Projection is empty.")
            return
        
        # Ensure contiguous memory
        if not rgb_image.flags["C_CONTIGUOUS"]:
            rgb_image = np.ascontiguousarray(rgb_image)
        
        height, width, _ = rgb_image.shape
        
        # Create QImage from RGB array
        from PyQt5.QtGui import QImage
        
        image = QImage(
            rgb_image.data,
            width,
            height,
            width * 3,
            QImage.Format_RGB888,
        ).copy()  # Copy to detach from numpy buffer
        
        # Suggest default path based on current file
        initial_dir = ""
        if self._file_path:
            try:
                p = Path(self._file_path)
                initial_dir = str(p.with_suffix(".png"))
            except Exception:
                initial_dir = ""
        
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Projection as PNG",
            initial_dir,
            "PNG Images (*.png)",
        )
        
        if not save_path:
            return
        
        if not save_path.lower().endswith(".png"):
            save_path = save_path + ".png"
        
        if not image.save(save_path, "PNG"):
            QMessageBox.critical(self, "Save Image Error", f"Failed to save image to:\n{save_path}")
    
    def _open_settings(self):
        """Open settings dialog."""
        # Detect format if data is loaded
        detected_format = None
        if self._data:
            try:
                detected_format = detect_format(self._data)
            except Exception:
                pass  # Format detection failed, continue without it
        
        dialog = SettingsDialog(
            self._projection_cfg,
            self._view_cfg,
            self._safety_cfg,
            self._audio_cfg,
            detected_format,
            self
        )

        if dialog.exec_() == QDialog.Accepted:
            try:
                proj_cfg, view_cfg, safety_cfg, audio_cfg, playback_step_size, playback_direction, enable_resource_discovery, selected_detectors, selected_strategies = dialog.get_configs()
                
                # Validate configs before applying
                if proj_cfg.row_width <= 0:
                    raise ValueError(f"Invalid row_width: {proj_cfg.row_width}")
                if view_cfg.pixel_scale_x <= 0 or view_cfg.pixel_scale_y <= 0:
                    raise ValueError(
                        f"Invalid pixel scales: ({view_cfg.pixel_scale_x}, {view_cfg.pixel_scale_y})"
                    )
                if not audio_cfg.generator:
                    raise ValueError("Audio generator must be selected")
                
                self._projection_cfg = proj_cfg
                self._view_cfg = view_cfg
                
                # Reset audio manager if audio config changed (so it gets recreated with new settings)
                audio_config_changed = (
                    self._audio_cfg.generator != audio_cfg.generator or
                    self._audio_cfg.generator_params != audio_cfg.generator_params or
                    self._audio_cfg.use_transform_audio != audio_cfg.use_transform_audio or
                    self._audio_cfg.transform_params != audio_cfg.transform_params
                )
                if audio_config_changed:
                    # Stop and reset audio manager
                    if self._audio_manager is not None:
                        try:
                            self._audio_manager.pause()
                        except Exception:
                            pass
                        self._audio_manager = None
                
                self._audio_cfg = audio_cfg
                
                # Update playback step size
                self.playback.set_playback_step_size(playback_step_size)
                self.playback.set_playback_strategy('fixed_step', {'step_size': playback_step_size})
                
                # Update playback direction
                self.playback.set_playback_direction(playback_direction)
                
                # Update row width for vertical playback mapping
                if hasattr(proj_cfg, 'row_width'):
                    self.playback.set_row_width(proj_cfg.row_width)
                
                # Update resource discovery settings
                self._enable_resource_discovery = enable_resource_discovery
                self._resource_detectors = selected_detectors
                self._reference_strategies = selected_strategies
                
                # If section tinting is enabled, rebuild section colors from current sections
                if proj_cfg.enable_section_tinting and self._sections:
                    default_params = get_default_section_color_params()
                    section_colors = {}
                    for section in self._sections:
                        section_type = section.get('type', 'unknown')
                        if section_type not in section_colors:
                            color_params = default_params.get(section_type, default_params['unknown'])
                            section_colors[section_type] = (
                                color_params['r'],
                                color_params['g'],
                                color_params['b'],
                            )
                    # Update config with section colors
                    self._projection_cfg = ProjectionConfig(
                        row_width=self._projection_cfg.row_width,
                        color_palette=self._projection_cfg.color_palette,
                        palette_params=self._projection_cfg.palette_params,
                        section_colors=section_colors,
                        enable_section_tinting=True,
                    )
                    # Rebuild projection with section colors
                    self.projection.set_config(self._projection_cfg)
                
                # If safety policy is auto_fit_height and limits seem too restrictive,
                # regenerate with auto-detection to ensure generous limits
                if safety_cfg.policy == 'auto_fit_height':
                    # Check if limits are too restrictive (less than 50k pixels)
                    if (safety_cfg.max_scaled_height < 50000 or 
                        safety_cfg.max_scaled_width < 50000):
                        # Regenerate with auto-detection for more generous limits
                        self._safety_cfg = self._create_default_safety_config()
                    else:
                        self._safety_cfg = safety_cfg
                else:
                    self._safety_cfg = safety_cfg
                
                # Apply configs (may raise ValueError if safety limits exceeded)
                self.projection.set_config(proj_cfg)
                self.projection.set_view_config(view_cfg)
                self.projection.set_safety_config(self._safety_cfg)
                
                # Reinitialize audio manager only if it already exists and config changed
                # (initial creation happens lazily on first Play)
                if audio_config_changed and self._audio_manager is not None:
                    old_manager = self._audio_manager
                    try:
                        new_manager = None
                        if self._audio_cfg.use_transform_audio:
                            if self._file_manager is None or self._projection_cfg is None:
                                logger.warning(
                                    "Cannot reinit audio: file_manager or projection_cfg missing"
                                )
                            else:
                                logger.info(
                                    "Building new AudioPlaybackManager: "
                                    "projection=%s, file_size=%d bytes",
                                    self._projection_cfg.projection_type,
                                    self._file_manager.get_data_length(),
                                )
                                new_manager = AudioPlaybackManager(
                                    self._data,
                                    self._audio_cfg,
                                    self,
                                    file_manager=self._file_manager,
                                    projection_cfg=self._projection_cfg,
                                )
                                new_manager.position_changed.connect(
                                    self._on_audio_position_changed
                                )
                                new_manager.playback_finished.connect(
                                    self._on_audio_finished
                                )
                        else:
                            # Standard audio mode - check if data is available
                            if not self._data or len(self._data) == 0:
                                print("Audio manager reinit skipped: no data available")
                            else:
                                new_manager = AudioPlaybackManager(
                                    self._data, self._audio_cfg, self
                                )
                                new_manager.position_changed.connect(
                                    self._on_audio_position_changed
                                )
                                new_manager.playback_finished.connect(
                                    self._on_audio_finished
                                )

                        # Transactional swap: only replace if new_manager was built
                        if new_manager is not None:
                            if old_manager is not None:
                                try:
                                    old_manager.position_changed.disconnect()
                                    old_manager.playback_finished.disconnect()
                                    old_manager.pause()
                                except Exception:
                                    pass
                            self._audio_manager = new_manager
                            logger.info("Audio manager swapped successfully (transactional)")
                        else:
                            logger.warning(
                                "New audio manager not built, keeping existing manager"
                            )
                    except Exception as e:
                        import traceback

                        error_msg = f"Audio manager reinit failed: {e}"
                        print(error_msg)
                        print(traceback.format_exc())
                        logger.error(error_msg, exc_info=True)
                        self.statusBar().showMessage(f"Audio initialization failed: {e}")
                        # Keep old manager on failure
                        self._audio_manager = old_manager
                
                self.statusBar().showMessage("Settings updated")
            except ValueError as e:
                self.statusBar().showMessage(f"Invalid settings: {e}")
                print(f"Settings error: {e}")
            except Exception as e:
                self.statusBar().showMessage(f"Error applying settings: {e}")
                print(f"Settings exception: {e}")

    def _on_projection_offset_changed(self, offset: int):
        """Handle offset change from projection widget (user clicked)."""
        # Update playback controls without triggering circular update
        self.playback.set_current_offset(offset, emit_signal=False)

    def _on_playback_offset_changed(self, offset: int):
        """Handle offset change from playback controls (scrubbing or timer tick)."""
        # Only update projection if not updating from external source (audio manager)
        # This prevents circular updates when audio manager updates playback controls
        if not self.playback._updating_from_external:
            self.projection.set_current_offset(offset)
        
        # CRITICAL: NEVER seek during active playback - it causes echo from rapid restarts!
        # The audio manager is the source of truth during playback. Playback controls
        # should only update the UI, not restart audio.
        # Only allow seeks when:
        # 1. Audio is NOT playing (safe to seek without restart)
        # 2. User manually scrubbed (HUGE jump > 50KB backward or > 500KB forward)
        if self._audio_manager and not self.playback._updating_from_external:
            is_playing = self._audio_manager.is_playing()
            current_audio_offset = self._audio_manager.get_current_byte_offset()
            offset_diff = offset - current_audio_offset
            
            # NEVER seek during active playback unless it's a MASSIVE user scrub
            should_seek = False
            if not is_playing:
                # Not playing - safe to seek
                should_seek = True
                logger.debug(f"_on_playback_offset_changed: Audio not playing, allowing seek from {current_audio_offset} to {offset}")
            elif offset_diff < -50000:  # Backward jump > 50KB = definite user scrub
                should_seek = True
                logger.info(f"_on_playback_offset_changed: Large backward scrub detected: {current_audio_offset} -> {offset} (diff={offset_diff})")
            elif offset_diff > 500000:  # Forward jump > 500KB = definite user scrub
                should_seek = True
                logger.info(f"_on_playback_offset_changed: Large forward scrub detected: {current_audio_offset} -> {offset} (diff={offset_diff})")
            else:
                # During playback, ignore small/medium offset changes - audio manager drives position
                logger.debug(f"_on_playback_offset_changed: Ignoring offset change during playback: {current_audio_offset} -> {offset} (diff={offset_diff}, playing={is_playing})")
            
            if should_seek:
                try:
                    logger.info(f"_on_playback_offset_changed: Seeking from {current_audio_offset} to {offset} (diff={offset_diff})")
                    self._audio_manager.seek_to_offset(offset)
                except Exception as e:
                    logger.error(f"_on_playback_offset_changed: Audio seek error: {e}", exc_info=True)
        
        # Auto-scroll to center playhead row in viewport (only if not already visible)
        # This reduces expensive scroll operations during playback
        if self._data and self._projection_cfg:
            scaled_y = self.projection.get_scaled_row_y()
            if scaled_y is not None and self._scroll_area.widget() is not None:
                # Get viewport height and current scroll position
                viewport_height = self._scroll_area.viewport().height()
                scroll_y = self._scroll_area.verticalScrollBar().value()
                
                if viewport_height > 0:
                    # Only scroll if playhead is not already visible in viewport
                    playhead_visible = (scroll_y <= scaled_y < scroll_y + viewport_height)
                    if not playhead_visible:
                        # Center the row: scroll to position that centers scaled_y in viewport
                        self._scroll_area.ensureVisible(0, scaled_y, 0, viewport_height // 2)
    
    def _on_play_paused(self, is_playing: bool):
        """Handle play/pause button click - unified playback control."""
        if not self._data:
            self.statusBar().showMessage("No data loaded")
            return
        
        if len(self._data) == 0:
            self.statusBar().showMessage("Data is empty")
            return
        
        # Initialize audio manager if needed
        if self._audio_manager is None:
            try:
                # For transform-aware audio, pass file_manager and projection_cfg
                if self._audio_cfg.use_transform_audio:
                    if self._file_manager is None:
                        self.statusBar().showMessage("File manager required for transform-aware audio")
                        return
                    if self._projection_cfg is None:
                        self.statusBar().showMessage("Projection config required for transform-aware audio")
                        return
                    print(f"Initializing transform-aware audio: projection={self._projection_cfg.projection_type} (audio transform derived from projection)")
                    self._audio_manager = AudioPlaybackManager(
                        self._data, 
                        self._audio_cfg, 
                        self,
                        file_manager=self._file_manager,
                        projection_cfg=self._projection_cfg
                    )
                    # Check if using streaming (samples will be None) or chunk-based (samples will exist)
                    if self._audio_manager._samples is not None:
                        print(f"Transform-aware audio initialized: {len(self._audio_manager._samples)} samples")
                    else:
                        print(f"Transform-aware audio initialized: using StreamingAudioManager (streaming mode)")
                else:
                    print(f"Initializing standard audio: generator={self._audio_cfg.generator}")
                    self._audio_manager = AudioPlaybackManager(self._data, self._audio_cfg, self)
                self._audio_manager.position_changed.connect(self._on_audio_position_changed)
                self._audio_manager.playback_finished.connect(self._on_audio_finished)
            except Exception as e:
                self.statusBar().showMessage(f"Failed to initialize audio: {e}")
                print(f"Audio manager init error: {e}")
                import traceback
                traceback.print_exc()
                return
        
        if is_playing:
            # Start/resume playback from current offset
            current_offset = self.playback._current_offset
            try:
                # CRITICAL: Tell playback controls that audio manager is driving playback
                # This prevents the timer from emitting offset_changed signals that trigger seeks
                self.playback.set_audio_driving(True)
                
                self._audio_manager.play_from_offset(current_offset)
                duration_samples = self._audio_manager.get_duration_samples()
                sample_rate = self._audio_cfg.generator_params.get('sample_rate', 44100)
                duration = duration_samples / sample_rate
                self.statusBar().showMessage(
                    f"Playing audio from offset {current_offset:,} "
                    f"({duration_samples:,} samples, {duration:.2f}s)"
                )
            except Exception as e:
                self.statusBar().showMessage(f"Failed to start audio: {e}")
                print(f"Audio play error: {e}")
                # Pause playback controls if audio failed
                self.playback._is_playing = False
                self.playback.play_button.setText("▶")
                self.playback._timer.stop()
                self.playback.set_audio_driving(False)
        else:
            # Pause playback
            # CRITICAL: Audio manager is no longer driving - timer can emit signals again
            self.playback.set_audio_driving(False)
            if self._audio_manager:
                self._audio_manager.pause()
            self.statusBar().showMessage("Playback paused")
    
    def _on_audio_position_changed(self, byte_offset: int):
        """Handle audio position update - sync playhead with throttling."""
        from registries.playback_config import get_playback_config
        
        # Throttle playhead updates to prevent excessive playback restarts
        threshold_ms = get_playback_config('playhead_update_threshold_ms')
        
        # Only update if enough time has passed since last update
        if self._playhead_update_timer.elapsed() < threshold_ms:
            return  # Skip this update
        
        # Restart timer for next update
        self._playhead_update_timer.restart()
        
        # Only update if playback controls are not actively playing (to prevent conflicts)
        # If playback controls are playing, they drive the position, not audio manager
        if not self.playback._is_playing:
            # Update playback controls and projection without emitting signals to prevent loops
            self.playback.set_current_offset(byte_offset, emit_signal=False)
            self.projection.set_current_offset(byte_offset)
        
        # Auto-scroll to center playhead
        if self._data and self._projection_cfg:
            scaled_y = self.projection.get_scaled_row_y()
            if scaled_y is not None and self._scroll_area.widget() is not None:
                viewport_height = self._scroll_area.viewport().height()
                if viewport_height > 0:
                    self._scroll_area.ensureVisible(0, scaled_y, 0, viewport_height // 2)
    
    def _on_audio_finished(self):
        """Handle audio playback finished."""
        # Ensure playhead is at final position
        if self._audio_manager:
            final_offset = self._audio_manager.get_duration_bytes() - 1
            self.playback.set_current_offset(final_offset)
            self.projection.set_current_offset(final_offset)
        
        # Stop playback controls
        self.playback._is_playing = False
        self.playback.play_button.setText("▶")
        self.playback._timer.stop()
        self.statusBar().showMessage("Playback finished")
    


def main():
    """Application entry point."""
    # Register color palettes
    register_color_palettes()

    # Register audio generators
    register_audio_generators()
    
    # Register byte-to-sample mappers
    register_byte_sample_mappers()
    
    # Register binary parsers
    register_binary_parsers()
    
    # Register layout presets
    register_layout_presets()
    
    # Register section colors
    register_section_colors()
    
    # Register file data strategies
    from registries.file_data_strategies import register_file_data_strategies
    register_file_data_strategies()
    
    # Register playback strategies
    from registries.playback_strategies import register_playback_strategies
    register_playback_strategies()
    
    # Register graphics detectors
    from registries.graphics_detectors import register_graphics_detectors
    register_graphics_detectors()
    
    # Register reference strategies
    from core.reference_analyzer import register_reference_strategies
    register_reference_strategies()
    
    # Register structure analyzers
    from registries.structure_analyzers import register_structure_analyzers
    register_structure_analyzers()
    
    # Register info providers
    from registries.info_providers import register_info_providers
    register_info_providers()
    
    # Register unified transforms (replaces separate projection and audio registries)
    from core.transform_registry import register_all_transforms, validate_registry
    register_all_transforms()
    validate_registry()
    
    # Keep old registries for backward compatibility during transition
    from core.projection_transforms import register_projection_transforms
    register_projection_transforms()
    from registries.audio_transforms import register_audio_transforms, validate_audio_param_schemas
    register_audio_transforms()
    validate_audio_param_schemas()
    
    # Register new dynamic geometry pipeline components
    from registries.traversal_models import (
        register_builtin_traversal_models,
        validate_traversal_models,
    )
    register_builtin_traversal_models()
    
    from registries.projection_strategies import register_builtin_strategies
    register_builtin_strategies()
    
    from registries.compatibility_constraints import register_builtin_constraints
    register_builtin_constraints()

    # Validate registries
    try:
        # Playback configuration (drives crossfades, throttling, phase handling)
        from registries.playback_config import validate_playback_config
        validate_playback_config()
        
        # Traversal models (logical_pos <-> byte_offset mapping)
        validate_traversal_models()
        
        validate_color_palettes()
        print(f"[OK] COLOR_PALETTES: {list(COLOR_PALETTES.keys())}")
        
        validate_audio_generators()
        from registries.audio_generators import AUDIO_GENERATORS
        print(f"[OK] AUDIO_GENERATORS: {list(AUDIO_GENERATORS.keys())}")
        
        from core.audio_generation_engine import validate_audio_mappers
        validate_audio_mappers()
        from core.audio_generation_engine import BYTE_TO_SAMPLE_MAPPERS
        print(f"[OK] BYTE_TO_SAMPLE_MAPPERS: {list(BYTE_TO_SAMPLE_MAPPERS.keys())}")
        
        validate_binary_parsers()
        from registries.binary_parsers import BINARY_PARSERS
        print(f"[OK] BINARY_PARSERS: {list(BINARY_PARSERS.keys())}")
        
        validate_layout_presets()
        from registries.layout_presets import LAYOUT_PRESETS
        print(f"[OK] LAYOUT_PRESETS: {list(LAYOUT_PRESETS.keys())}")
        
        validate_section_colors()
        from registries.section_colors import SECTION_COLORS
        print(f"[OK] SECTION_COLORS: {list(SECTION_COLORS.keys())}")
    except RuntimeError as e:
        print(f"FATAL: {e}")
        sys.exit(1)

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
