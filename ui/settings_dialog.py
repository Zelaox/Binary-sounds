"""
Registry-driven Settings Dialog for Binary Image Projection Viewer.

No hardcoded mode lists – all options come from registries.
"""

from PyQt5.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QComboBox,
    QPushButton,
    QFormLayout,
    QSpinBox,
    QDoubleSpinBox,
    QGroupBox,
    QCheckBox,
    QListWidget,
    QTabWidget,
    QWidget,
)

from core.binary_image_projection_engine import ProjectionConfig
from core.audio_generation_engine import AudioConfig
from ui.view_config import ProjectionViewConfig
from ui.safety_config import ProjectionSafetyConfig
from registries.color_palettes import COLOR_PALETTES
from registries.audio_generators import AUDIO_GENERATORS
from registries.layout_presets import LAYOUT_PRESETS, get_row_width, get_default_params
from core.projection_transforms import PROJECTION_TRANSFORMS


class SettingsDialog(QDialog):
    """Registry-driven projection settings (data + view)."""

    def __init__(
        self,
        projection_config: ProjectionConfig,
        view_config: ProjectionViewConfig,
        safety_config: ProjectionSafetyConfig,
        audio_config: AudioConfig = None,
        detected_format: str = None,
        parent=None,
    ):
        super().__init__(parent)
        self._projection_config = projection_config
        self._view_config = view_config
        self._safety_config = safety_config
        self._audio_config = audio_config
        self._detected_format = detected_format
        self.setWindowTitle("Projection Settings")
        self.setMinimumWidth(500)
        self.setMinimumHeight(600)
        
        # Get current playback step size from parent if available
        self._current_playback_step_size = 1024  # Default
        if parent and hasattr(parent, 'playback'):
            try:
                self._current_playback_step_size = parent.playback._playback_step_size
            except (AttributeError, Exception):
                pass
        
        main_layout = QVBoxLayout(self)
        
        # Create tab widget
        self.tabs = QTabWidget()
        
        # Layout Tab
        layout_tab = QWidget()
        layout_tab_layout = QVBoxLayout(layout_tab)
        
        # Grid Layout group
        grid_group = QGroupBox("Grid Layout")
        grid_layout = QFormLayout()

        self.row_width_spin = QSpinBox()
        self.row_width_spin.setMinimum(1)
        self.row_width_spin.setMaximum(65536)
        grid_layout.addRow("Row width (bytes):", self.row_width_spin)

        self.pixel_scale_x_spin = QSpinBox()
        self.pixel_scale_x_spin.setMinimum(1)
        self.pixel_scale_x_spin.setMaximum(16)
        grid_layout.addRow("Pixel scale X:", self.pixel_scale_x_spin)

        self.pixel_scale_y_spin = QSpinBox()
        self.pixel_scale_y_spin.setMinimum(1)
        self.pixel_scale_y_spin.setMaximum(16)
        grid_layout.addRow("Pixel scale Y:", self.pixel_scale_y_spin)

        grid_group.setLayout(grid_layout)
        layout_tab_layout.addWidget(grid_group)

        # Layout preset group
        preset_group = QGroupBox("Layout Preset")
        preset_layout = QFormLayout()

        self.preset_combo = QComboBox()
        # Populate from registry
        self.preset_combo.addItems(sorted(LAYOUT_PRESETS.keys()))
        # Set current selection if preset is active
        if parent and hasattr(parent, '_current_preset_name') and parent._current_preset_name:
            index = self.preset_combo.findText(parent._current_preset_name)
            if index >= 0:
                self.preset_combo.setCurrentIndex(index)
        preset_layout.addRow("Preset:", self.preset_combo)

        # Apply button for live switching
        self.apply_preset_button = QPushButton("Apply Preset (Live)")
        self.apply_preset_button.clicked.connect(self._on_apply_preset)
        preset_layout.addRow("", self.apply_preset_button)

        # Keep manual row_width as override option
        self.manual_row_width_check = QCheckBox("Manual row width (override preset)")
        self.manual_row_width_check.setChecked(False)
        preset_layout.addRow("", self.manual_row_width_check)

        preset_group.setLayout(preset_layout)
        layout_tab_layout.addWidget(preset_group)

        # Projection Type group
        projection_group = QGroupBox("Projection Type")
        projection_layout = QFormLayout()
        
        self.projection_type_combo = QComboBox()
        # Populate from registry
        try:
            from core.projection_transforms import PROJECTION_TRANSFORMS
            self.projection_type_combo.addItems(sorted(PROJECTION_TRANSFORMS.keys()))
        except (ImportError, AttributeError):
            # Fallback if registry not available
            self.projection_type_combo.addItems(['linear'])
        
        # Set current selection
        current_projection = getattr(self._projection_config, 'projection_type', 'linear')
        index = self.projection_type_combo.findText(current_projection)
        if index >= 0:
            self.projection_type_combo.setCurrentIndex(index)
        
        projection_layout.addRow("Projection Type:", self.projection_type_combo)
        
        # Projection-specific params (dynamic, like palette params)
        self._projection_param_widgets = {}
        self._projection_params_layout = QFormLayout()
        projection_layout.addRow(self._projection_params_layout)
        
        # Build initial parameter widgets for current projection
        self._setup_projection_param_widgets()
        
        projection_group.setLayout(projection_layout)
        layout_tab_layout.addWidget(projection_group)
        
        # Section coloring group
        section_group = QGroupBox("Section Coloring")
        section_layout = QFormLayout()
        
        self.enable_section_tinting_check = QCheckBox("Enable section coloring")
        self.enable_section_tinting_check.setChecked(
            self._projection_config.enable_section_tinting if hasattr(self._projection_config, 'enable_section_tinting') else False
        )
        section_layout.addRow("", self.enable_section_tinting_check)
        
        section_group.setLayout(section_layout)
        layout_tab_layout.addWidget(section_group)
        
        # Connect projection type change to rebuild params
        self.projection_type_combo.currentTextChanged.connect(
            self._on_projection_type_changed
        )
        
        layout_tab_layout.addStretch()
        self.tabs.addTab(layout_tab, "Layout")

        # Visualization Tab
        viz_tab = QWidget()
        viz_tab_layout = QVBoxLayout(viz_tab)
        
        # Palette group
        palette_group = QGroupBox("Color Palette")
        palette_layout = QFormLayout()

        self.palette_combo = QComboBox()
        self.palette_combo.addItems(sorted(COLOR_PALETTES.keys()))
        palette_layout.addRow("Palette:", self.palette_combo)

        # Palette-specific params
        self._palette_param_widgets = {}
        self._setup_palette_param_widgets(palette_layout)

        palette_group.setLayout(palette_layout)
        viz_tab_layout.addWidget(palette_group)
        
        viz_tab_layout.addStretch()
        self.tabs.addTab(viz_tab, "Visualization")

        # Playback Tab
        playback_tab = QWidget()
        playback_tab_layout = QVBoxLayout(playback_tab)
        
        playback_group = QGroupBox("Playback")
        playback_layout = QFormLayout()
        
        self.playback_step_size_spin = QSpinBox()
        self.playback_step_size_spin.setMinimum(1)
        self.playback_step_size_spin.setMaximum(65536)
        # Use current playback step size or default from registry
        self.playback_step_size_spin.setValue(self._current_playback_step_size)
        playback_layout.addRow("Step size (bytes):", self.playback_step_size_spin)
        
        # Playback direction
        self.playback_direction_combo = QComboBox()
        self.playback_direction_combo.addItems(['horizontal', 'vertical'])
        # Get current direction from parent if available
        if parent and hasattr(parent, 'playback'):
            try:
                current_dir = parent.playback._playback_direction
                index = self.playback_direction_combo.findText(current_dir)
                if index >= 0:
                    self.playback_direction_combo.setCurrentIndex(index)
            except (AttributeError, Exception):
                pass
        playback_layout.addRow("Playback direction:", self.playback_direction_combo)
        
        playback_group.setLayout(playback_layout)
        playback_tab_layout.addWidget(playback_group)
        
        playback_tab_layout.addStretch()
        self.tabs.addTab(playback_tab, "Playback")

        # Discovery Tab
        discovery_tab = QWidget()
        discovery_tab_layout = QVBoxLayout(discovery_tab)
        
        discovery_group = QGroupBox("Resource Discovery")
        discovery_layout = QFormLayout()
        
        self.enable_resource_discovery_check = QCheckBox("Enable resource discovery")
        # Get current state from parent if available
        if parent and hasattr(parent, '_enable_resource_discovery'):
            self.enable_resource_discovery_check.setChecked(parent._enable_resource_discovery)
        else:
            self.enable_resource_discovery_check.setChecked(False)
        discovery_layout.addRow("", self.enable_resource_discovery_check)
        
        # Graphics detectors list
        self.graphics_detectors_list = QListWidget()
        self.graphics_detectors_list.setSelectionMode(QListWidget.MultiSelection)
        # Populate from registry
        from registries.graphics_detectors import GRAPHICS_DETECTORS
        for detector_name in sorted(GRAPHICS_DETECTORS.keys()):
            self.graphics_detectors_list.addItem(detector_name)
        # Select current detectors from parent if available
        if parent and hasattr(parent, '_resource_detectors'):
            for i in range(self.graphics_detectors_list.count()):
                item = self.graphics_detectors_list.item(i)
                if item.text() in parent._resource_detectors:
                    item.setSelected(True)
        discovery_layout.addRow("Graphics detectors:", self.graphics_detectors_list)
        
        # Reference strategies list
        self.reference_strategies_list = QListWidget()
        self.reference_strategies_list.setSelectionMode(QListWidget.MultiSelection)
        # Populate from registry
        from core.reference_analyzer import REFERENCE_STRATEGIES
        for strategy_name in sorted(REFERENCE_STRATEGIES.keys()):
            self.reference_strategies_list.addItem(strategy_name)
        # Select current strategies from parent if available
        if parent and hasattr(parent, '_reference_strategies'):
            for i in range(self.reference_strategies_list.count()):
                item = self.reference_strategies_list.item(i)
                if item.text() in parent._reference_strategies:
                    item.setSelected(True)
        discovery_layout.addRow("Reference strategies:", self.reference_strategies_list)
        
        discovery_group.setLayout(discovery_layout)
        discovery_tab_layout.addWidget(discovery_group)
        
        discovery_tab_layout.addStretch()
        self.tabs.addTab(discovery_tab, "Discovery")

        # Safety Tab
        safety_tab = QWidget()
        safety_tab_layout = QVBoxLayout(safety_tab)
        
        safety_group = QGroupBox("Safety / Scaling Policy")
        safety_layout = QFormLayout()

        self.safety_policy_combo = QComboBox()
        self.safety_policy_combo.addItems(["strict", "auto_fit_height"])
        safety_layout.addRow("Policy:", self.safety_policy_combo)

        self.max_scaled_width_spin = QSpinBox()
        self.max_scaled_width_spin.setMinimum(1)
        self.max_scaled_width_spin.setMaximum(1000000)
        safety_layout.addRow("Max scaled width (px):", self.max_scaled_width_spin)

        self.max_scaled_height_spin = QSpinBox()
        self.max_scaled_height_spin.setMinimum(1)
        self.max_scaled_height_spin.setMaximum(1000000)
        safety_layout.addRow("Max scaled height (px):", self.max_scaled_height_spin)

        self.max_total_pixels_spin = QSpinBox()
        self.max_total_pixels_spin.setMinimum(1)
        self.max_total_pixels_spin.setMaximum(1000000000)
        self.max_total_pixels_spin.setSuffix(" (millions)")
        safety_layout.addRow("Max total pixels:", self.max_total_pixels_spin)

        safety_group.setLayout(safety_layout)
        safety_tab_layout.addWidget(safety_group)
        
        safety_tab_layout.addStretch()
        self.tabs.addTab(safety_tab, "Safety")

        # Audio Tab
        audio_tab = QWidget()
        audio_tab_layout = QVBoxLayout(audio_tab)
        
        audio_group = QGroupBox("Audio Generation")
        audio_layout = QFormLayout()
        
        self.audio_generator_combo = QComboBox()
        self.audio_generator_combo.addItems(sorted(AUDIO_GENERATORS.keys()))
        audio_layout.addRow("Generator:", self.audio_generator_combo)
        
        # Audio generator params
        self._audio_param_widgets = {}
        self._setup_audio_param_widgets(audio_layout)
        
        audio_group.setLayout(audio_layout)
        audio_tab_layout.addWidget(audio_group)
        
        # Transform-aware audio group
        transform_audio_group = QGroupBox("Transform-Aware Audio")
        transform_audio_layout = QFormLayout()
        
        self.use_transform_audio_check = QCheckBox("Use transform-aware audio")
        self.use_transform_audio_check.setChecked(True)  # Always enabled
        self.use_transform_audio_check.setEnabled(False)  # Can't disable - mandatory
        self.use_transform_audio_check.setToolTip("Transform-audio is required. Audio derives from projection geometry, not raw bytes.")
        transform_audio_layout.addRow("", self.use_transform_audio_check)
        
        # Traversal model selector
        self.traversal_model_combo = QComboBox()
        self.traversal_model_combo.addItem("(None - Sequential)", None)
        # Populate compatible traversals based on current projection
        self._update_traversal_models()
        # Connect projection type change to update traversals
        if hasattr(self, 'projection_type_combo'):
            self.projection_type_combo.currentTextChanged.connect(self._update_traversal_models)
        transform_audio_layout.addRow("Traversal model:", self.traversal_model_combo)
        
        # Traversal parameters (dynamic, shown based on selected traversal)
        self._traversal_param_widgets = {}
        self._traversal_params_layout = QFormLayout()
        self.traversal_model_combo.currentTextChanged.connect(self._update_traversal_params_visibility)
        traversal_params_widget = QWidget()
        traversal_params_widget.setLayout(self._traversal_params_layout)
        transform_audio_layout.addRow("Traversal Parameters:", traversal_params_widget)
        
        # Audio transform is derived from projection type - no separate selection
        # Transform params (dynamic, like projection params)
        self._audio_transform_param_widgets = {}
        self._audio_transform_params_layout = QFormLayout()
        transform_audio_layout.addRow("Transform Parameters:", QWidget())  # Spacer
        transform_params_widget = QWidget()
        transform_params_widget.setLayout(self._audio_transform_params_layout)
        transform_audio_layout.addRow("", transform_params_widget)
        
        transform_audio_group.setLayout(transform_audio_layout)
        audio_tab_layout.addWidget(transform_audio_group)
        
        audio_tab_layout.addStretch()
        self.tabs.addTab(audio_tab, "Audio")

        # Format Tab
        format_tab = QWidget()
        format_tab_layout = QVBoxLayout(format_tab)
        
        parser_group = QGroupBox("Binary Format")
        parser_layout = QFormLayout()
        
        self.format_label = QLabel("Unknown" if detected_format is None else detected_format.upper())
        self.format_label.setStyleSheet("font-weight: bold;")
        parser_layout.addRow("Detected format:", self.format_label)
        
        parser_group.setLayout(parser_layout)
        format_tab_layout.addWidget(parser_group)
        
        format_tab_layout.addStretch()
        self.tabs.addTab(format_tab, "Format")
        
        main_layout.addWidget(self.tabs)
        
        # Buttons
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        
        self.ok_button = QPushButton("OK")
        self.ok_button.clicked.connect(self.accept)
        button_layout.addWidget(self.ok_button)
        
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(self.cancel_button)
        
        main_layout.addLayout(button_layout)

        self.palette_combo.currentTextChanged.connect(
            self._update_palette_param_visibility
        )
        
        self.audio_generator_combo.currentTextChanged.connect(
            self._update_audio_param_visibility
        )
        
        # Transform-aware audio signals
        self.use_transform_audio_check.toggled.connect(self._on_transform_audio_toggled)
        # Audio transform is derived from projection type - sync when projection changes
        self.projection_type_combo.currentTextChanged.connect(self._on_projection_type_changed_with_audio_sync)

        # Load current config into UI
        self._load_configs(projection_config, view_config, safety_config, audio_config)

    def _setup_palette_param_widgets(self, layout: QFormLayout) -> None:
        """Create widgets for palette-specific parameters."""
        # Rainbow: saturation, value
        rainbow_sat = QDoubleSpinBox()
        rainbow_sat.setMinimum(0.0)
        rainbow_sat.setMaximum(1.0)
        rainbow_sat.setSingleStep(0.05)
        rainbow_sat.setObjectName("rainbow_saturation")

        rainbow_val = QDoubleSpinBox()
        rainbow_val.setMinimum(0.0)
        rainbow_val.setMaximum(1.0)
        rainbow_val.setSingleStep(0.05)
        rainbow_val.setObjectName("rainbow_value")

        self._palette_param_widgets["rainbow"] = {
            "saturation": rainbow_sat,
            "value": rainbow_val,
        }
        layout.addRow("Rainbow saturation:", rainbow_sat)
        layout.addRow("Rainbow value:", rainbow_val)

        # Fire: intensity_scale
        fire_intensity = QDoubleSpinBox()
        fire_intensity.setMinimum(0.0)
        fire_intensity.setMaximum(10.0)
        fire_intensity.setSingleStep(0.1)
        fire_intensity.setObjectName("fire_intensity_scale")
        self._palette_param_widgets["fire"] = {
            "intensity_scale": fire_intensity,
        }
        layout.addRow("Fire intensity scale:", fire_intensity)

        # Grayscale & viridis have no params
        self._palette_param_widgets["grayscale"] = {}
        self._palette_param_widgets["viridis"] = {}

        # Initial visibility based on current palette
        self._update_palette_param_visibility(self.palette_combo.currentText())
    
    def _setup_audio_param_widgets(self, layout: QFormLayout) -> None:
        """Create widgets for audio generator parameters."""
        # direct_byte_to_sample: sample_rate
        direct_sample_rate = QSpinBox()
        direct_sample_rate.setMinimum(8000)
        direct_sample_rate.setMaximum(192000)
        direct_sample_rate.setValue(44100)
        direct_sample_rate.setSingleStep(1000)
        self._audio_param_widgets["direct_byte_to_sample"] = {
            "sample_rate": direct_sample_rate,
        }
        layout.addRow("Sample rate:", direct_sample_rate)
        
        # normalized_float: sample_rate, amplitude
        norm_sample_rate = QSpinBox()
        norm_sample_rate.setMinimum(8000)
        norm_sample_rate.setMaximum(192000)
        norm_sample_rate.setValue(44100)
        norm_sample_rate.setSingleStep(1000)
        
        norm_amplitude = QDoubleSpinBox()
        norm_amplitude.setMinimum(0.0)
        norm_amplitude.setMaximum(1.0)
        norm_amplitude.setValue(0.8)
        norm_amplitude.setSingleStep(0.1)
        
        self._audio_param_widgets["normalized_float"] = {
            "sample_rate": norm_sample_rate,
            "amplitude": norm_amplitude,
        }
        layout.addRow("Normalized sample rate:", norm_sample_rate)
        layout.addRow("Normalized amplitude:", norm_amplitude)
        
        # frequency_based: sample_rate, base_freq
        freq_sample_rate = QSpinBox()
        freq_sample_rate.setMinimum(8000)
        freq_sample_rate.setMaximum(192000)
        freq_sample_rate.setValue(44100)
        freq_sample_rate.setSingleStep(1000)
        
        freq_base = QDoubleSpinBox()
        freq_base.setMinimum(20.0)
        freq_base.setMaximum(20000.0)
        freq_base.setValue(440.0)
        freq_base.setSingleStep(10.0)
        
        self._audio_param_widgets["frequency_based"] = {
            "sample_rate": freq_sample_rate,
            "base_freq": freq_base,
        }
        layout.addRow("Frequency sample rate:", freq_sample_rate)
        layout.addRow("Frequency base freq:", freq_base)
        
        # entropy_audio: sample_rate, window_size
        entropy_sample_rate = QSpinBox()
        entropy_sample_rate.setMinimum(8000)
        entropy_sample_rate.setMaximum(192000)
        entropy_sample_rate.setValue(44100)
        entropy_sample_rate.setSingleStep(1000)
        
        entropy_window = QSpinBox()
        entropy_window.setMinimum(64)
        entropy_window.setMaximum(4096)
        entropy_window.setValue(256)
        entropy_window.setSingleStep(64)
        
        self._audio_param_widgets["entropy_audio"] = {
            "sample_rate": entropy_sample_rate,
            "window_size": entropy_window,
        }
        layout.addRow("Entropy sample rate:", entropy_sample_rate)
        layout.addRow("Entropy window size:", entropy_window)
        
        # Initial visibility
        self._update_audio_param_visibility(self.audio_generator_combo.currentText())
    
    def _setup_projection_param_widgets(self) -> None:
        """Initialize projection parameter widgets for the current projection."""
        try:
            from core.projection_transforms import PROJECTION_TRANSFORMS
        except ImportError:
            self._projection_param_widgets = {}
            return
        
        # Cache available projections
        self._available_projections = dict(PROJECTION_TRANSFORMS)
        current_type = self.projection_type_combo.currentText()
        self._rebuild_projection_param_widgets(current_type)
    
    def _on_projection_type_changed(self, projection_type: str) -> None:
        """Handle projection type change from the combo box."""
        self._rebuild_projection_param_widgets(projection_type)
    
    def _on_projection_type_changed_with_audio_sync(self, projection_type: str) -> None:
        """Handle projection type change - sync audio transform params if enabled."""
        self._on_projection_type_changed(projection_type)
        
        # If transform-aware audio is enabled, rebuild audio transform params
        if self.use_transform_audio_check.isChecked():
            # Audio transform is derived from projection type
            self._rebuild_audio_transform_param_widgets(projection_type)
    
    def _rebuild_projection_param_widgets(self, projection_type: str) -> None:
        """Rebuild the parameter form for the selected projection type."""
        # Clear existing rows in the params layout (this deletes the widgets)
        while self._projection_params_layout.rowCount():
            self._projection_params_layout.removeRow(0)
        
        if not projection_type:
            return
        
        try:
            from core.projection_transforms import PROJECTION_TRANSFORMS
        except ImportError:
            return
        
        if projection_type not in PROJECTION_TRANSFORMS:
            return
        
        proj_transform = PROJECTION_TRANSFORMS[projection_type]
        default_params = proj_transform.get_default_params()
        
        # QSpinBox range limits (32-bit signed int)
        SPINBOX_MIN = -2147483648
        SPINBOX_MAX = 2147483647
        
        # Clear widget cache for this projection type since widgets were deleted
        # We'll create fresh widgets below
        widgets = {}
        
        for param_name, default_value in default_params.items():
            if not isinstance(default_value, (int, float)):
                continue
            
            # Always create new widget (old ones were deleted by removeRow)
            if isinstance(default_value, int):
                if not (SPINBOX_MIN <= default_value <= SPINBOX_MAX):
                    # Skip parameters that don't fit in QSpinBox
                    continue
                widget = QSpinBox()
                widget.setMinimum(SPINBOX_MIN)
                widget.setMaximum(SPINBOX_MAX)
                widget.setValue(int(default_value))
            else:
                widget = QDoubleSpinBox()
                widget.setMinimum(-1e6)
                widget.setMaximum(1e6)
                # Allow high precision control for projections (up to 10 decimals)
                widget.setDecimals(10)
                widget.setSingleStep(0.0000000001)
                widget.setValue(float(default_value))
            
            widget.setObjectName(f"{projection_type}_{param_name}")
            widgets[param_name] = widget
            
            label_text = param_name.replace('_', ' ').title()
            self._projection_params_layout.addRow(f"{label_text}:", widget)
        
        self._projection_param_widgets[projection_type] = widgets
    
    def _update_traversal_models(self) -> None:
        """Update traversal model combo box with compatible traversals for current projection."""
        try:
            from registries.traversal_models import get_compatible_traversals
            from core.projection_transforms import PROJECTION_TRANSFORMS
            
            # Get current projection type
            if hasattr(self, 'projection_type_combo'):
                projection_type = self.projection_type_combo.currentText()
            else:
                projection_type = 'linear'
            
            if projection_type and projection_type in PROJECTION_TRANSFORMS:
                projection_transform = PROJECTION_TRANSFORMS[projection_type]
                coordinate_model = projection_transform.get_coordinate_model()
                continuity_axes = projection_transform.get_continuity_axes()
                
                # Get compatible traversals
                compatible = get_compatible_traversals(projection_type, coordinate_model, continuity_axes)
                
                # Store current selection
                current_selection = self.traversal_model_combo.currentData()
                
                # Clear and repopulate
                self.traversal_model_combo.clear()
                self.traversal_model_combo.addItem("(None - Sequential)", None)
                
                for traversal_id in compatible:
                    from registries.traversal_models import get_traversal_model
                    traversal = get_traversal_model(traversal_id)
                    self.traversal_model_combo.addItem(traversal.name, traversal_id)
                
                # Restore selection if still available
                # Also restore if current_selection is None (user might have explicitly selected None)
                index = self.traversal_model_combo.findData(current_selection)
                if index >= 0:
                    self.traversal_model_combo.setCurrentIndex(index)
                elif current_selection is None:
                    # Explicitly set to None if that was the previous selection
                    self.traversal_model_combo.setCurrentIndex(0)  # First item is always "(None - Sequential)"
            else:
                # No projection selected, show all traversals
                self.traversal_model_combo.clear()
                self.traversal_model_combo.addItem("(None - Sequential)", None)
                from registries.traversal_models import TRAVERSAL_MODELS
                for traversal_id, traversal in sorted(TRAVERSAL_MODELS.items()):
                    self.traversal_model_combo.addItem(traversal.name, traversal_id)
        except (ImportError, AttributeError):
            # Fallback if traversal models not available
            self.traversal_model_combo.clear()
            self.traversal_model_combo.addItem("(None - Sequential)", None)
    
    def _update_traversal_params_visibility(self) -> None:
        """Update traversal parameter widgets based on selected traversal model."""
        # Clear existing widgets
        while self._traversal_params_layout.count():
            item = self._traversal_params_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._traversal_param_widgets.clear()
        
        # Get selected traversal
        traversal_id = self.traversal_model_combo.currentData()
        if not traversal_id:
            return
        
        try:
            from registries.traversal_models import get_traversal_model
            traversal = get_traversal_model(traversal_id)
            
            # Create widgets for each parameter in schema
            for param_name, param_schema in traversal.parameter_schema.items():
                param_type = param_schema.get('type', 'float')
                param_label = param_schema.get('label', param_name)
                param_default = param_schema.get('default', 0.0)
                param_min = param_schema.get('min', 0.0)
                param_max = param_schema.get('max', 100.0)
                
                if param_type == 'int':
                    widget = QSpinBox()
                    widget.setMinimum(int(param_min))
                    widget.setMaximum(int(param_max))
                    widget.setValue(int(param_default))
                elif param_type == 'choice':
                    widget = QComboBox()
                    choices = param_schema.get('choices', [])
                    widget.addItems(choices)
                    if param_default in choices:
                        index = widget.findText(str(param_default))
                        if index >= 0:
                            widget.setCurrentIndex(index)
                else:  # float
                    widget = QDoubleSpinBox()
                    widget.setMinimum(float(param_min))
                    widget.setMaximum(float(param_max))
                    widget.setValue(float(param_default))
                    widget.setSingleStep(0.1)
                
                widget.setObjectName(f"traversal_{param_name}")
                self._traversal_param_widgets[param_name] = widget
                self._traversal_params_layout.addRow(f"{param_label}:", widget)
        except (ImportError, AttributeError, KeyError):
            # Traversal not found or error, skip params
            pass
    
    def _update_audio_param_visibility(self, generator: str) -> None:
        """Enable/disable audio param widgets based on selected generator."""
        for name, widgets in self._audio_param_widgets.items():
            enabled = name == generator
            for widget in widgets.values():
                widget.setEnabled(enabled)
    
    def _on_transform_audio_toggled(self, checked: bool) -> None:
        """Handle transform-aware audio checkbox toggle."""
        # Rebuild param widgets if enabled (audio transform derived from projection type)
        if checked:
            projection_type = self.projection_type_combo.currentText()
            if projection_type:
                self._rebuild_audio_transform_param_widgets(projection_type)
        else:
            # Clear param widgets
            while self._audio_transform_params_layout.rowCount():
                self._audio_transform_params_layout.removeRow(0)
            self._audio_transform_param_widgets.clear()
            
            # Disable all widgets in the transform params layout
            for i in range(self._audio_transform_params_layout.rowCount()):
                item = self._audio_transform_params_layout.itemAt(i, QFormLayout.FieldRole)
                if item and item.widget():
                    item.widget().setEnabled(False)
    
    def _rebuild_audio_transform_param_widgets(self, projection_type: str) -> None:
        """Rebuild the parameter form for the audio transform derived from projection type."""
        # Clear existing rows (this deletes the widgets)
        while self._audio_transform_params_layout.rowCount():
            self._audio_transform_params_layout.removeRow(0)
        
        if not projection_type:
            return
        
        # Get audio transform + schema for this projection type from unified registry
        from core.transform_registry import (
            get_audio_transform,
            validate_registry,
            get_audio_param_schema,
        )
        try:
            validate_registry()
            audio_transform_func = get_audio_transform(projection_type)
        except (KeyError, RuntimeError) as e:
            # If transform not found, fail fast
            print(f"Warning: No audio transform for projection '{projection_type}': {e}")
            return
        
        # Get schema and derive defaults (schema is single source of truth)
        try:
            schema = get_audio_param_schema(projection_type)
        except Exception as e:
            print(f"Warning: No audio schema for projection '{projection_type}': {e}")
            return
        default_params = {}
        for name, meta in schema.items():
            if 'default' in meta:
                default_params[name] = meta['default']
        
        # QSpinBox range limits (32-bit signed int)
        SPINBOX_MIN = -2147483648
        SPINBOX_MAX = 2147483647
        
        # Clear widget cache for this projection type since widgets were deleted
        # We'll create fresh widgets below
        widgets = {}
        
        for param_name, meta in schema.items():
            # Skip non-numeric types for now (UI only builds spinboxes)
            p_type = meta.get('type', 'float')
            default_value = default_params.get(param_name)
            if p_type not in ('int', 'float'):
                continue
            
            # For optional parameters without defaults, skip widget creation
            # They will use schema defaults during validation
            is_required = meta.get('required', False)
            if default_value is None and not is_required:
                # Optional parameter without default - skip widget
                # It will use schema default (if any) or be omitted
                continue
            
            # If required but no default, we must have a value
            # Use 0 as fallback only for required params (shouldn't happen with proper schemas)
            if default_value is None:
                if is_required:
                    # Required param without default - this is a schema error, but we'll use 0
                    # The validation will catch this later
                    default_value = 0
                else:
                    # Optional param without default - skip
                    continue
            
            # Always create new widget (old ones were deleted by removeRow)
            if p_type == 'int':
                if not (SPINBOX_MIN <= default_value <= SPINBOX_MAX):
                    continue
                widget = QSpinBox()
                widget.setMinimum(SPINBOX_MIN)
                widget.setMaximum(SPINBOX_MAX)
                widget.setValue(int(default_value))
            else:  # float
                widget = QDoubleSpinBox()
                widget.setMinimum(-1e6)
                widget.setMaximum(1e6)
                widget.setDecimals(10)
                widget.setSingleStep(0.01)
                widget.setValue(float(default_value))
            
            widget.setObjectName(f"{projection_type}_{param_name}")
            widgets[param_name] = widget
            
            label_text = param_name.replace('_', ' ').title()
            self._audio_transform_params_layout.addRow(f"{label_text}:", widget)
        
        self._audio_transform_param_widgets[projection_type] = widgets

    def _update_palette_param_visibility(self, palette: str) -> None:
        """Enable/disable param widgets based on selected palette."""
        # Enable widgets only for active palette, disable others
        for name, widgets in self._palette_param_widgets.items():
            enabled = name == palette
            for widget in widgets.values():
                widget.setEnabled(enabled)

    def _load_configs(
        self,
        proj_cfg: ProjectionConfig,
        view_cfg: ProjectionViewConfig,
        safety_cfg: ProjectionSafetyConfig,
        audio_cfg: AudioConfig = None,
    ) -> None:
        """Load projection, view, and safety configuration into the dialog widgets."""
        # Row width
        self.row_width_spin.setValue(int(proj_cfg.row_width))

        # Pixel scales
        self.pixel_scale_x_spin.setValue(int(view_cfg.pixel_scale_x))
        self.pixel_scale_y_spin.setValue(int(view_cfg.pixel_scale_y))

        # Safety config
        idx = self.safety_policy_combo.findText(safety_cfg.policy)
        if idx >= 0:
            self.safety_policy_combo.setCurrentIndex(idx)
        self.max_scaled_width_spin.setValue(int(safety_cfg.max_scaled_width))
        self.max_scaled_height_spin.setValue(int(safety_cfg.max_scaled_height))
        # Convert total pixels to millions for display
        max_total_millions = int(safety_cfg.max_total_pixels // 1_000_000)
        self.max_total_pixels_spin.setValue(max_total_millions)

        # Palette
        idx = self.palette_combo.findText(proj_cfg.color_palette)
        if idx >= 0:
            self.palette_combo.setCurrentIndex(idx)

        # Palette params
        palette_name = proj_cfg.color_palette
        params = proj_cfg.palette_params or {}

        if palette_name in self._palette_param_widgets:
            widgets = self._palette_param_widgets[palette_name]
            for key, widget in widgets.items():
                if key in params:
                    widget.setValue(float(params[key]))
        
        # Projection type and params
        projection_type = getattr(proj_cfg, 'projection_type', 'linear')
        idx = self.projection_type_combo.findText(projection_type)
        if idx >= 0:
            self.projection_type_combo.setCurrentIndex(idx)
        
        projection_params = getattr(proj_cfg, 'projection_params', None) or {}
        if projection_type in self._projection_param_widgets:
            widgets = self._projection_param_widgets[projection_type]
            for key, widget in widgets.items():
                if key in projection_params:
                    if isinstance(widget, QSpinBox):
                        widget.setValue(int(projection_params[key]))
                    elif isinstance(widget, QDoubleSpinBox):
                        widget.setValue(float(projection_params[key]))
        
        # Audio config
        if audio_cfg is not None:
            idx = self.audio_generator_combo.findText(audio_cfg.generator)
            if idx >= 0:
                self.audio_generator_combo.setCurrentIndex(idx)
            
            generator_name = audio_cfg.generator
            params = audio_cfg.generator_params or {}
            
            if generator_name in self._audio_param_widgets:
                widgets = self._audio_param_widgets[generator_name]
                for key, widget in widgets.items():
                    if key in params:
                        if isinstance(widget, QSpinBox):
                            widget.setValue(int(params[key]))
                        elif isinstance(widget, QDoubleSpinBox):
                            widget.setValue(float(params[key]))
            
            # Load transform-aware audio settings
            if audio_cfg.use_transform_audio:
                self.use_transform_audio_check.setChecked(True)
                # Audio transform is derived from projection type
                # Get current projection type and rebuild audio transform params
                projection_type = self.projection_type_combo.currentText()
                if projection_type:
                    # Rebuild widgets first to ensure they exist
                    self._rebuild_audio_transform_param_widgets(projection_type)
                    # Update traversal models based on projection
                    self._update_traversal_models()
                    
                    # Load transform params
                    transform_params = audio_cfg.transform_params or {}
                    
                    # Load traversal model if stored in transform_params
                    # Always check for _traversal_model_id (even if None) to preserve user's choice
                    if '_traversal_model_id' in transform_params:
                        traversal_id = transform_params['_traversal_model_id']
                        # Find and set the traversal model (None is valid - means "Sequential")
                        index = self.traversal_model_combo.findData(traversal_id)
                        if index >= 0:
                            self.traversal_model_combo.setCurrentIndex(index)
                            self._update_traversal_params_visibility()
                            
                            # Load traversal params (only if traversal model is not None)
                            if traversal_id is not None and '_traversal_params' in transform_params:
                                traversal_params = transform_params['_traversal_params']
                                for param_name, param_value in traversal_params.items():
                                    if param_name in self._traversal_param_widgets:
                                        widget = self._traversal_param_widgets[param_name]
                                        if isinstance(widget, QSpinBox):
                                            widget.setValue(int(param_value))
                                        elif isinstance(widget, QDoubleSpinBox):
                                            widget.setValue(float(param_value))
                                        elif isinstance(widget, QComboBox):
                                            index = widget.findText(str(param_value))
                                            if index >= 0:
                                                widget.setCurrentIndex(index)
                        elif traversal_id is None:
                            # Explicitly set to None (Sequential) if that's what was saved
                            self.traversal_model_combo.setCurrentIndex(0)  # First item is always "(None - Sequential)"
                    
                    # Load audio transform params (excluding internal traversal fields)
                    if projection_type in self._audio_transform_param_widgets:
                        widgets = self._audio_transform_param_widgets[projection_type]
                        for key, widget in widgets.items():
                            if key in transform_params and not key.startswith('_'):
                                if isinstance(widget, QSpinBox):
                                    widget.setValue(int(transform_params[key]))
                                elif isinstance(widget, QDoubleSpinBox):
                                    widget.setValue(float(transform_params[key]))
            else:
                self.use_transform_audio_check.setChecked(False)
                # Audio transform is derived from projection type - no separate control needed

    def get_configs(self) -> tuple[ProjectionConfig, ProjectionViewConfig, ProjectionSafetyConfig, AudioConfig, int, str, bool, list, list]:
        """Build configs from current UI state. Validates all inputs."""
        # Validate row width - use preset if not manual override
        if not self.manual_row_width_check.isChecked():
            preset_name = self.preset_combo.currentText()
            if preset_name and hasattr(self.parent(), '_data') and self.parent()._data:
                # Calculate row_width from preset
                try:
                    default_params = get_default_params(preset_name)
                    user_params = self.parent()._preset_params.get(preset_name, {}) if hasattr(self.parent(), '_preset_params') else {}
                    preset_params = {**default_params, **user_params}
                    row_width = get_row_width(preset_name, self.parent()._data, preset_params)
                    # Update spinbox to reflect calculated value
                    self.row_width_spin.setValue(row_width)
                except Exception as e:
                    # Fallback to spinbox value if preset calculation fails
                    row_width = self.row_width_spin.value()
            else:
                row_width = self.row_width_spin.value()
        else:
            row_width = self.row_width_spin.value()
        
        if row_width <= 0:
            raise ValueError(f"Row width must be > 0, got {row_width}")
        
        # Validate palette
        palette = self.palette_combo.currentText()
        if not palette:
            raise ValueError("Color palette must be selected")
        
        # Collect palette params
        palette_params: dict = {}
        if palette in self._palette_param_widgets:
            for key, widget in self._palette_param_widgets[palette].items():
                value = widget.value()
                if value is None:
                    raise ValueError(f"Palette parameter '{key}' has no value")
                palette_params[key] = value

        # Validate pixel scales
        pixel_scale_x = self.pixel_scale_x_spin.value()
        pixel_scale_y = self.pixel_scale_y_spin.value()
        if pixel_scale_x <= 0 or pixel_scale_y <= 0:
            raise ValueError(
                f"Pixel scales must be > 0, got ({pixel_scale_x}, {pixel_scale_y})"
            )

        # Get section coloring setting
        enable_section_tinting = self.enable_section_tinting_check.isChecked()
        section_colors = None
        if enable_section_tinting and hasattr(self._projection_config, 'section_colors') and self._projection_config.section_colors:
            section_colors = self._projection_config.section_colors
        
        # Get projection type and params
        projection_type = self.projection_type_combo.currentText()
        if not projection_type:
            projection_type = 'linear'
        
        projection_params = {}
        if projection_type in self._projection_param_widgets:
            widgets = self._projection_param_widgets[projection_type]
            for key, widget in widgets.items():
                if isinstance(widget, QSpinBox):
                    value = widget.value()
                elif isinstance(widget, QDoubleSpinBox):
                    value = widget.value()
                else:
                    continue
                projection_params[key] = value
        
        proj_cfg = ProjectionConfig(
            row_width=row_width,
            color_palette=palette,
            palette_params=palette_params,
            section_colors=section_colors,
            enable_section_tinting=enable_section_tinting,
            projection_type=projection_type,
            projection_params=projection_params if projection_params else None,
        )

        view_cfg = ProjectionViewConfig(
            pixel_scale_x=pixel_scale_x,
            pixel_scale_y=pixel_scale_y,
        )
        
        # Validate safety config
        policy = self.safety_policy_combo.currentText()
        if not policy or policy not in ("strict", "auto_fit_height"):
            raise ValueError(f"Safety policy must be 'strict' or 'auto_fit_height', got '{policy}'")
        
        max_scaled_width = self.max_scaled_width_spin.value()
        max_scaled_height = self.max_scaled_height_spin.value()
        max_total_pixels_millions = self.max_total_pixels_spin.value()
        
        if max_scaled_width <= 0:
            raise ValueError(f"Max scaled width must be > 0, got {max_scaled_width}")
        if max_scaled_height <= 0:
            raise ValueError(f"Max scaled height must be > 0, got {max_scaled_height}")
        if max_total_pixels_millions <= 0:
            raise ValueError(f"Max total pixels must be > 0, got {max_total_pixels_millions}")
        
        # Convert millions back to actual pixel count
        max_total_pixels = max_total_pixels_millions * 1_000_000
        
        safety_cfg = ProjectionSafetyConfig(
            max_scaled_width=max_scaled_width,
            max_scaled_height=max_scaled_height,
            max_total_pixels=max_total_pixels,
            policy=policy,
            policy_params={},  # No params for current policies
        )
        
        # Validate audio generator
        generator = self.audio_generator_combo.currentText()
        if not generator:
            raise ValueError("Audio generator must be selected")
        
        # Collect generator params
        generator_params: dict = {}
        if generator in self._audio_param_widgets:
            for key, widget in self._audio_param_widgets[generator].items():
                if isinstance(widget, QSpinBox):
                    value = widget.value()
                elif isinstance(widget, QDoubleSpinBox):
                    value = widget.value()
                else:
                    continue
                
                if value is None:
                    raise ValueError(f"Audio generator parameter '{key}' has no value")
                generator_params[key] = value
        
        # Collect transform-aware audio settings
        use_transform_audio = self.use_transform_audio_check.isChecked()
        transform_params = None
        traversal_model_id = None
        traversal_params = {}
        
        if use_transform_audio:
            # Audio transform is derived from projection type (source of truth)
            projection_type = self.projection_type_combo.currentText()
            if not projection_type:
                raise ValueError("Projection type must be selected when transform-aware audio is enabled")
            
            # Validate that audio transform exists for this projection
            from core.transform_registry import get_audio_transform, validate_registry
            try:
                validate_registry()
                audio_transform_func = get_audio_transform(projection_type)
            except (KeyError, RuntimeError) as e:
                raise ValueError(f"No audio transform available for projection '{projection_type}': {e}") from e
            
            # Get traversal model if selected
            if hasattr(self, 'traversal_model_combo'):
                traversal_model_id = self.traversal_model_combo.currentData()
                
                # Collect traversal parameters (if traversal model is selected)
                if traversal_model_id is not None:
                    # Collect parameters from widgets (traversal_param_widgets is keyed by param names)
                    for param_name, widget in self._traversal_param_widgets.items():
                        if isinstance(widget, QSpinBox):
                            traversal_params[param_name] = widget.value()
                        elif isinstance(widget, QDoubleSpinBox):
                            traversal_params[param_name] = widget.value()
                        elif isinstance(widget, QComboBox):
                            traversal_params[param_name] = widget.currentText()
            
            # Ensure widgets are built for the current projection
            if projection_type not in self._audio_transform_param_widgets:
                self._rebuild_audio_transform_param_widgets(projection_type)
            
            # Collect transform params
            # Only include params that differ from schema defaults
            # This prevents setting optional params to 0 when they should use defaults
            transform_params = {}
            if projection_type in self._audio_transform_param_widgets:
                from registries.audio_transforms import get_audio_param_schema
                widgets = self._audio_transform_param_widgets[projection_type]
                schema = get_audio_param_schema(projection_type)
                for key, widget in widgets.items():
                    if key not in schema:
                        continue  # Skip if not in schema (shouldn't happen)
                    
                    meta = schema[key]
                    schema_default = meta.get('default')
                    
                    if isinstance(widget, QSpinBox):
                        widget_value = widget.value()
                        # Only include if different from default (or no default exists)
                        if schema_default is None or widget_value != schema_default:
                            transform_params[key] = widget_value
                    elif isinstance(widget, QDoubleSpinBox):
                        widget_value = widget.value()
                        # Only include if different from default (or no default exists)
                        if schema_default is None or abs(widget_value - schema_default) > 1e-9:
                            transform_params[key] = widget_value
                    else:
                        raise ValueError(f"Unknown widget type for transform param '{key}'")
            else:
                # No widgets -> no explicit transform params; PCM engine will
                # merge against schema defaults and validate.
                transform_params = {}
            
            # Save traversal model and params to transform_params
            # Always save traversal_model_id (even if None) to preserve user's explicit choice
            transform_params['_traversal_model_id'] = traversal_model_id
            if traversal_params:
                transform_params['_traversal_params'] = traversal_params
        
        audio_cfg = AudioConfig(
            generator=generator,
            generator_params=generator_params,
            use_transform_audio=use_transform_audio,
            # audio_transform removed - derived from projection_type
            transform_params=transform_params,
        )
        
        # Get playback step size
        playback_step_size = self.playback_step_size_spin.value()
        
        # Get playback direction
        playback_direction = self.playback_direction_combo.currentText()
        
        # Get resource discovery settings
        enable_resource_discovery = self.enable_resource_discovery_check.isChecked()
        selected_detectors = [self.graphics_detectors_list.item(i).text() 
                            for i in range(self.graphics_detectors_list.count())
                            if self.graphics_detectors_list.item(i).isSelected()]
        selected_strategies = [self.reference_strategies_list.item(i).text() 
                              for i in range(self.reference_strategies_list.count())
                              if self.reference_strategies_list.item(i).isSelected()]

        return proj_cfg, view_cfg, safety_cfg, audio_cfg, playback_step_size, playback_direction, enable_resource_discovery, selected_detectors, selected_strategies
    
    def _on_apply_preset(self):
        """Apply preset immediately without closing dialog."""
        if not self.manual_row_width_check.isChecked():
            preset_name = self.preset_combo.currentText()
            if preset_name and hasattr(self.parent(), '_apply_preset_live'):
                try:
                    self.parent()._apply_preset_live(preset_name)
                    # Update row_width_spin to reflect the new preset value
                    if hasattr(self.parent(), '_data') and self.parent()._data:
                        default_params = get_default_params(preset_name)
                        user_params = self.parent()._preset_params.get(preset_name, {})
                        preset_params = {**default_params, **user_params}
                        new_row_width = get_row_width(preset_name, self.parent()._data, preset_params)
                        self.row_width_spin.setValue(new_row_width)
                    # Show feedback
                    self.parent().statusBar().showMessage(
                        f"Applied preset: {preset_name}", 2000
                    )
                except Exception as e:
                    self.parent().statusBar().showMessage(
                        f"Preset error: {e}", 5000
                    )
    
    def accept(self):
        """Handle OK button - apply preset if selected."""
        # Apply preset if selected and not manual override
        if not self.manual_row_width_check.isChecked():
            preset_name = self.preset_combo.currentText()
            if preset_name:
                # Trigger live preset switch
                if hasattr(self.parent(), '_apply_preset_live'):
                    try:
                        self.parent()._apply_preset_live(preset_name)
                        # Update row_width_spin to reflect the new preset value
                        if hasattr(self.parent(), '_data') and self.parent()._data:
                            default_params = get_default_params(preset_name)
                            user_params = self.parent()._preset_params.get(preset_name, {}) if hasattr(self.parent(), '_preset_params') else {}
                            preset_params = {**default_params, **user_params}
                            new_row_width = get_row_width(preset_name, self.parent()._data, preset_params)
                            self.row_width_spin.setValue(new_row_width)
                    except Exception as e:
                        # Show error but don't prevent dialog from closing
                        self.parent().statusBar().showMessage(
                            f"Preset error: {e}", 5000
                        )
        
        super().accept()
