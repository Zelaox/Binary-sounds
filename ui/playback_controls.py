"""
Playback Controls with Scrubber and Audio Playback
"""

from PyQt5.QtWidgets import (QWidget, QHBoxLayout, QPushButton, QSlider, 
                             QLabel, QSpinBox)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer
import numpy as np


class PlaybackControls(QWidget):
    """Playback controls with scrubber for waterfall."""
    
    # Signals
    play_paused = pyqtSignal(bool)  # True = playing, False = paused
    offset_changed = pyqtSignal(int)  # User scrubbed to new offset
    speed_changed = pyqtSignal(float)  # Playback speed multiplier
    play_audio_requested = pyqtSignal()  # Request to play audio from current data
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self._is_playing = False
        self._current_offset = 0
        self._max_offset = 0
        self._playback_speed = 1.0
        self._playback_step_size = 1024  # Default step size
        self._playback_strategy = 'fixed_step'  # Default strategy
        self._playback_params = {'step_size': 1024}  # Default params
        self._playback_direction = 'horizontal'  # 'horizontal' or 'vertical'
        self._row_width = 256  # For vertical playback mapping
        self._updating_from_external = False  # Flag to prevent circular updates
        self._last_emitted_offset = -1  # Track last emitted offset to prevent rapid updates
        self._min_update_threshold = 200  # Minimum logical position difference to emit update (increased to reduce jitter)
        self._audio_driving = False  # Flag: True when audio manager is driving playback (don't emit offset_changed from timer)
        
        # Timer for playback
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_timer_tick)
        
        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        
        # Play/Pause button
        self.play_button = QPushButton("▶")
        self.play_button.setFixedWidth(40)
        self.play_button.clicked.connect(self._toggle_playback)
        layout.addWidget(self.play_button)
        
        # Offset label
        self.offset_label = QLabel("Offset: 0")
        self.offset_label.setMinimumWidth(100)
        layout.addWidget(self.offset_label)
        
        # Scrubber slider
        self.scrubber = QSlider(Qt.Horizontal)
        self.scrubber.setMinimum(0)
        self.scrubber.setMaximum(0)
        self.scrubber.valueChanged.connect(self._on_scrubber_changed)
        layout.addWidget(self.scrubber, stretch=1)
        
        # Max offset label
        self.max_label = QLabel("0")
        self.max_label.setMinimumWidth(80)
        layout.addWidget(self.max_label)
        
        # Speed control
        speed_label = QLabel("Speed:")
        layout.addWidget(speed_label)
        
        self.speed_spin = QSpinBox()
        self.speed_spin.setMinimum(1)
        self.speed_spin.setMaximum(100)
        self.speed_spin.setValue(10)
        self.speed_spin.setSuffix("x")
        self.speed_spin.valueChanged.connect(self._on_speed_changed)
        layout.addWidget(self.speed_spin)
        
        # Audio playback button removed - integrated with play/pause
    
    def set_max_offset(self, max_offset: int):
        """Set maximum offset (file size)."""
        self._max_offset = max_offset
        self.scrubber.setMaximum(max_offset)
        self.max_label.setText(str(max_offset))
        self._update_offset_label()
    
    def set_playback_direction(self, direction: str):
        """Set playback direction: 'horizontal' or 'vertical'."""
        if direction not in ('horizontal', 'vertical'):
            raise ValueError(f"playback_direction must be 'horizontal' or 'vertical', got '{direction}'")
        
        # When direction changes, we need to convert current byte offset to new logical position
        # to keep the scrubber in sync
        if direction != self._playback_direction:
            old_direction = self._playback_direction
            self._playback_direction = direction
            
            # Convert current byte offset to logical position in new direction
            logical_pos = self._byte_to_logical_offset(self._current_offset)
            
            # Update scrubber to show correct logical position
            self.scrubber.blockSignals(True)
            self.scrubber.setValue(logical_pos)
            self.scrubber.blockSignals(False)
            
            # Reset last emitted to prevent threshold issues
            self._last_emitted_offset = -1
    
    def set_row_width(self, row_width: int):
        """Set row width for vertical playback mapping."""
        if row_width <= 0:
            raise ValueError(f"row_width must be > 0, got {row_width}")
        self._row_width = row_width
    
    def _logical_to_byte_offset(self, logical_pos: int) -> int:
        """
        Map logical playback position to actual byte offset based on direction.
        
        Args:
            logical_pos: Logical position (0 to max_offset-1)
        
        Returns:
            Actual byte offset in file
        """
        if self._playback_direction == 'horizontal':
            # Horizontal: row by row, left to right (linear)
            return logical_pos
        else:
            # Vertical: column by column, top to bottom
            if self._row_width <= 0 or self._max_offset == 0:
                return logical_pos  # Fallback to linear if invalid
            
            num_rows = (self._max_offset + self._row_width - 1) // self._row_width  # Ceiling division
            if num_rows == 0:
                return logical_pos
            
            # Map logical position to (column, row)
            column = logical_pos // num_rows
            row = logical_pos % num_rows
            
            # Convert to byte offset: row * row_width + column
            byte_offset = row * self._row_width + column
            
            # Clamp to valid range
            return max(0, min(byte_offset, self._max_offset - 1))
    
    def _byte_to_logical_offset(self, byte_offset: int) -> int:
        """
        Map actual byte offset to logical playback position based on direction.
        
        Args:
            byte_offset: Actual byte offset in file
        
        Returns:
            Logical playback position
        """
        if self._playback_direction == 'horizontal':
            # Horizontal: 1:1 mapping
            return byte_offset
        else:
            # Vertical: reverse mapping
            if self._row_width <= 0 or self._max_offset == 0:
                return byte_offset  # Fallback to linear if invalid
            
            num_rows = (self._max_offset + self._row_width - 1) // self._row_width
            if num_rows == 0:
                return byte_offset
            
            # Convert byte offset to (row, column)
            row = byte_offset // self._row_width
            column = byte_offset % self._row_width
            
            # Convert to logical position: column * num_rows + row
            logical_pos = column * num_rows + row
            
            # Clamp to valid range
            return max(0, min(logical_pos, self._max_offset - 1))
    
    def set_audio_driving(self, audio_driving: bool):
        """
        Set whether audio manager is driving playback.
        When True, timer will not emit offset_changed signals (prevents echo from rapid seeks).
        
        Args:
            audio_driving: True if audio manager is driving playback
        """
        self._audio_driving = audio_driving
    
    def set_current_offset(self, offset: int, emit_signal: bool = False):
        """
        Set current offset (from external source).
        
        Args:
            offset: Byte offset to set
            emit_signal: If True, emit offset_changed signal. If False, suppress to prevent loops.
        """
        if not self.scrubber.isSliderDown():  # Don't update if user is dragging
            self._updating_from_external = True
            self._current_offset = max(0, min(offset, self._max_offset))
            # Convert byte offset to logical position for scrubber
            logical_pos = self._byte_to_logical_offset(self._current_offset)
            # Block signals to prevent UI loop
            self.scrubber.blockSignals(True)
            self.scrubber.setValue(logical_pos)
            self.scrubber.blockSignals(False)
            self._update_offset_label()
            self._updating_from_external = False
    
    def _update_offset_label(self):
        """Update offset label text."""
        self.offset_label.setText(f"Offset: {self._current_offset:,}")
    
    def _toggle_playback(self):
        """Toggle play/pause."""
        self._is_playing = not self._is_playing
        
        if self._is_playing:
            self.play_button.setText("⏸")
            # Start timer (update every 100ms)
            interval = int(100 / self._playback_speed)
            self._timer.start(max(10, interval))
        else:
            self.play_button.setText("▶")
            self._timer.stop()
        
        self.play_paused.emit(self._is_playing)
    
    def set_playback_step_size(self, step_size: int) -> None:
        """Set playback step size (for fixed_step strategy)."""
        if step_size < 1:
            raise ValueError(f"step_size must be >= 1, got {step_size}")
        self._playback_step_size = step_size
        self._playback_params['step_size'] = step_size
    
    def set_playback_strategy(self, strategy: str, params: dict) -> None:
        """Set playback strategy and parameters."""
        self._playback_strategy = strategy
        self._playback_params = params
        # Update step size if using fixed_step
        if strategy == 'fixed_step' and 'step_size' in params:
            self._playback_step_size = int(params['step_size'])
    
    def _calculate_step_size(self) -> int:
        """Calculate step size using current strategy."""
        try:
            from registries.playback_strategies import calculate_step_size
            return calculate_step_size(
                self._playback_strategy,
                self._max_offset,
                self._playback_params
            )
        except Exception as e:
            print(f"Error calculating step size: {e}, using default")
            return self._playback_step_size
    
    def _on_timer_tick(self):
        """Timer tick for playback."""
        if self._is_playing:
            try:
                # CRITICAL: If audio is playing, audio manager drives position.
                # Timer should only update UI, NOT emit offset_changed signals that trigger seeks.
                # Check if we're in "audio-driven" mode (audio manager is playing)
                # This is indicated by _updating_from_external being True during audio playback
                audio_driving = getattr(self, '_audio_driving', False)
                
                # Calculate step size using strategy
                step = self._calculate_step_size()
                # Apply speed multiplier
                step = max(1, int(step * self._playback_speed))
                
                # Get current logical position based on direction
                current_logical = self._byte_to_logical_offset(self._current_offset)
                
                # Calculate new position - allow going to max_offset (which represents "past the end")
                # We'll check if we've actually reached the end after conversion
                new_logical = current_logical + step
                
                # Check if we've gone past the end
                if new_logical >= self._max_offset:
                    # Reached or passed end, stop at last valid position
                    self._is_playing = False
                    self.play_button.setText("▶")
                    self._timer.stop()
                    self.play_paused.emit(False)
                    new_logical = self._max_offset - 1  # Set to last valid logical position
                
                # Convert logical position back to byte offset
                new_byte_offset = self._logical_to_byte_offset(new_logical)
                
                # Always update internal state
                self._current_offset = new_byte_offset
                
                # Update UI with throttling (every 1000 logical positions or at end)
                # Use larger threshold to reduce jitter
                last_logical = self._byte_to_logical_offset(self._last_emitted_offset) if self._last_emitted_offset >= 0 else current_logical
                logical_diff = abs(new_logical - last_logical)
                if logical_diff >= 1000 or new_logical >= self._max_offset - 1:
                    # Update scrubber to show logical position (clamp to valid range)
                    scrubber_value = min(new_logical, self._max_offset - 1)
                    self.scrubber.blockSignals(True)
                    self.scrubber.setValue(scrubber_value)
                    self.scrubber.blockSignals(False)
                    self._update_offset_label()
                
                # CRITICAL: Only emit offset_changed if audio is NOT driving playback
                # When audio is playing, audio manager emits position_changed which updates us,
                # so we should NOT emit offset_changed (which would trigger seeks and cause echo)
                if not audio_driving:
                    # Emit offset_changed only if significant change (prevents jitter)
                    # Use larger threshold and check logical difference, not just byte difference
                    if logical_diff >= self._min_update_threshold or new_logical >= self._max_offset - 1:
                        self.offset_changed.emit(new_byte_offset)
                        self._last_emitted_offset = new_byte_offset
                # else: Audio is driving, don't emit - let audio manager control position
            except (ValueError, OverflowError) as e:
                # Handle overflow or invalid offset
                print(f"Playback tick error: {e}")
                self._is_playing = False
                self.play_button.setText("▶")
                self._timer.stop()
                self.play_paused.emit(False)
    
    def _on_scrubber_changed(self, value: int):
        """Handle scrubber value change."""
        # Don't process if we're updating from external source
        if self._updating_from_external:
            return
        
        # Scrubber value is logical position, convert to byte offset
        byte_offset = self._logical_to_byte_offset(value)
        self._current_offset = byte_offset
        self._update_offset_label()
        # Always emit on user scrub (no threshold)
        self.offset_changed.emit(byte_offset)
        self._last_emitted_offset = byte_offset
    
    def _on_speed_changed(self, value: int):
        """Handle speed change."""
        self._playback_speed = value / 10.0  # Convert 1-100 to 0.1-10.0
        self.speed_changed.emit(self._playback_speed)
        
        # Update timer interval if playing
        if self._is_playing:
            interval = int(100 / self._playback_speed)
            self._timer.start(max(10, interval))
    
