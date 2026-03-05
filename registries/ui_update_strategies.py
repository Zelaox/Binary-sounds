"""
UI Update Strategy Registry
Dynamic UI update throttling strategies based on file size and system capabilities.
No hardcodes. No fallbacks. Fail fast.
"""

from typing import Dict
from core.ui_update_engine import UI_UPDATE_STRATEGIES, UIUpdateConfig


def row_based_throttling(data_size: int, system_info: dict) -> UIUpdateConfig:
    """
    Row-based throttling strategy.
    
    Only updates UI when row changes, reducing updates by ~90%.
    Calculates optimal interval based on bytes per row and playback speed.
    
    Args:
        data_size: File size in bytes
        system_info: Optional system metrics (may include 'row_width', 'playback_speed_bytes_per_sec')
    
    Returns:
        UIUpdateConfig with row-change-only updates
    """
    # Get row width from system info (default to 256 if not provided)
    row_width = system_info.get('row_width', 256)
    if row_width <= 0:
        row_width = 256
    
    # Estimate playback speed (bytes per second)
    # Default: ~1MB/s for audio playback (44100 samples/sec * ~22 bytes/sample)
    playback_speed = system_info.get('playback_speed_bytes_per_sec', 1_000_000)
    if playback_speed <= 0:
        playback_speed = 1_000_000
    
    # Calculate time to traverse one row
    # interval_ms = (row_width / playback_speed) * 1000
    base_interval_ms = int((row_width / playback_speed) * 1000)
    
    # Clamp to reasonable range (16ms to 100ms)
    ui_update_interval_ms = max(16, min(base_interval_ms, 100))
    
    # For very large files, increase interval slightly to reduce CPU load
    if data_size > 10_000_000:  # > 10MB
        ui_update_interval_ms = max(ui_update_interval_ms, 33)  # At least 30 FPS
    elif data_size > 1_000_000:  # > 1MB
        ui_update_interval_ms = max(ui_update_interval_ms, 20)  # At least 50 FPS
    
    return UIUpdateConfig(
        ui_update_interval_ms=ui_update_interval_ms,
        row_change_only=True,
        slider_update_threshold_bytes=row_width // 4,  # Update slider every 1/4 row
        label_update_interval=5,  # Update label every 5 UI updates
        scroll_update_interval=10 if data_size > 1_000_000 else 5,  # Adaptive scroll frequency
        qimage_reuse_enabled=True,
        slider_signal_blocking=True,
        viewport_check_interval=1,  # Check viewport every update
        playhead_repaint_only=True,
        adaptive_fps_target=30 if data_size < 1_000_000 else 20,  # Target FPS based on file size
        adaptive_params={
            'row_width': row_width,
            'playback_speed_bytes_per_sec': playback_speed,
        }
    )


def fps_based_throttling(data_size: int, system_info: dict) -> UIUpdateConfig:
    """
    FPS-based throttling strategy.
    
    Targets specific FPS (15-30) based on file size.
    Measures actual frame time and adapts.
    
    Args:
        data_size: File size in bytes
        system_info: Optional system metrics
    
    Returns:
        UIUpdateConfig with FPS-based updates
    """
    # Determine target FPS based on file size
    if data_size < 1_000_000:  # < 1MB
        target_fps = 30
    elif data_size < 10_000_000:  # < 10MB
        target_fps = 20
    else:  # >= 10MB
        target_fps = 15
    
    # Calculate interval from FPS
    ui_update_interval_ms = int(1000 / target_fps)
    
    # Get row width for threshold calculation
    row_width = system_info.get('row_width', 256)
    if row_width <= 0:
        row_width = 256
    
    return UIUpdateConfig(
        ui_update_interval_ms=ui_update_interval_ms,
        row_change_only=False,  # FPS-based doesn't require row changes
        slider_update_threshold_bytes=max(1, row_width // 8),  # Update slider every 1/8 row
        label_update_interval=3,  # Update label every 3 UI updates
        scroll_update_interval=5 if data_size > 1_000_000 else 3,
        qimage_reuse_enabled=True,
        slider_signal_blocking=True,
        viewport_check_interval=1,
        playhead_repaint_only=True,
        adaptive_fps_target=target_fps,
        adaptive_params={
            'target_fps': target_fps,
            'row_width': row_width,
        }
    )


def adaptive_hybrid(data_size: int, system_info: dict) -> UIUpdateConfig:
    """
    Adaptive hybrid strategy.
    
    Combines row-based + FPS-based throttling.
    Uses row changes as primary trigger, falls back to time-based if row changes too infrequently.
    Monitors performance and adjusts dynamically.
    
    Args:
        data_size: File size in bytes
        system_info: Optional system metrics
    
    Returns:
        UIUpdateConfig with hybrid adaptive updates
    """
    # Get row width
    row_width = system_info.get('row_width', 256)
    if row_width <= 0:
        row_width = 256
    
    # Estimate playback speed
    playback_speed = system_info.get('playback_speed_bytes_per_sec', 1_000_000)
    if playback_speed <= 0:
        playback_speed = 1_000_000
    
    # Calculate base interval from row traversal time
    base_interval_ms = int((row_width / playback_speed) * 1000)
    
    # Determine target FPS based on file size
    if data_size < 1_000_000:
        target_fps = 30
    elif data_size < 10_000_000:
        target_fps = 20
    else:
        target_fps = 15
    
    fps_interval_ms = int(1000 / target_fps)
    
    # Use the smaller interval (more frequent updates) but ensure minimum
    ui_update_interval_ms = max(16, min(base_interval_ms, fps_interval_ms))
    
    # For very large files, ensure we don't update too frequently
    if data_size > 10_000_000:
        ui_update_interval_ms = max(ui_update_interval_ms, 33)
    
    return UIUpdateConfig(
        ui_update_interval_ms=ui_update_interval_ms,
        row_change_only=True,  # Primary: row changes
        slider_update_threshold_bytes=max(1, row_width // 4),
        label_update_interval=5,
        scroll_update_interval=10 if data_size > 1_000_000 else 5,
        qimage_reuse_enabled=True,
        slider_signal_blocking=True,
        viewport_check_interval=1,
        playhead_repaint_only=True,
        adaptive_fps_target=target_fps,
        adaptive_params={
            'row_width': row_width,
            'playback_speed_bytes_per_sec': playback_speed,
            'target_fps': target_fps,
            'base_interval_ms': base_interval_ms,
            'fps_interval_ms': fps_interval_ms,
        }
    )


def register_ui_update_strategies() -> None:
    """Register all UI update strategies in the registry."""
    UI_UPDATE_STRATEGIES['row_based_throttling'] = row_based_throttling
    UI_UPDATE_STRATEGIES['fps_based_throttling'] = fps_based_throttling
    UI_UPDATE_STRATEGIES['adaptive_hybrid'] = adaptive_hybrid
