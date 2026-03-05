"""
UI Update Engine
Registry-driven UI update strategy configuration.
No hardcodes. No fallbacks. Fail fast.
"""

from dataclasses import dataclass
from typing import Callable, Dict


@dataclass(frozen=True)
class UIUpdateConfig:
    """
    Configuration for UI update throttling and optimization.
    
    All values are computed by strategy functions - no defaults.
    """
    ui_update_interval_ms: int           # Throttled UI timer interval (dynamic)
    row_change_only: bool                 # Only update when row changes
    slider_update_threshold_bytes: int    # Update slider only if change >= threshold
    label_update_interval: int            # Update label every N UI updates
    scroll_update_interval: int            # Scroll every N UI updates
    qimage_reuse_enabled: bool            # Reuse QImage if visible region unchanged
    slider_signal_blocking: bool          # Block signals during programmatic slider updates
    viewport_check_interval: int           # Check viewport visibility every N updates
    playhead_repaint_only: bool            # Only repaint playhead line, not full region
    adaptive_fps_target: int              # Target FPS for UI updates (15-30)
    adaptive_params: dict                  # Strategy-specific parameters


# Registry - must be populated before use
UI_UPDATE_STRATEGIES: Dict[str, Callable[[int, dict], UIUpdateConfig]] = {}


def validate_ui_update_strategies() -> None:
    """Fail fast if registry is empty."""
    if not UI_UPDATE_STRATEGIES:
        raise RuntimeError(
            "UI_UPDATE_STRATEGIES registry is empty. "
            "Register UI update strategies before use."
        )
