"""
Safety configuration for projection rendering.
No hardcodes. No fallbacks. All limits explicit.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProjectionSafetyConfig:
    """
    Projection safety configuration.
    
    Defines explicit limits and scaling policies for projection rendering.
    No defaults: all values must be provided explicitly.
    """
    max_scaled_width: int      # Maximum scaled width in pixels (>= 1)
    max_scaled_height: int     # Maximum scaled height in pixels (>= 1)
    max_total_pixels: int      # Maximum total pixels (width * height * channels) (>= 1)
    policy: str                # Scaling policy: 'strict' or 'auto_fit_height'
    policy_params: dict        # Policy-specific parameters (no defaults)
