"""
View-level configuration for the Binary Image Projection Viewer.

This is purely UI/visual – it does not affect the core data→RGB projection.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProjectionViewConfig:
    """
    Projection view configuration.

    No defaults: all values must be provided explicitly by the caller.
    """

    pixel_scale_x: int  # Horizontal pixel scale (>= 1)
    pixel_scale_y: int  # Vertical pixel scale (>= 1)

