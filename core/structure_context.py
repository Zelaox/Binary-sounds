"""
Structure Context
Structure analysis context with metrics and profile classification.

No hardcodes. No fallbacks. Fail fast.
"""

from dataclasses import dataclass
from typing import Optional

from core.structure_analyzer import StructureMetrics, CachedMetrics


@dataclass
class StructureContext:
    """Structure analysis context."""
    static_metrics: StructureMetrics
    structure_profile: str  # 'radial_dominant', 'angular_dominant', 'mixed', etc.
    dynamic_metrics: Optional[StructureMetrics] = None
    cached_metrics: Optional[CachedMetrics] = None
    dominant_axis: Optional[str] = None  # 'radius', 'theta', 'x', 'y', 'mixed'


def compute_dominant_axis(metrics: StructureMetrics) -> str:
    """
    Determine dominant continuity axis from metrics.
    
    Returns:
        Axis name with highest continuity: 'radius', 'theta', 'x', 'y', or 'mixed'
    """
    continuities = {
        'radius': metrics.radial_continuity,
        'theta': metrics.angular_continuity,
        'x': metrics.x_continuity,
        'y': metrics.y_continuity
    }
    
    # Find axis with highest continuity
    max_continuity = max(continuities.values())
    dominant = [ax for ax, cont in continuities.items() if cont == max_continuity]
    
    if len(dominant) == 1:
        return dominant[0]
    else:
        return 'mixed'


def determine_structure_profile(metrics: StructureMetrics) -> str:
    """
    Classify structure profile for strategy selection.
    
    Returns:
        Profile classification: 'radial_dominant', 'angular_dominant', 'mixed', etc.
    """
    radial_cont = metrics.radial_continuity
    angular_cont = metrics.angular_continuity
    x_cont = metrics.x_continuity
    y_cont = metrics.y_continuity
    
    # Determine if radial or angular is dominant
    if radial_cont > angular_cont + 0.2:
        return 'radial_dominant'
    elif angular_cont > radial_cont + 0.2:
        return 'angular_dominant'
    elif x_cont > 0.7 and y_cont > 0.7:
        return 'cartesian_smooth'
    else:
        return 'mixed'


def create_structure_context(
    static_metrics: StructureMetrics,
    dynamic_metrics: Optional[StructureMetrics] = None
) -> StructureContext:
    """
    Create structure context from metrics.
    
    Args:
        static_metrics: Static structure metrics
        dynamic_metrics: Dynamic structure metrics (optional)
    
    Returns:
        StructureContext with computed dominant axis and profile
    """
    dominant_axis = compute_dominant_axis(static_metrics)
    structure_profile = determine_structure_profile(static_metrics)
    
    return StructureContext(
        static_metrics=static_metrics,
        structure_profile=structure_profile,
        dynamic_metrics=dynamic_metrics,
        dominant_axis=dominant_axis
    )
