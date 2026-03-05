"""
Projection Strategies Registry
Strategy selector for dynamic projection traversal.

No hardcodes. No fallbacks. Fail fast.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

from core.structure_context import StructureContext
from core.transform_registry import get_projection_transform


@dataclass
class ProjectionStrategy:
    """A projection strategy."""
    strategy_id: str
    name: str
    description: str
    required_axes: List[str]  # Which continuity axes this strategy needs
    traversal_mode: str  # 'radius_time', 'circular', 'horizontal', 'spiral_sweep', etc.
    parameter_schema: Dict[str, dict]  # Strategy-specific parameters


# Registry: strategy_id -> ProjectionStrategy
PROJECTION_STRATEGIES: Dict[str, ProjectionStrategy] = {}


def register_strategy(strategy: ProjectionStrategy) -> None:
    """Register a projection strategy."""
    if not isinstance(strategy, ProjectionStrategy):
        raise TypeError(f"strategy must be ProjectionStrategy, got {type(strategy)}")
    if not strategy.strategy_id:
        raise ValueError("strategy_id must be non-empty")
    PROJECTION_STRATEGIES[strategy.strategy_id] = strategy


def get_strategy(strategy_id: str) -> ProjectionStrategy:
    """Get strategy by ID. Fail fast if not found."""
    if strategy_id not in PROJECTION_STRATEGIES:
        raise KeyError(
            f"Strategy '{strategy_id}' not found. "
            f"Available: {list(PROJECTION_STRATEGIES.keys())}"
        )
    return PROJECTION_STRATEGIES[strategy_id]


def get_compatible_strategies(
    projection_type: str,
    structure_context: Optional[StructureContext] = None
) -> List[str]:
    """
    Return list of strategy IDs compatible with projection and structure.
    
    Args:
        projection_type: Projection type ID
        structure_context: Structure analysis context (optional)
    
    Returns:
        List of compatible strategy IDs
    """
    try:
        projection = get_projection_transform(projection_type)
        projection_axes = projection.get_continuity_axes()
    except KeyError:
        return []
    
    compatible = []
    
    for strategy_id, strategy in PROJECTION_STRATEGIES.items():
        # Check if strategy's required axes are in projection
        required_axes = strategy.required_axes
        if all(ax in projection_axes for ax in required_axes):
            # Check structure compatibility if context provided
            if structure_context is not None:
                # Check if dominant axis matches (if strategy requires specific axis)
                if strategy.required_axes and structure_context.dominant_axis:
                    if structure_context.dominant_axis in strategy.required_axes:
                        compatible.append(strategy_id)
                    elif structure_context.dominant_axis == 'mixed':
                        compatible.append(strategy_id)
                else:
                    compatible.append(strategy_id)
            else:
                compatible.append(strategy_id)
    
    return compatible


def register_builtin_strategies() -> None:
    """Register all built-in projection strategies."""
    
    # Sequential strategy (works with any projection)
    register_strategy(ProjectionStrategy(
        strategy_id='sequential',
        name='Sequential',
        description='Linear sequential traversal (byte index = logical position)',
        required_axes=[],
        traversal_mode='sequential',
        parameter_schema={}
    ))
    
    # Radius-time strategy (requires radius axis)
    register_strategy(ProjectionStrategy(
        strategy_id='radius_time',
        name='Radius-Time',
        description='Traverse by increasing radius, time-ordered within each radius',
        required_axes=['radius'],
        traversal_mode='radius_time',
        parameter_schema={}
    ))
    
    # Theta-time strategy (requires theta axis)
    register_strategy(ProjectionStrategy(
        strategy_id='theta_time',
        name='Theta-Time',
        description='Traverse by increasing theta, time-ordered within each theta',
        required_axes=['theta'],
        traversal_mode='theta_time',
        parameter_schema={}
    ))
    
    # Spiral-time strategy (requires radius and theta)
    register_strategy(ProjectionStrategy(
        strategy_id='spiral_time',
        name='Spiral-Time',
        description='Spiral traversal: radius increases, theta sweeps continuously',
        required_axes=['radius', 'theta'],
        traversal_mode='spiral_time',
        parameter_schema={}
    ))
    
    # Grid-scan strategy (requires x and y)
    register_strategy(ProjectionStrategy(
        strategy_id='grid_scan',
        name='Grid Scan',
        description='Grid traversal: row by row, left to right, top to bottom',
        required_axes=['x', 'y'],
        traversal_mode='grid_scan',
        parameter_schema={}
    ))
