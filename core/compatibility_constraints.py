"""
Compatibility Constraints
Prevent registry explosion by validating combinations.

Without constraints: projection × strategy × transform × spectral = thousands of invalid combinations.
With constraints: only valid combinations are allowed.

No hardcodes. No fallbacks. Fail fast.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

from core.transform_registry import get_projection_transform


@dataclass
class CompatibilityConstraint:
    """A compatibility constraint rule."""
    constraint_id: str
    description: str
    required_metrics: List[str]  # ['entropy_local', 'curvature', etc.]
    required_projection_axes: List[str]  # ['radius', 'theta', etc.]
    required_strategy_modes: List[str]  # ['radius_time', 'spiral_time', etc.]
    incompatible_modes: List[str]  # Modes that cannot be combined


# Registry: constraint_id -> CompatibilityConstraint
COMPATIBILITY_CONSTRAINTS: Dict[str, CompatibilityConstraint] = {}


def register_constraint(constraint: CompatibilityConstraint) -> None:
    """Register a compatibility constraint."""
    if not isinstance(constraint, CompatibilityConstraint):
        raise TypeError(f"constraint must be CompatibilityConstraint, got {type(constraint)}")
    if not constraint.constraint_id:
        raise ValueError("constraint_id must be non-empty")
    COMPATIBILITY_CONSTRAINTS[constraint.constraint_id] = constraint


def validate_compatibility(
    projection_type: str,
    strategy_id: Optional[str],
    audio_transform_id: str,
    generator_mode: Optional[str],
    structure_context: Optional[object] = None  # StructureContext when available
) -> Tuple[bool, List[str]]:
    """
    Validate that projection + strategy + transform + mode are compatible.
    
    Args:
        projection_type: Projection type ID
        strategy_id: Strategy ID (optional)
        audio_transform_id: Audio transform ID
        generator_mode: Generator mode (e.g., 'spectral', 'oscillator')
        structure_context: Structure analysis context (optional)
    
    Returns:
        (is_valid, list_of_errors)
    """
    errors = []
    
    # Check spectral mode requires entropy
    if generator_mode == 'spectral':
        if structure_context is None:
            errors.append("spectral mode requires structure_context with entropy_local metric")
        else:
            # Check if entropy_local is available in structure context
            if not hasattr(structure_context, 'static_metrics'):
                errors.append("spectral mode requires structure_context.static_metrics")
            elif not hasattr(structure_context.static_metrics, 'entropy_density'):
                errors.append("spectral mode requires entropy_density metric in structure_context")
    
    # Check strategy compatibility with projection
    if strategy_id:
        # Import here to avoid circular dependency
        from registries.projection_strategies import PROJECTION_STRATEGIES
        
        strategy = PROJECTION_STRATEGIES.get(strategy_id)
        if strategy:
            try:
                projection = get_projection_transform(projection_type)
                required_axes = strategy.required_axes
                projection_axes = projection.get_continuity_axes()
                missing_axes = [ax for ax in required_axes if ax not in projection_axes]
                if missing_axes:
                    errors.append(
                        f"strategy '{strategy_id}' requires axes {missing_axes} "
                        f"not in projection '{projection_type}' (has {projection_axes})"
                    )
            except KeyError:
                errors.append(f"projection '{projection_type}' not found")
        else:
            errors.append(f"strategy '{strategy_id}' not found")
    
    # Check all registered constraints
    for constraint in COMPATIBILITY_CONSTRAINTS.values():
        # Check required metrics
        if constraint.required_metrics:
            if structure_context is None:
                errors.append(
                    f"constraint '{constraint.constraint_id}' requires structure_context "
                    f"with metrics: {constraint.required_metrics}"
                )
            else:
                if not hasattr(structure_context, 'static_metrics'):
                    errors.append(
                        f"constraint '{constraint.constraint_id}' requires structure_context.static_metrics"
                    )
                else:
                    missing_metrics = []
                    for metric in constraint.required_metrics:
                        if not hasattr(structure_context.static_metrics, metric):
                            missing_metrics.append(metric)
                    if missing_metrics:
                        errors.append(
                            f"constraint '{constraint.constraint_id}' requires metrics: {missing_metrics}"
                        )
        
        # Check required projection axes
        if constraint.required_projection_axes:
            try:
                projection = get_projection_transform(projection_type)
                projection_axes = projection.get_continuity_axes()
                missing_axes = [
                    ax for ax in constraint.required_projection_axes
                    if ax not in projection_axes
                ]
                if missing_axes:
                    errors.append(
                        f"constraint '{constraint.constraint_id}' requires projection axes: {missing_axes} "
                        f"but projection '{projection_type}' has: {projection_axes}"
                    )
            except KeyError:
                errors.append(f"projection '{projection_type}' not found")
        
        # Check required strategy modes
        if constraint.required_strategy_modes and strategy_id:
            if strategy_id not in constraint.required_strategy_modes:
                errors.append(
                    f"constraint '{constraint.constraint_id}' requires strategy modes: "
                    f"{constraint.required_strategy_modes}, got '{strategy_id}'"
                )
        
        # Check incompatible modes
        if constraint.incompatible_modes:
            if generator_mode in constraint.incompatible_modes:
                errors.append(
                    f"constraint '{constraint.constraint_id}' forbids generator_mode: '{generator_mode}'"
                )
    
    return len(errors) == 0, errors
