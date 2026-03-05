"""
Built-in Compatibility Constraints
Register constraints to prevent invalid combinations.

No hardcodes. No fallbacks. Fail fast.
"""

from core.compatibility_constraints import (
    CompatibilityConstraint,
    register_constraint
)


def register_builtin_constraints() -> None:
    """Register all built-in compatibility constraints."""
    
    # Spectral mode requires entropy
    register_constraint(CompatibilityConstraint(
        constraint_id='spectral_requires_entropy',
        description='Spectral generator mode requires entropy_local metric',
        required_metrics=['entropy_density'],
        required_projection_axes=[],
        required_strategy_modes=[],
        incompatible_modes=[]
    ))
    
    # Add more constraints as needed
    # Example: certain strategies require specific projection types
    # Example: certain transforms require specific metrics
