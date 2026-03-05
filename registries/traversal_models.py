"""
Traversal Models Registry
Map logical playback position to byte offset for 2D projections.

No hardcodes. No fallbacks. Fail fast.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import math

from core.transform_registry import get_projection_transform


@dataclass
class TraversalModel(ABC):
    """Abstract base class for traversal models."""
    model_id: str
    name: str
    description: str
    required_coordinate_model: str  # 'cartesian', 'polar', 'spiral', 'any'
    required_axes: List[str]  # Which axes this traversal needs
    parameter_schema: Dict[str, dict]
    
    @abstractmethod
    def logical_to_byte_offset(
        self,
        logical_pos: int,
        total_bytes: int,
        coordinates: np.ndarray,  # Pre-computed (x, y) for all bytes, shape (total_bytes, 2)
        params: dict
    ) -> int:
        """
        Map logical playback position to byte offset.
        
        Args:
            logical_pos: Logical position (0 to total_bytes-1)
            total_bytes: Total number of bytes
            coordinates: Pre-computed (x, y) coordinates for all bytes, shape (total_bytes, 2)
            params: Traversal-specific parameters
        
        Returns:
            Byte offset (0 to total_bytes-1)
        """
        pass


class LinearTimeTraversal(TraversalModel):
    """Sequential byte order (i = logical_pos)."""
    
    def __init__(self):
        # Initialize dataclass fields using the generated __init__
        super().__init__(
            model_id='linear_time',
            name='Linear Time',
            description='Sequential byte order (i = logical_pos)',
            required_coordinate_model='any',
            required_axes=[],
            parameter_schema={}
        )
    
    def logical_to_byte_offset(
        self,
        logical_pos: int,
        total_bytes: int,
        coordinates: np.ndarray,
        params: dict
    ) -> int:
        """Sequential: logical_pos = byte_offset."""
        if logical_pos < 0 or logical_pos >= total_bytes:
            raise ValueError(f"logical_pos {logical_pos} out of range [0, {total_bytes-1}]")
        return logical_pos


class RadiusTimeTraversal(TraversalModel):
    """Traverse by increasing radius."""
    
    def __init__(self):
        super().__init__(
            model_id='radius_time',
            name='Radius Time',
            description='Traverse by increasing radius, time-ordered within each radius',
            required_coordinate_model='polar',
            required_axes=['radius'],
            parameter_schema={
                'radius_sort_direction': {
                    'type': 'choice',
                    'choices': ['ascending', 'descending'],
                    'default': 'ascending',
                    'label': 'Radius sort direction'
                }
            }
        )
    
    def logical_to_byte_offset(
        self,
        logical_pos: int,
        total_bytes: int,
        coordinates: np.ndarray,
        params: dict
    ) -> int:
        """Sort bytes by radius, traverse sorted order."""
        if logical_pos < 0 or logical_pos >= total_bytes:
            raise ValueError(f"logical_pos {logical_pos} out of range [0, {total_bytes-1}]")
        
        # Compute radius for all coordinates
        center_x = params.get('center_x', 0.0)
        center_y = params.get('center_y', 0.0)
        dx = coordinates[:, 0] - center_x
        dy = coordinates[:, 1] - center_y
        radius = np.sqrt(dx * dx + dy * dy)
        
        # Sort by radius
        sort_direction = params.get('radius_sort_direction', 'ascending')
        if sort_direction == 'descending':
            sort_indices = np.argsort(-radius)
        else:
            sort_indices = np.argsort(radius)
        
        # Return byte offset at logical position
        if logical_pos < len(sort_indices):
            return int(sort_indices[logical_pos])
        return int(sort_indices[-1])


class ThetaTimeTraversal(TraversalModel):
    """Traverse by increasing angle."""
    
    def __init__(self):
        super().__init__(
            model_id='theta_time',
            name='Theta Time',
            description='Traverse by increasing theta, time-ordered within each theta',
            required_coordinate_model='polar',
            required_axes=['theta'],
            parameter_schema={
                'theta_sort_direction': {
                    'type': 'choice',
                    'choices': ['ascending', 'descending'],
                    'default': 'ascending',
                    'label': 'Theta sort direction'
                },
                'theta_wrap': {
                    'type': 'bool',
                    'default': True,
                    'label': 'Wrap theta to [0, 2π]'
                }
            }
        )
    
    def logical_to_byte_offset(
        self,
        logical_pos: int,
        total_bytes: int,
        coordinates: np.ndarray,
        params: dict
    ) -> int:
        """Sort bytes by theta, traverse sorted order."""
        if logical_pos < 0 or logical_pos >= total_bytes:
            raise ValueError(f"logical_pos {logical_pos} out of range [0, {total_bytes-1}]")
        
        # Compute theta for all coordinates
        center_x = params.get('center_x', 0.0)
        center_y = params.get('center_y', 0.0)
        dx = coordinates[:, 0] - center_x
        dy = coordinates[:, 1] - center_y
        theta = np.arctan2(dy, dx)
        
        # Wrap to [0, 2π] if requested
        if params.get('theta_wrap', True):
            theta = (theta + np.pi) % (2 * np.pi)
        
        # Sort by theta
        sort_direction = params.get('theta_sort_direction', 'ascending')
        if sort_direction == 'descending':
            sort_indices = np.argsort(-theta)
        else:
            sort_indices = np.argsort(theta)
        
        # Return byte offset at logical position
        if logical_pos < len(sort_indices):
            return int(sort_indices[logical_pos])
        return int(sort_indices[-1])


class SpiralTimeTraversal(TraversalModel):
    """Spiral traversal (radius + theta combined)."""
    
    def __init__(self):
        super().__init__(
            model_id='spiral_time',
            name='Spiral Time',
            description='Spiral traversal: radius increases, theta sweeps continuously',
            required_coordinate_model='polar',
            required_axes=['radius', 'theta'],
            parameter_schema={
                'radius_weight': {
                    'type': 'float',
                    'default': 1.0,
                    'min': 0.0,
                    'max': 10.0,
                    'label': 'Radius weight'
                },
                'theta_weight': {
                    'type': 'float',
                    'default': 0.1,
                    'min': 0.0,
                    'max': 10.0,
                    'label': 'Theta weight'
                },
                'spiral_direction': {
                    'type': 'choice',
                    'choices': ['inward', 'outward'],
                    'default': 'outward',
                    'label': 'Spiral direction'
                }
            }
        )
    
    def logical_to_byte_offset(
        self,
        logical_pos: int,
        total_bytes: int,
        coordinates: np.ndarray,
        params: dict
    ) -> int:
        """Sort by (radius_weight * radius + theta_weight * theta_norm)."""
        if logical_pos < 0 or logical_pos >= total_bytes:
            raise ValueError(f"logical_pos {logical_pos} out of range [0, {total_bytes-1}]")
        
        # Compute radius and theta
        center_x = params.get('center_x', 0.0)
        center_y = params.get('center_y', 0.0)
        dx = coordinates[:, 0] - center_x
        dy = coordinates[:, 1] - center_y
        radius = np.sqrt(dx * dx + dy * dy)
        theta = np.arctan2(dy, dx)
        theta_norm = (theta + np.pi) / (2 * np.pi)  # Normalize to [0, 1]
        
        # Compute spiral key
        radius_weight = params.get('radius_weight', 1.0)
        theta_weight = params.get('theta_weight', 0.1)
        spiral_key = radius_weight * radius + theta_weight * theta_norm
        
        # Sort by spiral key
        sort_direction = params.get('spiral_direction', 'outward')
        if sort_direction == 'inward':
            sort_indices = np.argsort(-spiral_key)
        else:
            sort_indices = np.argsort(spiral_key)
        
        # Return byte offset at logical position
        if logical_pos < len(sort_indices):
            return int(sort_indices[logical_pos])
        return int(sort_indices[-1])


class GridScanTraversal(TraversalModel):
    """Raster scan (row by row, left to right)."""
    
    def __init__(self):
        super().__init__(
            model_id='grid_scan',
            name='Grid Scan',
            description='Raster scan: row by row, left to right, top to bottom',
            required_coordinate_model='cartesian',
            required_axes=['x', 'y'],
            parameter_schema={
                'scan_direction': {
                    'type': 'choice',
                    'choices': ['horizontal', 'vertical'],
                    'default': 'horizontal',
                    'label': 'Scan direction'
                }
            }
        )
    
    def logical_to_byte_offset(
        self,
        logical_pos: int,
        total_bytes: int,
        coordinates: np.ndarray,
        params: dict
    ) -> int:
        """Sort by (y, x) for horizontal scan, (x, y) for vertical."""
        if logical_pos < 0 or logical_pos >= total_bytes:
            raise ValueError(f"logical_pos {logical_pos} out of range [0, {total_bytes-1}]")
        
        scan_direction = params.get('scan_direction', 'horizontal')
        
        if scan_direction == 'vertical':
            # Sort by (x, y) - column by column
            sort_key = coordinates[:, 0] * 1e10 + coordinates[:, 1]
        else:
            # Sort by (y, x) - row by row
            sort_key = coordinates[:, 1] * 1e10 + coordinates[:, 0]
        
        sort_indices = np.argsort(sort_key)
        
        # Return byte offset at logical position
        if logical_pos < len(sort_indices):
            return int(sort_indices[logical_pos])
        return int(sort_indices[-1])


class CircularSweepTraversal(TraversalModel):
    """Circular sweep (constant radius, varying theta)."""
    
    def __init__(self):
        super().__init__(
            model_id='circular_sweep',
            name='Circular Sweep',
            description='Circular sweep: constant radius bins, varying theta within each bin',
            required_coordinate_model='polar',
            required_axes=['radius', 'theta'],
            parameter_schema={
                'radius_bin_size': {
                    'type': 'float',
                    'default': 10.0,
                    'min': 0.1,
                    'max': 1000.0,
                    'label': 'Radius bin size'
                },
                'sweep_direction': {
                    'type': 'choice',
                    'choices': ['clockwise', 'counterclockwise'],
                    'default': 'counterclockwise',
                    'label': 'Sweep direction'
                }
            }
        )
    
    def logical_to_byte_offset(
        self,
        logical_pos: int,
        total_bytes: int,
        coordinates: np.ndarray,
        params: dict
    ) -> int:
        """Group by radius bins, traverse theta within each bin."""
        if logical_pos < 0 or logical_pos >= total_bytes:
            raise ValueError(f"logical_pos {logical_pos} out of range [0, {total_bytes-1}]")
        
        # Compute radius and theta
        center_x = params.get('center_x', 0.0)
        center_y = params.get('center_y', 0.0)
        dx = coordinates[:, 0] - center_x
        dy = coordinates[:, 1] - center_y
        radius = np.sqrt(dx * dx + dy * dy)
        theta = np.arctan2(dy, dx)
        theta = (theta + np.pi) % (2 * np.pi)  # Normalize to [0, 2π]
        
        # Group by radius bins
        radius_bin_size = params.get('radius_bin_size', 10.0)
        radius_bins = (radius / radius_bin_size).astype(np.int32)
        
        # Sort by (radius_bin, theta)
        sweep_direction = params.get('sweep_direction', 'counterclockwise')
        if sweep_direction == 'clockwise':
            sort_key = radius_bins * 1e10 - theta  # Negative theta for clockwise
        else:
            sort_key = radius_bins * 1e10 + theta
        
        sort_indices = np.argsort(sort_key)
        
        # Return byte offset at logical position
        if logical_pos < len(sort_indices):
            return int(sort_indices[logical_pos])
        return int(sort_indices[-1])


"""Traversal Models Registry
Map logical playback position to byte offset for 2D projections.

No hardcodes. No fallbacks. Fail fast.

Traversal models are fully registry-driven:
- Each model declares required_coordinate_model and required_axes.
- Each model has an explicit parameter_schema (even if empty).
- Registry validation ensures uniqueness and schema consistency.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Any
import numpy as np
import math

from core.transform_registry import get_projection_transform

# Registry: model_id -> TraversalModel instance
TRAVERSAL_MODELS: Dict[str, TraversalModel] = {}

# Registry: traversal cache configuration (window size etc.)
# window_multiplier is used with audio chunk_size: window_size = chunk_size * window_multiplier
# NOTE: window_size is clamped to [min_window_bytes, max_window_bytes] from streaming config
# For heavy projections (pulse_mandala + circular_sweep), use smaller multipliers (4-16)
# to prevent 786 KB windows that cause CPU spikes.
TRAVERSAL_CACHE_CONFIG: Dict[str, Dict[str, Any]] = {
    # Linear / sequential-style traversal – window = 1 * chunk_size is enough
    "linear_time": {"window_multiplier": 1},
    # Polar / radial traversals: reduced multipliers to prevent large windows
    # These will be clamped to max_window_bytes (256 KB) anyway, but smaller multipliers
    # reduce initial window size for better performance
    "radius_time": {"window_multiplier": 8},
    "theta_time": {"window_multiplier": 8},
    "spiral_time": {"window_multiplier": 8},
    # Grid scan can work with a smaller window
    "grid_scan": {"window_multiplier": 4},
    # Circular sweep: reduced from 64 to 8 to prevent 786 KB windows
    # With chunk_size=12288, multiplier=8 gives ~98 KB, which is within [64 KB, 256 KB] clamp
    "circular_sweep": {"window_multiplier": 8},
}


def get_cache_window_multiplier(model_id: str) -> int:
    """
    Get cache window multiplier for traversal model.

    window_size = chunk_size * window_multiplier

    Fail fast if configuration is missing or invalid – no silent fallbacks.
    """
    if model_id not in TRAVERSAL_CACHE_CONFIG:
        raise KeyError(
            f"Traversal cache config for model '{model_id}' not found. "
            f"Available: {list(TRAVERSAL_CACHE_CONFIG.keys())}"
        )
    cfg = TRAVERSAL_CACHE_CONFIG[model_id]
    if "window_multiplier" not in cfg:
        raise RuntimeError(
            f"Traversal cache config for model '{model_id}' is missing 'window_multiplier'"
        )
    mult = cfg["window_multiplier"]
    if not isinstance(mult, int) or mult <= 0:
        raise ValueError(
            f"Traversal cache config for model '{model_id}' has invalid "
            f"window_multiplier={mult!r} (must be positive int)"
        )
    return mult


def register_traversal_model(model: TraversalModel) -> None:
    """Register a traversal model."""
    if not isinstance(model, TraversalModel):
        raise TypeError(f"model must be TraversalModel, got {type(model)}")
    if not model.model_id:
        raise ValueError("model_id must be non-empty")
    if model.model_id in TRAVERSAL_MODELS:
        raise RuntimeError(f"Traversal model '{model.model_id}' registered twice")
    TRAVERSAL_MODELS[model.model_id] = model


def get_traversal_model(model_id: str) -> TraversalModel:
    """Get traversal model by ID. Fail fast if not found."""
    if model_id not in TRAVERSAL_MODELS:
        raise KeyError(
            f"Traversal model '{model_id}' not found. "
            f"Available: {list(TRAVERSAL_MODELS.keys())}"
        )
    return TRAVERSAL_MODELS[model_id]


def validate_traversal_models() -> None:
    """
    Validate traversal model registry and parameter schemas.

    Checks:
    - Registry is non-empty.
    - model_id values are unique.
    - Each model declares required_coordinate_model and required_axes.
    - parameter_schema entries with min/max constraints have defaults within range.
    """
    if not TRAVERSAL_MODELS:
        raise RuntimeError("TRAVERSAL_MODELS registry is empty")

    for model_id, model in TRAVERSAL_MODELS.items():
        if not model.model_id:
            raise RuntimeError("Traversal model with empty model_id found")
        if model.required_coordinate_model not in ('cartesian', 'polar', 'spiral', 'any'):
            raise RuntimeError(
                f"Traversal model '{model_id}' has invalid required_coordinate_model="
                f"{model.required_coordinate_model!r}"
            )

        if model.parameter_schema is None:
            raise RuntimeError(
                f"Traversal model '{model_id}' has parameter_schema=None; "
                "use an empty dict if no params are needed."
            )

        if not isinstance(model.parameter_schema, dict):
            raise RuntimeError(
                f"Traversal model '{model_id}' parameter_schema must be dict, "
                f"got {type(model.parameter_schema).__name__}"
            )

        for name, meta in model.parameter_schema.items():
            if not isinstance(meta, dict):
                raise RuntimeError(
                    f"Traversal model '{model_id}' parameter '{name}' metadata must be dict, "
                    f"got {type(meta).__name__}"
                )

            has_default = 'default' in meta
            has_min = 'min' in meta
            has_max = 'max' in meta

            # Optional parameters with constraints MUST have defaults and the
            # default must respect the constraints.
            if not meta.get('required', False) and (has_min or has_max):
                if not has_default:
                    raise RuntimeError(
                        f"Traversal model '{model_id}' optional parameter '{name}' "
                        f"has min/max constraints but no default."
                    )
                default_val = meta['default']
                if has_min and default_val < meta['min']:
                    raise RuntimeError(
                        f"Traversal model '{model_id}' parameter '{name}' default "
                        f"{default_val} is below min {meta['min']}"
                    )
                if has_max and default_val > meta['max']:
                    raise RuntimeError(
                        f"Traversal model '{model_id}' parameter '{name}' default "
                        f"{default_val} is above max {meta['max']}"
                    )


def get_compatible_traversals(
    projection_type: str,
    coordinate_model: str,
    continuity_axes: List[str]
) -> List[str]:
    """
    Return list of traversal model IDs compatible with projection.
    
    Args:
        projection_type: Projection type ID
        coordinate_model: Coordinate model from projection
        continuity_axes: Continuity axes from projection
    
    Returns:
        List of compatible traversal model IDs
    """
    compatible = []
    
    for model_id, model in TRAVERSAL_MODELS.items():
        # Check coordinate model compatibility
        if model.required_coordinate_model != 'any':
            if model.required_coordinate_model != coordinate_model:
                continue
        
        # Check axes compatibility
        required_axes = model.required_axes
        if required_axes and not all(ax in continuity_axes for ax in required_axes):
            continue
        
        compatible.append(model_id)
    
    return compatible


def register_builtin_traversal_models() -> None:
    """Register all built-in traversal models."""
    register_traversal_model(LinearTimeTraversal())
    register_traversal_model(RadiusTimeTraversal())
    register_traversal_model(ThetaTimeTraversal())
    register_traversal_model(SpiralTimeTraversal())
    register_traversal_model(GridScanTraversal())
    register_traversal_model(CircularSweepTraversal())
