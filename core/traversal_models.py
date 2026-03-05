"""
Traversal Models
Map logical playback position to byte offset for 2D projections.
Critical for audio coherence - wrong traversal = incoherent audio.

No hardcodes. No fallbacks. Fail fast.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np
import math

from core.projection_transforms import ProjectionTransform


@dataclass
class TraversalModel(ABC):
    """Abstract base class for traversal models."""
    model_id: str
    name: str
    description: str
    coordinate_model: str  # 'cartesian', 'polar', 'spiral', 'hybrid'
    required_axes: List[str]  # Which axes this traversal uses
    
    @abstractmethod
    def logical_to_byte_offset(
        self,
        logical_pos: int,
        total_bytes: int,
        projection_params: dict,
        structure_context: Optional[object] = None  # StructureContext when available
    ) -> int:
        """
        Map logical playback position to byte offset.
        
        Args:
            logical_pos: Logical position (0 to total_bytes-1)
            total_bytes: Total number of bytes
            projection_params: Projection parameters
            structure_context: Structure analysis context (optional)
        
        Returns:
            Byte offset in file
        """
        pass


class SequentialTraversal(TraversalModel):
    """Sequential traversal: byte index = logical position (linear)."""
    
    def __init__(self):
        super().__init__(
            model_id='sequential',
            name='Sequential',
            description='Linear traversal: byte index equals logical position',
            coordinate_model='cartesian',
            required_axes=[]
        )
    
    def logical_to_byte_offset(
        self,
        logical_pos: int,
        total_bytes: int,
        projection_params: dict,
        structure_context: Optional[object] = None
    ) -> int:
        """Sequential: logical_pos = byte_offset."""
        if logical_pos < 0 or logical_pos >= total_bytes:
            raise ValueError(f"logical_pos {logical_pos} out of range [0, {total_bytes-1}]")
        return logical_pos


class RadiusTimeTraversal(TraversalModel):
    """Traverse by increasing radius, time-ordered within each radius."""
    
    def __init__(self):
        super().__init__(
            model_id='radius_time',
            name='Radius-Time',
            description='Sort by radius (ascending), then by original index within same radius',
            coordinate_model='polar',
            required_axes=['radius']
        )
    
    def logical_to_byte_offset(
        self,
        logical_pos: int,
        total_bytes: int,
        projection_params: dict,
        structure_context: Optional[object] = None
    ) -> int:
        """
        Requires precomputed radius map (cacheable).
        For now, returns logical_pos as fallback - should use cached traversal order.
        """
        # This should use TraversalCache in practice
        # For now, fail fast if cache not provided
        raise NotImplementedError(
            "RadiusTimeTraversal requires precomputed traversal cache. "
            "Use build_traversal_cache() first."
        )


class ThetaTimeTraversal(TraversalModel):
    """Traverse by increasing theta, time-ordered within each theta."""
    
    def __init__(self):
        super().__init__(
            model_id='theta_time',
            name='Theta-Time',
            description='Sort by theta (ascending), then by original index within same theta',
            coordinate_model='polar',
            required_axes=['theta']
        )
    
    def logical_to_byte_offset(
        self,
        logical_pos: int,
        total_bytes: int,
        projection_params: dict,
        structure_context: Optional[object] = None
    ) -> int:
        """
        Requires precomputed theta map (cacheable).
        For now, returns logical_pos as fallback - should use cached traversal order.
        """
        raise NotImplementedError(
            "ThetaTimeTraversal requires precomputed traversal cache. "
            "Use build_traversal_cache() first."
        )


class SpiralTimeTraversal(TraversalModel):
    """Traverse in spiral pattern: radius increases, theta sweeps."""
    
    def __init__(self):
        super().__init__(
            model_id='spiral_time',
            name='Spiral-Time',
            description='Spiral traversal: radius increases, theta sweeps continuously',
            coordinate_model='spiral',
            required_axes=['radius', 'theta']
        )
    
    def logical_to_byte_offset(
        self,
        logical_pos: int,
        total_bytes: int,
        projection_params: dict,
        structure_context: Optional[object] = None
    ) -> int:
        """
        Requires spatial indexing (cacheable).
        Maps logical_pos to (radius_bin, theta_bin) and finds closest byte.
        """
        raise NotImplementedError(
            "SpiralTimeTraversal requires precomputed traversal cache. "
            "Use build_traversal_cache() first."
        )


class GridScanTraversal(TraversalModel):
    """Traverse in grid pattern: row by row, column by column."""
    
    def __init__(self):
        super().__init__(
            model_id='grid_scan',
            name='Grid Scan',
            description='Grid traversal: row by row, left to right, top to bottom',
            coordinate_model='cartesian',
            required_axes=['x', 'y']
        )
    
    def logical_to_byte_offset(
        self,
        logical_pos: int,
        total_bytes: int,
        projection_params: dict,
        structure_context: Optional[object] = None
    ) -> int:
        """
        Requires spatial grid indexing (cacheable).
        Maps logical_pos to (row, col) and finds closest byte.
        """
        raise NotImplementedError(
            "GridScanTraversal requires precomputed traversal cache. "
            "Use build_traversal_cache() first."
        )


# Registry: model_id -> TraversalModel instance
TRAVERSAL_MODELS: Dict[str, TraversalModel] = {}


def register_traversal_model(model: TraversalModel) -> None:
    """Register a traversal model."""
    if not isinstance(model, TraversalModel):
        raise TypeError(f"model must be TraversalModel, got {type(model)}")
    if not model.model_id:
        raise ValueError("model_id must be non-empty")
    TRAVERSAL_MODELS[model.model_id] = model


def get_traversal_model(model_id: str) -> TraversalModel:
    """Get traversal model by ID. Fail fast if not found."""
    if model_id not in TRAVERSAL_MODELS:
        raise KeyError(
            f"Traversal model '{model_id}' not found. "
            f"Available: {list(TRAVERSAL_MODELS.keys())}"
        )
    return TRAVERSAL_MODELS[model_id]


def register_builtin_traversal_models() -> None:
    """Register all built-in traversal models."""
    register_traversal_model(SequentialTraversal())
    register_traversal_model(RadiusTimeTraversal())
    register_traversal_model(ThetaTimeTraversal())
    register_traversal_model(SpiralTimeTraversal())
    register_traversal_model(GridScanTraversal())
