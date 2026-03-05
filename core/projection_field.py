"""
Projection Energy Field
Energy field computed from projection coordinates.

Critical component: enables audio to follow image structure.

No hardcodes. No fallbacks. Fail fast.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np
import math

from core.file_data_manager import FileDataManager
from core.projection_transforms import ProjectionTransform


class ProjectionField(ABC):
    """Abstract base class for energy fields."""
    
    @abstractmethod
    def field_energy(self, x: float, y: float) -> float:
        """
        Compute energy at point (x, y).
        
        Energy represents the "intensity" or "density" of the projection
        at this spatial location. Higher energy = more audio amplitude/frequency.
        
        Returns:
            Energy value in [0, 1] range
        """
        pass
    
    @abstractmethod
    def field_gradient(self, x: float, y: float) -> Tuple[float, float]:
        """
        Compute gradient (rate of change) at point (x, y).
        
        Returns:
            (grad_x, grad_y) - gradient vector
        """
        pass
    
    @abstractmethod
    def field_density(self, x: float, y: float) -> float:
        """
        Compute density (concentration of bytes) at point (x, y).
        
        Density represents how many bytes map to this spatial region.
        
        Returns:
            Density value (normalized to [0, 1])
        """
        pass


class CoordinateBasedField(ProjectionField):
    """Field computed from coordinate distribution."""
    
    def __init__(
        self,
        coordinates: np.ndarray,  # Shape (n_bytes, 2) - all (x, y) coordinates
        bounds: Tuple[float, float, float, float],  # (min_x, min_y, max_x, max_y)
        grid_resolution: int = 256  # Grid resolution (from registry, no hardcode)
    ):
        if coordinates.shape[1] != 2:
            raise ValueError(f"coordinates must have shape (n, 2), got {coordinates.shape}")
        if grid_resolution <= 0:
            raise ValueError(f"grid_resolution must be > 0, got {grid_resolution}")
        
        self.coordinates = coordinates
        self.bounds = bounds
        self.grid_resolution = grid_resolution
        
        min_x, min_y, max_x, max_y = bounds
        if max_x <= min_x or max_y <= min_y:
            raise ValueError(f"Invalid bounds: {bounds}")
        
        # Build spatial grid for fast lookup
        self._build_spatial_grid()
    
    def _build_spatial_grid(self):
        """Build 2D grid for O(1) spatial queries."""
        min_x, min_y, max_x, max_y = self.bounds
        width = max_x - min_x
        height = max_y - min_y
        
        # Create density grid: density[i, j] = count of bytes in cell
        self.density_grid = np.zeros((self.grid_resolution, self.grid_resolution), dtype=np.float32)
        
        # Map coordinates to grid cells
        for x, y in self.coordinates:
            # Map (x, y) to grid cell (i, j)
            i = int((x - min_x) / width * self.grid_resolution)
            j = int((y - min_y) / height * self.grid_resolution)
            # Clamp to valid range
            i = max(0, min(self.grid_resolution - 1, i))
            j = max(0, min(self.grid_resolution - 1, j))
            self.density_grid[j, i] += 1.0  # Note: j is row, i is column
        
        # Normalize density to [0, 1]
        max_density = np.max(self.density_grid)
        if max_density > 0:
            self.density_grid = self.density_grid / max_density
        
        # Precompute gradient using finite differences
        self._compute_gradient_grid()
    
    def _compute_gradient_grid(self):
        """Compute gradient grid using finite differences."""
        # Gradient in x direction: grad_x[i, j] = density[i, j+1] - density[i, j-1]
        # Gradient in y direction: grad_y[i, j] = density[i+1, j] - density[i-1, j]
        grad_x = np.zeros_like(self.density_grid)
        grad_y = np.zeros_like(self.density_grid)
        
        # Central differences for interior points
        grad_x[:, 1:-1] = (self.density_grid[:, 2:] - self.density_grid[:, :-2]) / 2.0
        grad_y[1:-1, :] = (self.density_grid[2:, :] - self.density_grid[:-2, :]) / 2.0
        
        # Forward/backward differences for boundaries
        grad_x[:, 0] = self.density_grid[:, 1] - self.density_grid[:, 0]
        grad_x[:, -1] = self.density_grid[:, -1] - self.density_grid[:, -2]
        grad_y[0, :] = self.density_grid[1, :] - self.density_grid[0, :]
        grad_y[-1, :] = self.density_grid[-1, :] - self.density_grid[-2, :]
        
        self.grad_x_grid = grad_x
        self.grad_y_grid = grad_y
    
    def _map_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Map (x, y) coordinate to grid cell (i, j)."""
        min_x, min_y, max_x, max_y = self.bounds
        width = max_x - min_x
        height = max_y - min_y
        
        if width <= 0 or height <= 0:
            return 0, 0
        
        i = int((x - min_x) / width * self.grid_resolution)
        j = int((y - min_y) / height * self.grid_resolution)
        
        # Clamp to valid range
        i = max(0, min(self.grid_resolution - 1, i))
        j = max(0, min(self.grid_resolution - 1, j))
        
        return i, j
    
    def field_energy(self, x: float, y: float) -> float:
        """Energy = density at (x, y) normalized to [0, 1]"""
        i, j = self._map_to_grid(x, y)
        return float(self.density_grid[j, i])
    
    def field_gradient(self, x: float, y: float) -> Tuple[float, float]:
        """Gradient = spatial derivative of density"""
        i, j = self._map_to_grid(x, y)
        grad_x = float(self.grad_x_grid[j, i])
        grad_y = float(self.grad_y_grid[j, i])
        return (grad_x, grad_y)
    
    def field_density(self, x: float, y: float) -> float:
        """Density = raw count of bytes in neighborhood (normalized)"""
        # Same as energy for now (could use larger neighborhood)
        return self.field_energy(x, y)


def build_projection_field(
    file_manager: FileDataManager,
    projection_transform: ProjectionTransform,
    projection_params: dict,
    num_bytes: int,
    grid_resolution: int,  # From registry schema, no hardcode
    start_offset: int = 0
) -> ProjectionField:
    """
    Build energy field from projection.
    
    Args:
        file_manager: FileDataManager instance
        projection_transform: Projection transform to use
        projection_params: Projection parameters
        num_bytes: Number of bytes to process
        grid_resolution: Grid resolution for spatial grid
        start_offset: Starting byte offset in file
    
    Returns:
        ProjectionField instance
    """
    if num_bytes <= 0:
        raise ValueError(f"num_bytes must be > 0, got {num_bytes}")
    if grid_resolution <= 0:
        raise ValueError(f"grid_resolution must be > 0, got {grid_resolution}")
    
    # Project all bytes to coordinates
    # Process in chunks to avoid memory issues
    chunk_size = min(100000, num_bytes)
    coordinates_list = []
    
    for chunk_start in range(0, num_bytes, chunk_size):
        chunk_end = min(chunk_start + chunk_size, num_bytes)
        chunk_bytes = file_manager.get_data_slice(
            start_offset + chunk_start,
            chunk_end - chunk_start
        )
        
        if not chunk_bytes:
            break
        
        data_arr = np.frombuffer(chunk_bytes, dtype=np.uint8)
        for i_local, byte_value in enumerate(data_arr):
            i_global = chunk_start + i_local
            x, y = projection_transform.project(i_global, int(byte_value), projection_params)
            coordinates_list.append([x, y])
    
    if len(coordinates_list) == 0:
        raise ValueError("No coordinates computed - file may be empty")
    
    coordinates = np.array(coordinates_list, dtype=np.float32)
    
    # Get bounds
    bounds = projection_transform.get_bounds(num_bytes, projection_params)
    
    # Build field
    return CoordinateBasedField(coordinates, bounds, grid_resolution)
