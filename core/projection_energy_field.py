"""
Projection Energy Field
Energy field computed from projection geometry.
Maps 2D coordinates to energy, gradient, and density.

No hardcodes. No fallbacks. Fail fast.
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np
import math


@dataclass
class ProjectionField:
    """
    Energy field computed from projection geometry.
    Maps 2D coordinates to energy, gradient, and density.
    """
    field_energy: np.ndarray  # Energy at each coordinate, shape (n_points,)
    field_gradient: np.ndarray  # Gradient magnitude, shape (n_points,)
    field_density: np.ndarray  # Local density, shape (n_points,)
    coordinates: np.ndarray  # (x, y) coordinates, shape (n_points, 2)
    
    def get_energy_at(self, x: float, y: float) -> float:
        """
        Interpolate energy at (x, y) using nearest neighbor.
        
        Args:
            x: X coordinate
            y: Y coordinate
        
        Returns:
            Energy value at (x, y)
        """
        if len(self.coordinates) == 0:
            return 0.0
        
        # Find nearest neighbor
        dx = self.coordinates[:, 0] - x
        dy = self.coordinates[:, 1] - y
        distances = np.sqrt(dx * dx + dy * dy)
        nearest_idx = np.argmin(distances)
        
        return float(self.field_energy[nearest_idx])
    
    def get_gradient_at(self, x: float, y: float) -> float:
        """
        Interpolate gradient at (x, y) using nearest neighbor.
        
        Args:
            x: X coordinate
            y: Y coordinate
        
        Returns:
            Gradient magnitude at (x, y)
        """
        if len(self.coordinates) == 0:
            return 0.0
        
        # Find nearest neighbor
        dx = self.coordinates[:, 0] - x
        dy = self.coordinates[:, 1] - y
        distances = np.sqrt(dx * dx + dy * dy)
        nearest_idx = np.argmin(distances)
        
        return float(self.field_gradient[nearest_idx])
    
    def get_density_at(self, x: float, y: float) -> float:
        """
        Interpolate density at (x, y) using nearest neighbor.
        
        Args:
            x: X coordinate
            y: Y coordinate
        
        Returns:
            Density value at (x, y)
        """
        if len(self.coordinates) == 0:
            return 0.0
        
        # Find nearest neighbor
        dx = self.coordinates[:, 0] - x
        dy = self.coordinates[:, 1] - y
        distances = np.sqrt(dx * dx + dy * dy)
        nearest_idx = np.argmin(distances)
        
        return float(self.field_density[nearest_idx])


def compute_projection_field(
    coordinates: np.ndarray,  # (n_bytes, 2) - (x, y) for each byte
    byte_values: np.ndarray,  # (n_bytes,) - byte values
    projection_type: str,
    params: dict
) -> ProjectionField:
    """
    Compute energy field from projection coordinates.
    
    Energy computation:
    - field_energy: Derived from coordinate density and byte value distribution
    - field_gradient: Rate of change of energy across space
    - field_density: Local coordinate density (how many bytes per unit area)
    
    Args:
        coordinates: Coordinate array, shape (n_bytes, 2)
        byte_values: Byte values array, shape (n_bytes,)
        projection_type: Projection type ID
        params: Additional parameters
    
    Returns:
        ProjectionField with energy, gradient, density arrays
    """
    if len(coordinates) == 0:
        raise ValueError("coordinates must not be empty")
    if len(byte_values) != len(coordinates):
        raise ValueError(f"byte_values length {len(byte_values)} != coordinates length {len(coordinates)}")
    
    n_bytes = len(coordinates)
    
    # Compute field_energy: derived from byte value distribution and coordinate density
    # Normalize byte values to [0, 1]
    byte_norm = byte_values.astype(np.float32) / 255.0
    
    # Compute local density: how many bytes per unit area
    # Use a simple approach: count neighbors within a radius
    density_radius = params.get('density_radius', 1.0)
    field_density = np.zeros(n_bytes, dtype=np.float32)
    
    for i in range(n_bytes):
        dx = coordinates[:, 0] - coordinates[i, 0]
        dy = coordinates[:, 1] - coordinates[i, 1]
        distances = np.sqrt(dx * dx + dy * dy)
        neighbors = np.sum(distances < density_radius)
        field_density[i] = float(neighbors) / (math.pi * density_radius * density_radius + 1e-6)
    
    # Normalize density
    max_density = np.max(field_density)
    if max_density > 0:
        field_density = field_density / max_density
    
    # Compute field_energy: combination of byte values and density
    field_energy = (byte_norm + field_density) / 2.0
    
    # Compute field_gradient: rate of change of energy
    field_gradient = np.zeros(n_bytes, dtype=np.float32)
    
    for i in range(n_bytes):
        if i == 0:
            # Forward difference
            field_gradient[i] = abs(field_energy[i + 1] - field_energy[i])
        elif i == n_bytes - 1:
            # Backward difference
            field_gradient[i] = abs(field_energy[i] - field_energy[i - 1])
        else:
            # Central difference
            field_gradient[i] = abs(field_energy[i + 1] - field_energy[i - 1]) / 2.0
    
    # Normalize gradient
    max_gradient = np.max(field_gradient)
    if max_gradient > 0:
        field_gradient = field_gradient / max_gradient
    
    return ProjectionField(
        field_energy=field_energy,
        field_gradient=field_gradient,
        field_density=field_density,
        coordinates=coordinates
    )
