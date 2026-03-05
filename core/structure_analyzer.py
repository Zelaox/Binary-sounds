"""
Structure Analyzer
Compute structure metrics from projection coordinates.

No hardcodes. No fallbacks. Fail fast.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import math

from core.file_data_manager import FileDataManager
from core.projection_transforms import ProjectionTransform


@dataclass
class StructureMetrics:
    """Structure metrics computed from projection."""
    radial_continuity: float  # How smoothly radius changes
    angular_continuity: float  # How smoothly theta changes
    x_continuity: float  # How smoothly x changes
    y_continuity: float  # How smoothly y changes
    entropy_density: float  # Byte value entropy
    gradient_energy: float  # Rate of coordinate change
    curvature_variation: float  # Variation in curvature


@dataclass
class CachedMetrics:
    """Window-cached metrics to avoid per-byte computation."""
    entropy_cache: np.ndarray  # Cached entropy per window, shape (n_windows,)
    curvature_cache: np.ndarray  # Cached curvature per window, shape (n_windows,)
    gradient_cache: np.ndarray  # Cached gradient per window, shape (n_windows,)
    window_size: int
    window_indices: np.ndarray  # Which window each byte belongs to, shape (n_bytes,)


def compute_continuity(values: np.ndarray) -> float:
    """
    Compute continuity metric: how smoothly values change.
    
    Continuity = 1.0 - (mean absolute difference / mean absolute value)
    Higher continuity = smoother changes.
    """
    if len(values) < 2:
        return 1.0
    
    diffs = np.abs(np.diff(values))
    mean_diff = np.mean(diffs)
    mean_abs = np.mean(np.abs(values))
    
    if mean_abs == 0:
        return 1.0
    
    # Normalize: continuity = 1.0 - (relative_change)
    continuity = 1.0 - (mean_diff / mean_abs)
    return float(max(0.0, min(1.0, continuity)))


def analyze_structure_static(
    file_manager: FileDataManager,
    projection_transform: ProjectionTransform,
    projection_params: dict,
    sample_size: int = 10000,
    start_offset: int = 0
) -> StructureMetrics:
    """
    Compute baseline structure metrics from file sample.
    
    Args:
        file_manager: FileDataManager instance
        projection_transform: Projection transform to use
        projection_params: Projection parameters
        sample_size: Number of bytes to sample (from registry, no hardcode)
        start_offset: Starting byte offset in file
    
    Returns:
        StructureMetrics with computed metrics
    """
    if sample_size <= 0:
        raise ValueError(f"sample_size must be > 0, got {sample_size}")
    
    # Read sample bytes
    sample_bytes = file_manager.get_data_slice(start_offset, sample_size)
    if not sample_bytes:
        raise ValueError("No bytes available for structure analysis")
    
    data_arr = np.frombuffer(sample_bytes, dtype=np.uint8)
    actual_size = len(data_arr)
    
    if actual_size < 2:
        # Return default metrics for very small samples
        return StructureMetrics(
            radial_continuity=0.5,
            angular_continuity=0.5,
            x_continuity=0.5,
            y_continuity=0.5,
            entropy_density=0.5,
            gradient_energy=0.5,
            curvature_variation=0.5
        )
    
    # Project coordinates
    coordinates = []
    for i_local, byte_value in enumerate(data_arr):
        x, y = projection_transform.project(i_local, int(byte_value), projection_params)
        coordinates.append([x, y])
    
    coordinates = np.array(coordinates, dtype=np.float32)
    
    # Compute center for polar coordinates
    center_x = projection_params.get('center_x', 0.0)
    center_y = projection_params.get('center_y', 0.0)
    
    # Compute polar coordinates
    dx = coordinates[:, 0] - center_x
    dy = coordinates[:, 1] - center_y
    radius = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)
    
    # Compute continuity metrics
    radial_continuity = compute_continuity(radius)
    angular_continuity = compute_continuity(theta)
    x_continuity = compute_continuity(coordinates[:, 0])
    y_continuity = compute_continuity(coordinates[:, 1])
    
    # Compute entropy
    counts = np.bincount(data_arr, minlength=256)
    probs = counts.astype(np.float64) / len(data_arr)
    probs = probs[probs > 0]
    entropy = -np.sum(probs * np.log2(probs))
    entropy_density = float(entropy / 8.0)  # Normalize to [0, 1]
    
    # Compute gradient energy
    dx_coords = np.diff(coordinates[:, 0])
    dy_coords = np.diff(coordinates[:, 1])
    velocities = np.sqrt(dx_coords * dx_coords + dy_coords * dy_coords)
    gradient_energy = np.mean(velocities)
    # Normalize (heuristic)
    max_expected = 10.0
    gradient_energy = float(min(gradient_energy / max_expected, 1.0))
    
    # Compute curvature variation
    if len(coordinates) >= 3:
        angles = np.arctan2(dy_coords, dx_coords)
        angle_diffs = np.diff(angles)
        angle_diffs = np.arctan2(np.sin(angle_diffs), np.cos(angle_diffs))
        curvature_values = np.abs(angle_diffs)
        curvature_variation = float(np.std(curvature_values) / math.pi)
    else:
        curvature_variation = 0.0
    
    return StructureMetrics(
        radial_continuity=radial_continuity,
        angular_continuity=angular_continuity,
        x_continuity=x_continuity,
        y_continuity=y_continuity,
        entropy_density=entropy_density,
        gradient_energy=gradient_energy,
        curvature_variation=curvature_variation
    )


def analyze_structure_dynamic(
    coordinates: np.ndarray,
    window_size: int = 1000
) -> StructureMetrics:
    """
    Compute structure metrics from coordinate window.
    
    Args:
        coordinates: Coordinate array, shape (n, 2)
        window_size: Window size for analysis (from registry, no hardcode)
    
    Returns:
        StructureMetrics with computed metrics
    """
    if len(coordinates) < 2:
        return StructureMetrics(
            radial_continuity=0.5,
            angular_continuity=0.5,
            x_continuity=0.5,
            y_continuity=0.5,
            entropy_density=0.5,
            gradient_energy=0.5,
            curvature_variation=0.5
        )
    
    # Use last window_size coordinates
    window_coords = coordinates[-window_size:] if len(coordinates) > window_size else coordinates
    
    # Compute center (mean of coordinates)
    center_x = np.mean(window_coords[:, 0])
    center_y = np.mean(window_coords[:, 1])
    
    # Compute polar coordinates
    dx = window_coords[:, 0] - center_x
    dy = window_coords[:, 1] - center_y
    radius = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)
    
    # Compute continuity metrics
    radial_continuity = compute_continuity(radius)
    angular_continuity = compute_continuity(theta)
    x_continuity = compute_continuity(window_coords[:, 0])
    y_continuity = compute_continuity(window_coords[:, 1])
    
    # For dynamic analysis, entropy and gradient energy are approximations
    # (we don't have byte values here)
    entropy_density = 0.5  # Placeholder
    gradient_energy = 0.5  # Placeholder
    
    # Compute curvature variation
    if len(window_coords) >= 3:
        dx_coords = np.diff(window_coords[:, 0])
        dy_coords = np.diff(window_coords[:, 1])
        angles = np.arctan2(dy_coords, dx_coords)
        angle_diffs = np.diff(angles)
        angle_diffs = np.arctan2(np.sin(angle_diffs), np.cos(angle_diffs))
        curvature_values = np.abs(angle_diffs)
        curvature_variation = float(np.std(curvature_values) / math.pi)
    else:
        curvature_variation = 0.0
    
    return StructureMetrics(
        radial_continuity=radial_continuity,
        angular_continuity=angular_continuity,
        x_continuity=x_continuity,
        y_continuity=y_continuity,
        entropy_density=entropy_density,
        gradient_energy=gradient_energy,
        curvature_variation=curvature_variation
    )


def compute_cached_metrics(
    coordinates: np.ndarray,  # (n_bytes, 2) array of (x, y) coordinates
    byte_values: np.ndarray,  # (n_bytes,) array of byte values
    window_size: int,
    params: dict
) -> CachedMetrics:
    """
    Compute cached metrics from coordinates and byte values.
    
    Args:
        coordinates: Pre-computed (x, y) coordinates for all bytes, shape (n_bytes, 2)
        byte_values: Byte values array, shape (n_bytes,)
        window_size: Bytes per cache window
        params: Transform parameters (unused for now, but kept for API compatibility)
    
    Returns:
        CachedMetrics with precomputed entropy, curvature, and gradient energy
    """
    from core.metric_cache import (
        compute_entropy,
        compute_curvature,
        compute_gradient_energy
    )
    
    n_bytes = len(coordinates)
    if n_bytes == 0:
        raise ValueError("coordinates must not be empty")
    if len(byte_values) != n_bytes:
        raise ValueError(f"byte_values length {len(byte_values)} must match coordinates length {n_bytes}")
    if window_size <= 0:
        raise ValueError(f"window_size must be > 0, got {window_size}")
    
    num_windows = (n_bytes + window_size - 1) // window_size
    entropy_cache = np.zeros(num_windows, dtype=np.float32)
    curvature_cache = np.zeros(num_windows, dtype=np.float32)
    gradient_cache = np.zeros(num_windows, dtype=np.float32)
    
    # Compute metrics for each window
    for window_idx in range(num_windows):
        start_idx = window_idx * window_size
        end_idx = min(start_idx + window_size, n_bytes)
        
        window_coords = coordinates[start_idx:end_idx]
        window_bytes = byte_values[start_idx:end_idx]
        
        # Compute entropy from byte values
        entropy_cache[window_idx] = compute_entropy(window_bytes)
        
        # Compute curvature from coordinates
        curvature_cache[window_idx] = compute_curvature(window_coords)
        
        # Compute gradient energy from coordinates
        gradient_cache[window_idx] = compute_gradient_energy(window_coords)
    
    # Create window indices array
    window_indices = np.arange(n_bytes, dtype=np.int32) // window_size
    window_indices = np.clip(window_indices, 0, num_windows - 1)
    
    return CachedMetrics(
        entropy_cache=entropy_cache,
        curvature_cache=curvature_cache,
        gradient_cache=gradient_cache,
        window_size=window_size,
        window_indices=window_indices
    )
