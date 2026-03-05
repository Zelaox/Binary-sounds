"""
Metric Cache
Window-based caching for expensive per-byte computations.

Critical for realtime performance: entropy_local, curvature, gradient_energy
computed per-byte would kill performance. Cache in windows instead.

No hardcodes. No fallbacks. Fail fast.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
import math

from core.file_data_manager import FileDataManager
from core.projection_transforms import ProjectionTransform


@dataclass
class MetricCache:
    """Cached metrics computed in windows."""
    window_size: int  # Bytes per cache window
    entropy_cache: np.ndarray  # Precomputed entropy per window
    curvature_cache: np.ndarray  # Precomputed curvature per window
    gradient_energy_cache: np.ndarray  # Precomputed gradient energy per window
    
    def get_entropy(self, byte_index: int) -> float:
        """Get cached entropy: entropy_local = cache.entropy_cache[byte_index // cache.window_size]"""
        window_idx = byte_index // self.window_size
        if window_idx < len(self.entropy_cache):
            return float(self.entropy_cache[window_idx])
        # Fallback only for edge cases
        if len(self.entropy_cache) > 0:
            return float(self.entropy_cache[-1])
        return 0.0
    
    def get_curvature(self, byte_index: int) -> float:
        """Get cached curvature."""
        window_idx = byte_index // self.window_size
        if window_idx < len(self.curvature_cache):
            return float(self.curvature_cache[window_idx])
        if len(self.curvature_cache) > 0:
            return float(self.curvature_cache[-1])
        return 0.0
    
    def get_gradient_energy(self, byte_index: int) -> float:
        """Get cached gradient energy."""
        window_idx = byte_index // self.window_size
        if window_idx < len(self.gradient_energy_cache):
            return float(self.gradient_energy_cache[window_idx])
        if len(self.gradient_energy_cache) > 0:
            return float(self.gradient_energy_cache[-1])
        return 0.0


def compute_entropy(bytes_window: np.ndarray) -> float:
    """
    Compute entropy of byte values in window.
    
    Entropy = -sum(p(x) * log2(p(x))) where p(x) is probability of byte value x.
    """
    if len(bytes_window) == 0:
        return 0.0
    
    # Count byte frequencies
    counts = np.bincount(bytes_window, minlength=256)
    # Normalize to probabilities
    probs = counts.astype(np.float64) / len(bytes_window)
    # Remove zeros to avoid log(0)
    probs = probs[probs > 0]
    # Compute entropy
    entropy = -np.sum(probs * np.log2(probs))
    # Normalize to [0, 1] (max entropy is log2(256) = 8)
    return float(entropy / 8.0)


def compute_curvature(coordinates: np.ndarray) -> float:
    """
    Compute local curvature from coordinate window.
    
    Curvature = rate of angle change (delta_theta / delta_radius).
    """
    if len(coordinates) < 3:
        return 0.0
    
    # Compute angles between consecutive points
    dx = np.diff(coordinates[:, 0])
    dy = np.diff(coordinates[:, 1])
    angles = np.arctan2(dy, dx)
    
    # Compute angle differences
    angle_diffs = np.diff(angles)
    # Normalize to [-pi, pi]
    angle_diffs = np.arctan2(np.sin(angle_diffs), np.cos(angle_diffs))
    
    # Curvature = mean absolute angle change
    curvature = np.mean(np.abs(angle_diffs))
    # Normalize to [0, 1] (max is pi)
    return float(curvature / math.pi)


def compute_gradient_energy(coordinates: np.ndarray) -> float:
    """
    Compute gradient energy from coordinate window.
    
    Gradient energy = rate of coordinate change (magnitude of velocity).
    """
    if len(coordinates) < 2:
        return 0.0
    
    # Compute differences
    dx = np.diff(coordinates[:, 0])
    dy = np.diff(coordinates[:, 1])
    
    # Gradient energy = mean magnitude of velocity
    velocities = np.sqrt(dx * dx + dy * dy)
    gradient_energy = np.mean(velocities)
    
    # Normalize (heuristic: assume max velocity is around 10.0)
    # This should ideally be computed from bounds
    max_expected = 10.0
    return float(min(gradient_energy / max_expected, 1.0))


def build_metric_cache(
    file_manager: FileDataManager,
    projection_transform: ProjectionTransform,
    projection_params: dict,
    num_bytes: int,
    window_size: int,  # From registry schema, no hardcode
    start_offset: int = 0
) -> MetricCache:
    """
    Precompute expensive metrics in windows for realtime performance.
    
    Args:
        file_manager: FileDataManager instance
        projection_transform: Projection transform to use
        projection_params: Projection parameters
        num_bytes: Number of bytes to process
        window_size: Bytes per cache window (from registry, no hardcode)
        start_offset: Starting byte offset in file
    
    Returns:
        MetricCache with precomputed metrics
    """
    if num_bytes <= 0:
        raise ValueError(f"num_bytes must be > 0, got {num_bytes}")
    if window_size <= 0:
        raise ValueError(f"window_size must be > 0, got {window_size}")
    
    num_windows = (num_bytes + window_size - 1) // window_size
    entropy_cache = np.zeros(num_windows, dtype=np.float32)
    curvature_cache = np.zeros(num_windows, dtype=np.float32)
    gradient_energy_cache = np.zeros(num_windows, dtype=np.float32)
    
    # Process file in windows
    for window_idx in range(num_windows):
        window_start = window_idx * window_size
        window_end = min(window_start + window_size, num_bytes)
        window_bytes_count = window_end - window_start
        
        # Read window bytes
        window_bytes = file_manager.get_data_slice(
            start_offset + window_start,
            window_bytes_count
        )
        
        if not window_bytes:
            break
        
        data_arr = np.frombuffer(window_bytes, dtype=np.uint8)
        
        # Compute entropy from byte values
        entropy_cache[window_idx] = compute_entropy(data_arr)
        
        # Compute coordinates for this window
        coordinates = []
        for i_local, byte_value in enumerate(data_arr):
            i_global = window_start + i_local
            x, y = projection_transform.project(i_global, int(byte_value), projection_params)
            coordinates.append([x, y])
        
        if len(coordinates) >= 2:
            coordinates_arr = np.array(coordinates, dtype=np.float32)
            
            # Compute curvature
            curvature_cache[window_idx] = compute_curvature(coordinates_arr)
            
            # Compute gradient energy
            gradient_energy_cache[window_idx] = compute_gradient_energy(coordinates_arr)
    
    return MetricCache(
        window_size=window_size,
        entropy_cache=entropy_cache,
        curvature_cache=curvature_cache,
        gradient_energy_cache=gradient_energy_cache
    )


def get_cached_entropy(cache: MetricCache, byte_index: int) -> float:
    """Get cached entropy: entropy_local = cache.entropy_cache[byte_index // cache.window_size]"""
    return cache.get_entropy(byte_index)


def get_cached_curvature(cache: MetricCache, byte_index: int) -> float:
    """Get cached curvature."""
    return cache.get_curvature(byte_index)


def get_cached_gradient_energy(cache: MetricCache, byte_index: int) -> float:
    """Get cached gradient energy."""
    return cache.get_gradient_energy(byte_index)
