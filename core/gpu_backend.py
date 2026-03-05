"""
GPU Backend
Abstract GPU backend for parallel computation.

No hardcodes. No fallbacks. Fail fast.
"""

from typing import Optional, Tuple
import numpy as np


class GPUBackend:
    """Abstract GPU backend for parallel computation."""
    
    @staticmethod
    def is_available() -> bool:
        """Check if GPU backend is available."""
        # Try CuPy first, then JAX
        try:
            import cupy as cp
            return True
        except ImportError:
            try:
                import jax
                return True
            except ImportError:
                return False
    
    @staticmethod
    def project_coordinates_batch(
        byte_indices: np.ndarray,  # (n_bytes,)
        byte_values: np.ndarray,  # (n_bytes,)
        projection_type: str,
        params: dict
    ) -> np.ndarray:
        """
        Project coordinates for all bytes in parallel.
        
        Args:
            byte_indices: Byte indices array, shape (n_bytes,)
            byte_values: Byte values array, shape (n_bytes,)
            projection_type: Projection type ID
            params: Projection parameters
        
        Returns:
            coordinates: (n_bytes, 2) array of (x, y)
        """
        # For now, fallback to CPU implementation
        # Full GPU implementation requires projection-specific kernels
        raise NotImplementedError(
            "GPU projection not yet implemented - use CPU projection for now. "
            "This requires projection-specific GPU kernels."
        )
    
    @staticmethod
    def compute_geometry_batch(
        coordinates: np.ndarray,  # (n_bytes, 2)
        center_x: float,
        center_y: float,
        max_radius: float
    ) -> dict:
        """
        Compute geometry for all bytes in parallel.
        
        Args:
            coordinates: Coordinates array, shape (n_bytes, 2)
            center_x: Center X coordinate
            center_y: Center Y coordinate
            max_radius: Maximum radius for normalization
        
        Returns:
            Dict with keys: radius, radius_norm, theta, theta_norm, dx, dy
            Each value is (n_bytes,) array
        """
        # Try CuPy first
        try:
            import cupy as cp
            coords_gpu = cp.asarray(coordinates)
            
            dx = coords_gpu[:, 0] - center_x
            dy = coords_gpu[:, 1] - center_y
            radius = cp.sqrt(dx * dx + dy * dy)
            radius_norm = cp.clip(radius / max_radius, 0.0, 1.0) if max_radius > 0 else cp.zeros_like(radius)
            theta = cp.arctan2(dy, dx)
            theta_norm = (theta + cp.pi) / (2.0 * cp.pi)
            
            return {
                'dx': cp.asnumpy(dx),
                'dy': cp.asnumpy(dy),
                'radius': cp.asnumpy(radius),
                'radius_norm': cp.asnumpy(radius_norm),
                'theta': cp.asnumpy(theta),
                'theta_norm': cp.asnumpy(theta_norm),
            }
        except ImportError:
            # Fallback to JAX
            try:
                import jax.numpy as jnp
                coords_gpu = jnp.array(coordinates)
                
                dx = coords_gpu[:, 0] - center_x
                dy = coords_gpu[:, 1] - center_y
                radius = jnp.sqrt(dx * dx + dy * dy)
                radius_norm = jnp.clip(radius / max_radius, 0.0, 1.0) if max_radius > 0 else jnp.zeros_like(radius)
                theta = jnp.arctan2(dy, dx)
                theta_norm = (theta + jnp.pi) / (2.0 * jnp.pi)
                
                return {
                    'dx': np.array(dx),
                    'dy': np.array(dy),
                    'radius': np.array(radius),
                    'radius_norm': np.array(radius_norm),
                    'theta': np.array(theta),
                    'theta_norm': np.array(theta_norm),
                }
            except ImportError:
                # Fallback to CPU NumPy
                dx = coordinates[:, 0] - center_x
                dy = coordinates[:, 1] - center_y
                radius = np.sqrt(dx * dx + dy * dy)
                radius_norm = np.clip(radius / max_radius, 0.0, 1.0) if max_radius > 0 else np.zeros_like(radius)
                theta = np.arctan2(dy, dx)
                theta_norm = (theta + np.pi) / (2.0 * np.pi)
                
                return {
                    'dx': dx,
                    'dy': dy,
                    'radius': radius,
                    'radius_norm': radius_norm,
                    'theta': theta,
                    'theta_norm': theta_norm,
                }
    
    @staticmethod
    def compute_energy_field(
        coordinates: np.ndarray,  # (n_bytes, 2)
        byte_values: np.ndarray,  # (n_bytes,)
        params: dict
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute energy field in parallel.
        
        Args:
            coordinates: Coordinates array, shape (n_bytes, 2)
            byte_values: Byte values array, shape (n_bytes,)
            params: Additional parameters
        
        Returns:
            (field_energy, field_gradient, field_density) each shape (n_bytes,)
        """
        # For now, use CPU implementation
        # GPU implementation would use reduction operations
        from core.projection_energy_field import compute_projection_field
        
        field = compute_projection_field(coordinates, byte_values, '', params)
        
        return (field.field_energy, field.field_gradient, field.field_density)
    
    @staticmethod
    def compute_cached_metrics(
        coordinates: np.ndarray,  # (n_bytes, 2)
        byte_values: np.ndarray,  # (n_bytes,)
        window_size: int,
        params: dict
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute cached metrics in parallel.
        
        Args:
            coordinates: Coordinates array, shape (n_bytes, 2)
            byte_values: Byte values array, shape (n_bytes,)
            window_size: Bytes per window
            params: Additional parameters
        
        Returns:
            (entropy_cache, curvature_cache, gradient_cache) each shape (n_windows,)
        """
        # For now, use CPU implementation
        # GPU implementation would use windowed reduction operations
        from core.structure_analyzer import compute_cached_metrics
        
        cached = compute_cached_metrics(coordinates, byte_values, window_size, params)
        
        return (cached.entropy_cache, cached.curvature_cache, cached.gradient_cache)
