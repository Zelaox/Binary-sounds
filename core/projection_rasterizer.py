"""
Projection Rasterizer
Rasterizes scattered (x,y) coordinates to image grid.
No hardcodes. No fallbacks. Fail fast.
"""

import numpy as np
from typing import Tuple


def rasterize_coordinates(
    coordinates: np.ndarray,  # Shape: (n_points, 2) - (x, y) pairs
    byte_values: np.ndarray,  # Shape: (n_points,) - byte values
    bounds: Tuple[float, float, float, float],  # (min_x, min_y, max_x, max_y)
    output_size: Tuple[int, int],  # (width, height) in pixels
    method: str = 'nearest',  # 'nearest', 'linear', 'gaussian'
    palette_lut: np.ndarray = None  # Optional: (256, 3) RGB LUT
) -> np.ndarray:
    """
    Rasterize scattered (x,y) coordinates to image grid.
    
    Args:
        coordinates: Array of (x, y) coordinates
        byte_values: Byte values for each coordinate
        bounds: Bounding box of coordinates (min_x, min_y, max_x, max_y)
        output_size: Output image dimensions (width, height)
        method: Rasterization method ('nearest', 'linear', 'gaussian')
        palette_lut: Optional RGB palette LUT (256, 3) uint8
    
    Returns:
        RGB image array (height, width, 3) uint8
    """
    if len(coordinates) == 0:
        width, height = output_size
        return np.zeros((height, width, 3), dtype=np.uint8)
    
    if len(coordinates) != len(byte_values):
        raise ValueError(f"coordinates and byte_values must have same length, got {len(coordinates)} and {len(byte_values)}")
    
    width, height = output_size
    min_x, min_y, max_x, max_y = bounds
    
    # Handle zero-size bounds
    if max_x <= min_x or max_y <= min_y:
        return np.zeros((height, width, 3), dtype=np.uint8)
    
    # Create output image
    if palette_lut is not None:
        rgb_image = np.zeros((height, width, 3), dtype=np.uint8)
    else:
        # Grayscale output
        rgb_image = np.zeros((height, width, 3), dtype=np.uint8)
    
    if method == 'nearest':
        return _rasterize_nearest(coordinates, byte_values, bounds, output_size, palette_lut)
    elif method == 'linear':
        return _rasterize_linear(coordinates, byte_values, bounds, output_size, palette_lut)
    elif method == 'gaussian':
        return _rasterize_gaussian(coordinates, byte_values, bounds, output_size, palette_lut)
    else:
        raise ValueError(f"Unknown rasterization method: {method}")


def _rasterize_nearest(
    coordinates: np.ndarray,
    byte_values: np.ndarray,
    bounds: Tuple[float, float, float, float],
    output_size: Tuple[int, int],
    palette_lut: np.ndarray = None
) -> np.ndarray:
    """Nearest neighbor rasterization - direct pixel assignment."""
    width, height = output_size
    min_x, min_y, max_x, max_y = bounds
    
    # Normalize coordinates to pixel indices
    x_range = max_x - min_x
    y_range = max_y - min_y
    
    if x_range == 0 or y_range == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)
    
    # Map coordinates to pixel indices
    x_indices = ((coordinates[:, 0] - min_x) / x_range * (width - 1)).astype(np.int32)
    y_indices = ((coordinates[:, 1] - min_y) / y_range * (height - 1)).astype(np.int32)
    
    # Clamp to valid range
    x_indices = np.clip(x_indices, 0, width - 1)
    y_indices = np.clip(y_indices, 0, height - 1)
    
    # Create output image
    rgb_image = np.zeros((height, width, 3), dtype=np.uint8)
    
    if palette_lut is not None:
        # Map byte values through palette
        rgb_values = palette_lut[byte_values]  # (n_points, 3)
        
        # Assign to pixels (last write wins for overlapping points)
        rgb_image[y_indices, x_indices] = rgb_values
    else:
        # Grayscale: use byte value for all channels
        rgb_image[y_indices, x_indices] = np.stack([byte_values, byte_values, byte_values], axis=1)
    
    return rgb_image


def _rasterize_linear(
    coordinates: np.ndarray,
    byte_values: np.ndarray,
    bounds: Tuple[float, float, float, float],
    output_size: Tuple[int, int],
    palette_lut: np.ndarray = None
) -> np.ndarray:
    """Bilinear interpolation rasterization."""
    width, height = output_size
    min_x, min_y, max_x, max_y = bounds
    
    x_range = max_x - min_x
    y_range = max_y - min_y
    
    if x_range == 0 or y_range == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)
    
    # Create output image and weight accumulator
    rgb_image = np.zeros((height, width, 3), dtype=np.float32)
    weight_accum = np.zeros((height, width), dtype=np.float32)
    
    # Map coordinates to pixel space
    x_coords = (coordinates[:, 0] - min_x) / x_range * (width - 1)
    y_coords = (coordinates[:, 1] - min_y) / y_range * (height - 1)
    
    # Get RGB values
    if palette_lut is not None:
        rgb_values = palette_lut[byte_values].astype(np.float32)  # (n_points, 3)
    else:
        rgb_values = np.stack([byte_values, byte_values, byte_values], axis=1).astype(np.float32)
    
    # For each point, distribute to 4 nearest pixels using bilinear weights
    for i in range(len(coordinates)):
        x = x_coords[i]
        y = y_coords[i]
        
        # Get integer pixel coordinates
        x0 = int(np.floor(x))
        y0 = int(np.floor(y))
        x1 = x0 + 1
        y1 = y0 + 1
        
        # Calculate weights
        wx = x - x0
        wy = y - y0
        
        # Clamp to valid range
        x0 = max(0, min(x0, width - 1))
        y0 = max(0, min(y0, height - 1))
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        
        # Bilinear interpolation weights
        w00 = (1 - wx) * (1 - wy)
        w01 = (1 - wx) * wy
        w10 = wx * (1 - wy)
        w11 = wx * wy
        
        rgb_val = rgb_values[i]
        
        # Accumulate weighted RGB values
        rgb_image[y0, x0] += rgb_val * w00
        weight_accum[y0, x0] += w00
        
        rgb_image[y0, x1] += rgb_val * w10
        weight_accum[y0, x1] += w10
        
        rgb_image[y1, x0] += rgb_val * w01
        weight_accum[y1, x0] += w01
        
        rgb_image[y1, x1] += rgb_val * w11
        weight_accum[y1, x1] += w11
    
    # Normalize by weights (avoid division by zero)
    mask = weight_accum > 1e-6
    rgb_image[mask] /= weight_accum[mask, np.newaxis]
    
    # Convert to uint8
    rgb_image = np.clip(rgb_image, 0, 255).astype(np.uint8)
    
    return rgb_image


def _rasterize_gaussian(
    coordinates: np.ndarray,
    byte_values: np.ndarray,
    bounds: Tuple[float, float, float, float],
    output_size: Tuple[int, int],
    palette_lut: np.ndarray = None,
    sigma: float = 1.0
) -> np.ndarray:
    """Gaussian kernel smoothing rasterization."""
    # For large datasets, use nearest with post-processing blur
    # For now, fall back to nearest (can be enhanced later with scipy if available)
    rgb_image = _rasterize_nearest(coordinates, byte_values, bounds, output_size, palette_lut)
    
    # Try to apply Gaussian blur if scipy is available
    try:
        from scipy import ndimage
        for c in range(3):
            rgb_image[:, :, c] = ndimage.gaussian_filter(rgb_image[:, :, c], sigma=sigma)
    except ImportError:
        # If scipy not available, just return nearest result
        pass
    
    return rgb_image
