"""
Binary Image Projection Engine
Reshape-based pixel grid, registry-driven color palettes.
No hardcodes in config. No fallbacks. Fail fast.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Optional, List
import math

import numpy as np


@dataclass(frozen=True)
class ProjectionConfig:
    """
    Projection configuration.

    No default values here – all fields must be provided explicitly.
    """

    row_width: int          # Fixed width in bytes/pixels (for linear projection)
    color_palette: str      # Palette name from COLOR_PALETTES
    palette_params: dict    # Palette-specific parameters
    section_colors: Optional[dict] = None  # Optional: section type -> color params
    enable_section_tinting: bool = False  # Enable/disable section coloring
    
    # New fields for coordinate transforms
    projection_type: str = 'linear'  # Projection name from registry
    projection_params: Optional[dict] = None  # Projection-specific parameters


# Registry for color palettes: name -> factory(params) -> (256, 3) uint8 RGB LUT
COLOR_PALETTES: Dict[str, Callable[[dict], np.ndarray]] = {}


def validate_color_palettes() -> None:
    """Fail fast if palette registry is empty."""
    if not COLOR_PALETTES:
        raise RuntimeError(
            "COLOR_PALETTES registry is empty. "
            "Register at least one palette before building projections."
        )


def _get_palette_lut(name: str, params: dict) -> np.ndarray:
    """Resolve palette from registry and build its 256x3 RGB lookup table."""
    if name not in COLOR_PALETTES:
        raise KeyError(
            f"Color palette '{name}' not found in COLOR_PALETTES registry. "
            f"Available: {list(COLOR_PALETTES.keys())}"
        )

    factory = COLOR_PALETTES[name]
    lut = factory(params)

    if not isinstance(lut, np.ndarray):
        raise TypeError(
            f"Palette factory for '{name}' must return np.ndarray, "
            f"got {type(lut)}"
        )

    if lut.shape != (256, 3):
        raise ValueError(
            f"Palette LUT for '{name}' must have shape (256, 3), "
            f"got {lut.shape}"
        )

    if lut.dtype != np.uint8:
        lut = lut.astype(np.uint8, copy=False)

    return lut


def apply_section_tints(
    rgb_image: np.ndarray,
    sections: List[dict],
    section_colors: dict,
    row_width: int
) -> np.ndarray:
    """
    Apply color multiplication tints to section regions.
    
    Args:
        rgb_image: Base RGB image (height, width, 3) uint8
        sections: List of section dicts with 'offset', 'size', 'type'
        section_colors: Dict mapping section_type -> RGB tuple (0-1 range)
        row_width: Row width for offset calculation
    
    Returns:
        Tinted RGB image (same shape)
    """
    if not sections or not section_colors:
        return rgb_image
    
    height, width, _ = rgb_image.shape
    tinted = rgb_image.copy().astype(np.float32)  # Convert to float for multiplication
    
    for section in sections:
        section_type = section.get('type', 'unknown')
        section_offset = section.get('offset', 0)
        section_size = section.get('size', 0)
        
        if section_type not in section_colors:
            continue
        
        # Get tint color (0-1 range)
        tint_rgb = section_colors[section_type]
        if not isinstance(tint_rgb, (tuple, list)) or len(tint_rgb) != 3:
            continue
        
        tint_r, tint_g, tint_b = float(tint_rgb[0]), float(tint_rgb[1]), float(tint_rgb[2])
        
        # Calculate section bounds in image coordinates
        section_end = section_offset + section_size
        start_row, start_col = offset_to_row_col(section_offset, row_width)
        end_row, end_col = offset_to_row_col(section_end - 1, row_width) if section_end > 0 else (start_row, start_col)
        
        # Clamp to image bounds
        start_row = max(0, min(start_row, height - 1))
        end_row = max(0, min(end_row, height - 1))
        start_col = max(0, min(start_col, width - 1))
        end_col = max(0, min(end_col, width - 1))
        
        # Apply tint to section region
        for row in range(start_row, end_row + 1):
            row_start_offset = row * row_width
            row_end_offset = (row + 1) * row_width
            
            # Calculate column range for this row
            if row == start_row and row == end_row:
                # Single row - use exact column range
                col_start = start_col
                col_end = end_col + 1
            elif row == start_row:
                # First row - from start_col to end of row
                col_start = start_col
                col_end = width
            elif row == end_row:
                # Last row - from start of row to end_col
                col_start = 0
                col_end = end_col + 1
            else:
                # Middle rows - entire row
                col_start = 0
                col_end = width
            
            # Check if this row intersects with section
            if row_start_offset < section_end and row_end_offset > section_offset:
                # Apply color multiplication
                tinted[row, col_start:col_end, 0] *= tint_r
                tinted[row, col_start:col_end, 1] *= tint_g
                tinted[row, col_start:col_end, 2] *= tint_b
    
    # Clip and convert back to uint8
    tinted = np.clip(tinted, 0.0, 255.0)
    return tinted.astype(np.uint8)


def build_projection(data: bytes, cfg: ProjectionConfig, sections: Optional[List[dict]] = None) -> np.ndarray:
    """
    Build RGB image projection from raw bytes.

    Returns:
        np.ndarray: Shape (height, width, 3) RGB image

    Raises:
        RuntimeError: If palette registry is empty
        KeyError: If palette is missing
        ValueError: For invalid row_width or parameters
    """
    # If projection_type is 'linear' or not set, use old reshape method (backward compat)
    # Otherwise, use coordinate transform + rasterization
    if cfg.projection_type == 'linear' or not cfg.projection_type:
        return _build_linear_projection(data, cfg, sections)
    else:
        return _build_transform_projection(data, cfg, sections)


def _build_linear_projection(data: bytes, cfg: ProjectionConfig, sections: Optional[List[dict]] = None) -> np.ndarray:
    """
    Build linear/rectangular projection (original reshape-based method).
    
    Returns:
        np.ndarray: Shape (height, width, 3) RGB image
            height = ceil(len(data) / row_width)
            width  = row_width
    """
    validate_color_palettes()

    if cfg.row_width <= 0:
        raise ValueError(f"row_width must be > 0, got {cfg.row_width}")

    # Convert bytes -> uint8 array
    data_arr = np.frombuffer(data, dtype=np.uint8) if data else np.zeros(
        0, dtype=np.uint8
    )
    n_bytes = int(data_arr.size)

    if n_bytes == 0:
        # Empty data → empty image with zero height
        return np.zeros((0, cfg.row_width, 3), dtype=np.uint8)

    # Determine image height in rows
    height = math.ceil(n_bytes / cfg.row_width)
    width = cfg.row_width

    # Allocate padded buffer so we can reshape cleanly
    padded_size = height * width
    padded = np.zeros(padded_size, dtype=np.uint8)
    padded[:n_bytes] = data_arr

    # Reshape to (height, width)
    pixels = padded.reshape((height, width))

    # Build palette lookup table and map bytes -> RGB
    lut = _get_palette_lut(cfg.color_palette, cfg.palette_params)

    # Vectorized palette lookup: (height, width) -> (height, width, 3)
    rgb_image = lut[pixels]
    
    # Apply section tints if enabled and sections provided
    if cfg.enable_section_tinting and sections and cfg.section_colors:
        rgb_image = apply_section_tints(
            rgb_image,
            sections,
            cfg.section_colors,
            cfg.row_width
        )

    return rgb_image


def _build_transform_projection(data: bytes, cfg: ProjectionConfig, sections: Optional[List[dict]] = None) -> np.ndarray:
    """Build projection using coordinate transforms."""
    from core.projection_transforms import PROJECTION_TRANSFORMS, validate_projection_transforms
    from core.projection_rasterizer import rasterize_coordinates
    
    validate_projection_transforms()
    validate_color_palettes()
    
    if cfg.projection_type not in PROJECTION_TRANSFORMS:
        raise KeyError(
            f"Projection '{cfg.projection_type}' not found in PROJECTION_TRANSFORMS registry. "
            f"Available: {list(PROJECTION_TRANSFORMS.keys())}"
        )
    
    transform = PROJECTION_TRANSFORMS[cfg.projection_type]
    
    # Get parameters - merge with defaults
    default_params = transform.get_default_params()
    user_params = cfg.projection_params or {}
    params = {**default_params, **user_params}
    
    # Convert bytes to array
    data_arr = np.frombuffer(data, dtype=np.uint8) if data else np.zeros(0, dtype=np.uint8)
    n_bytes = len(data_arr)
    
    if n_bytes == 0:
        # Return empty image with default size
        output_width = params.get('output_width', 512)
        output_height = params.get('output_height', 512)
        return np.zeros((output_height, output_width, 3), dtype=np.uint8)
    
    # Special handling for radial_flame - needs data length
    if cfg.projection_type == 'radial_flame':
        params['data_length'] = n_bytes
    
    # Calculate coordinates for all bytes (byte-aware projections)
    coordinates = np.zeros((n_bytes, 2), dtype=np.float32)
    for i in range(n_bytes):
        byte_value = int(data_arr[i])
        x, y = transform.project(i, byte_value, params)
        coordinates[i] = [x, y]
    
    # Get bounds
    bounds = transform.get_bounds(n_bytes, params)
    
    # Determine output size (from params or calculate from bounds)
    output_width = params.get('output_width', 512)
    output_height = params.get('output_height', 512)
    
    # Get palette LUT
    lut = _get_palette_lut(cfg.color_palette, cfg.palette_params)
    
    # Rasterize
    raster_method = params.get('raster_method', 'nearest')
    rgb_image = rasterize_coordinates(
        coordinates, data_arr, bounds,
        (output_width, output_height),
        method=raster_method,
        palette_lut=lut
    )
    
    # Section tinting for coordinate transforms would require mapping sections
    # into coordinate space; for now, projections are purely geometric.
    
    return rgb_image


def build_projection_slice(
    data_slice: bytes,
    start_offset: int,
    row_width: int,
    cfg: ProjectionConfig,
    sections: Optional[List[dict]] = None
) -> np.ndarray:
    """
    Build RGB projection for a data slice.
    
    Args:
        data_slice: Bytes to project
        start_offset: Original offset in file (for section tinting)
        row_width: Bytes per row
        cfg: Projection config
        sections: Section info (will be filtered to slice range)
    
    Returns:
        RGB array for slice
    
    Raises:
        RuntimeError: If palette registry is empty
        KeyError: If palette is missing
        ValueError: For invalid row_width or parameters
    """
    validate_color_palettes()
    
    if row_width <= 0:
        raise ValueError(f"row_width must be > 0, got {row_width}")
    
    if not data_slice:
        return np.zeros((0, row_width, 3), dtype=np.uint8)
    
    # Convert bytes -> uint8 array
    data_arr = np.frombuffer(data_slice, dtype=np.uint8)
    n_bytes = int(data_arr.size)
    
    if n_bytes == 0:
        return np.zeros((0, row_width, 3), dtype=np.uint8)
    
    # Determine image height in rows
    height = math.ceil(n_bytes / row_width)
    width = row_width
    
    # Allocate padded buffer so we can reshape cleanly
    padded_size = height * width
    padded = np.zeros(padded_size, dtype=np.uint8)
    padded[:n_bytes] = data_arr
    
    # Reshape to (height, width)
    pixels = padded.reshape((height, width))
    
    # Build palette lookup table and map bytes -> RGB
    lut = _get_palette_lut(cfg.color_palette, cfg.palette_params)
    
    # Vectorized palette lookup: (height, width) -> (height, width, 3)
    rgb_image = lut[pixels]
    
    # Apply section tints if enabled and sections provided
    if cfg.enable_section_tinting and sections and cfg.section_colors:
        # Filter sections to only those overlapping slice range
        slice_end = start_offset + n_bytes
        filtered_sections = []
        for section in sections:
            section_offset = section.get('offset', 0)
            section_size = section.get('size', 0)
            section_end = section_offset + section_size
            
            # Check if section overlaps with slice
            if section_end > start_offset and section_offset < slice_end:
                # Adjust section offset relative to slice start
                adjusted_section = section.copy()
                adjusted_section['offset'] = max(0, section_offset - start_offset)
                # Clamp section size to slice bounds
                if section_offset < start_offset:
                    adjusted_section['size'] = min(section_size, section_end - start_offset)
                else:
                    adjusted_section['size'] = min(section_size, slice_end - section_offset)
                filtered_sections.append(adjusted_section)
        
        if filtered_sections:
            rgb_image = apply_section_tints(
                rgb_image,
                filtered_sections,
                cfg.section_colors,
                row_width
            )
    
    return rgb_image


def offset_to_row_col(offset: int, row_width: int) -> tuple[int, int]:
    """
    Convert byte offset → (row, col) position in projection grid.
    """
    if row_width <= 0:
        raise ValueError(f"row_width must be > 0, got {row_width}")
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")

    row = offset // row_width
    col = offset % row_width
    return int(row), int(col)


def row_col_to_offset(row: int, col: int, row_width: int) -> int:
    """
    Convert (row, col) position → byte offset.
    """
    if row_width <= 0:
        raise ValueError(f"row_width must be > 0, got {row_width}")
    if row < 0 or col < 0:
        raise ValueError(f"row and col must be >= 0, got row={row}, col={col}")

    return int(row) * int(row_width) + int(col)

