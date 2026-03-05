"""
Traversal Cache
Precomputed traversal order for fast O(1) lookup.

No hardcodes. No fallbacks. Fail fast.

This module provides two cache types:
- TraversalCache: legacy full-file cache
- SlidingTraversalCache: windowed cache for streaming audio (sliding window)
"""

from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING
import logging
from datetime import datetime
from pathlib import Path
import numpy as np

from core.file_data_manager import FileDataManager
from core.projection_transforms import ProjectionTransform

if TYPE_CHECKING:
    from registries.traversal_models import TraversalModel


# Set up dedicated logger for traversal cache diagnostics
logger = logging.getLogger("traversal_cache")
if not logger.handlers:
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = logs_dir / f"traversal_cache_{timestamp}.log"

    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    file_handler.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(
        logging.Formatter(
            "[TRAV] %(asctime)s.%(msecs)03d %(levelname)s: %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    console_handler.setLevel(logging.INFO)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.setLevel(logging.DEBUG)
    logger.info(f"Traversal cache logging initialized: {log_file}")


@dataclass
class TraversalCache:
    """Precomputed traversal order cache (legacy full-file cache)."""
    model_id: str
    byte_order: np.ndarray  # Precomputed byte index order: byte_order[i] = original_byte_index
    reverse_map: np.ndarray  # reverse_map[original_byte_index] = logical_position
    
    def logical_to_byte(self, logical_pos: int) -> int:
        """Fast O(1) lookup: byte_offset = cache.byte_order[logical_pos]."""
        if logical_pos < 0:
            return 0
        if logical_pos >= len(self.byte_order):
            return int(self.byte_order[-1])
        return int(self.byte_order[logical_pos])
    
    def byte_to_logical(self, byte_offset: int) -> int:
        """Fast O(1) reverse lookup: logical_pos = cache.reverse_map[byte_offset]."""
        if byte_offset < 0:
            return 0
        if byte_offset >= len(self.reverse_map):
            return len(self.reverse_map) - 1
        return int(self.reverse_map[byte_offset])


@dataclass
class SlidingTraversalCache:
    """Sliding window traversal cache for streaming audio."""
    model_id: str
    window_size: int           # Size of cache window in bytes (effective, after clamping)
    window_start: int          # Starting byte offset of current window (inclusive)
    window_end: int            # Ending byte offset of current window (exclusive)
    byte_order: np.ndarray     # byte_order[logical_pos_in_window] = original_byte_index
    reverse_map: np.ndarray    # reverse_map[window_relative_byte_index] = logical_pos_in_window
    
    def logical_to_byte(self, logical_pos: int, global_offset: int = 0) -> int:
        """
        Map global logical position to byte offset within this window.
        
        Args:
            logical_pos: Global logical position (0 .. file_len-1)
            global_offset: Logical offset corresponding to window_start.
        """
        window_logical = logical_pos - global_offset
        if window_logical < 0:
            return self.window_start
        if window_logical >= len(self.byte_order):
            return self.window_end - 1
        return int(self.byte_order[window_logical])
    
    def needs_rebuild(self, target_offset: int, lookahead_bytes: int = 0) -> bool:
        """
        Check if cache window should be rebuilt for target byte offset.
        
        A small margin (lookahead_bytes) is used so we start rebuilding
        slightly before the playhead actually exits the window.
        """
        margin = max(0, int(lookahead_bytes))
        return (
            target_offset < self.window_start + margin
            or target_offset >= self.window_end - margin
        )
    
    def get_window_center(self) -> int:
        """Return center byte offset of current window."""
        return (self.window_start + self.window_end) // 2


def build_traversal_cache(
    file_manager: FileDataManager,
    projection_transform: ProjectionTransform,
    projection_params: dict,
    traversal_model: "TraversalModel",
    num_bytes: int,
    start_offset: int = 0
) -> TraversalCache:
    """
    Precompute traversal order for fast lookup.
    
    Args:
        file_manager: FileDataManager instance
        projection_transform: Projection transform to use
        projection_params: Projection parameters
        traversal_model: Traversal model to apply
        num_bytes: Number of bytes to process
        start_offset: Starting byte offset in file
    
    Returns:
        TraversalCache with precomputed byte_order and reverse_map
    """
    if num_bytes <= 0:
        raise ValueError(f"num_bytes must be > 0, got {num_bytes}")
    
    import time
    start_time = time.time()
    
    logger.info(
        "Building full traversal cache: "
        f"num_bytes={num_bytes:,}, start_offset={start_offset:,}, "
        f"projection={projection_transform.__class__.__name__}, "
        f"traversal={traversal_model.model_id}"
    )
    
    # For sequential traversal, cache is trivial
    if traversal_model.model_id == 'sequential':
        byte_order = np.arange(num_bytes, dtype=np.int64)
        reverse_map = np.arange(num_bytes, dtype=np.int64)
        return TraversalCache(
            model_id='sequential',
            byte_order=byte_order,
            reverse_map=reverse_map
        )
    
    # For other traversals, need to project all bytes and use traversal model's logic
    # Read bytes in chunks to avoid memory issues
    chunk_size = min(100000, num_bytes)  # Process in chunks
    coordinates = []
    byte_indices = []
    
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
            coordinates.append([x, y])
            byte_indices.append(i_global)
    
    if len(coordinates) == 0:
        raise ValueError("No coordinates computed - file may be empty")
    
    coordinates = np.array(coordinates, dtype=np.float32)
    total_bytes = len(coordinates)
    
    # Use traversal model's logical_to_byte_offset to compute byte order
    # For each logical position, find the corresponding byte offset
    byte_order_list = []
    for logical_pos in range(total_bytes):
        byte_offset = traversal_model.logical_to_byte_offset(
            logical_pos=logical_pos,
            total_bytes=total_bytes,
            coordinates=coordinates,
            params=projection_params
        )
        byte_order_list.append(byte_offset)
    
    byte_order = np.array(byte_order_list, dtype=np.int64)
    
    # Build reverse map: reverse_map[original_byte_index] = logical_position
    reverse_map = np.zeros(num_bytes, dtype=np.int64)
    for logical_pos, original_byte_idx in enumerate(byte_order):
        if original_byte_idx < num_bytes:
            reverse_map[original_byte_idx] = logical_pos
    
    build_time = time.time() - start_time
    logger.info(
        "Full traversal cache build completed: "
        f"bytes={num_bytes:,}, "
        f"entries={len(byte_order):,}, "
        f"time={build_time:.3f}s"
    )
    
    return TraversalCache(
        model_id=traversal_model.model_id,
        byte_order=byte_order,
        reverse_map=reverse_map
    )


def logical_to_byte_cached(
    cache: TraversalCache,
    logical_pos: int
) -> int:
    """Fast lookup: byte_offset = cache.byte_order[logical_pos]"""
    return cache.logical_to_byte(logical_pos)


def build_sliding_traversal_cache(
    file_manager: FileDataManager,
    projection_transform: ProjectionTransform,
    projection_params: dict,
    traversal_model: "TraversalModel",
    window_start: int,
    window_size: int,
    file_length: int,
    min_window_bytes: Optional[int] = None,
    max_window_bytes: Optional[int] = None,
) -> SlidingTraversalCache:
    """
    Build traversal cache for a sliding window.
    
    Args:
        window_start: Starting byte offset for cache window.
        window_size: Size of cache window in bytes (will be clamped to [min_window_bytes, max_window_bytes]).
        file_length: Total file length (for bounds checking).
        min_window_bytes: Minimum window size (clamps window_size). If None, uses registry default.
        max_window_bytes: Maximum window size (clamps window_size). If None, uses registry default.
    
    Returns:
        SlidingTraversalCache for the specified window.
    """
    if window_size <= 0:
        raise ValueError(f"window_size must be > 0, got {window_size}")
    if file_length <= 0:
        raise ValueError(f"file_length must be > 0, got {file_length}")
    
    # Get window clamping limits from registry if not provided
    if min_window_bytes is None or max_window_bytes is None:
        from registries.playback_config import get_streaming_config
        if min_window_bytes is None:
            min_window_bytes = get_streaming_config('traversal_min_window_bytes')
        if max_window_bytes is None:
            max_window_bytes = get_streaming_config('traversal_max_window_bytes')
    
    # Clamp window_size to registry-driven limits (prevents 786 KB windows)
    window_size_clamped = max(min_window_bytes, min(window_size, max_window_bytes))
    if window_size_clamped != window_size:
        logger.debug(
            f"Window size clamped: {window_size:,} -> {window_size_clamped:,} "
            f"(min={min_window_bytes:,}, max={max_window_bytes:,})"
        )
    
    # Clamp window to file bounds
    window_start_clamped = max(0, min(window_start, file_length - 1))
    window_end = min(window_start_clamped + window_size_clamped, file_length)
    actual_window_size = window_end - window_start_clamped
    
    if actual_window_size <= 0:
        raise ValueError(
            f"Invalid window after clamping: start={window_start_clamped}, "
            f"size={window_size}, file_len={file_length}"
        )
    
    import time
    start_time = time.time()
    
    logger.info(
        "Building sliding traversal cache: "
        f"window=[{window_start_clamped:,}-{window_end:,}], "
        f"file_size={file_length:,} bytes, "
        f"projection={projection_transform.__class__.__name__}, "
        f"traversal={traversal_model.model_id}"
    )
    
    # Build coordinates for window
    coordinates = []
    for i in range(actual_window_size):
        byte_index = window_start_clamped + i
        chunk = file_manager.get_data_slice(byte_index, 1)
        if chunk:
            byte_value = chunk[0]
            x, y = projection_transform.project(byte_index, int(byte_value), projection_params)
            coordinates.append([x, y])
        else:
            coordinates.append([0.0, 0.0])
    
    if not coordinates:
        raise ValueError("No coordinates computed for sliding cache window")
    
    coordinates_arr = np.array(coordinates, dtype=np.float32)
    
    # Geometry density diagnostics (points_per_byte)
    points_per_byte = len(coordinates_arr) / float(actual_window_size)
    if points_per_byte > 1.5:
        logger.warning(
            "High geometry density detected in sliding cache: "
            f"{len(coordinates_arr)} points for {actual_window_size} bytes "
            f"(ratio={points_per_byte:.2f})"
        )
    
    # Build byte_order using traversal model's logic within the window
    byte_order_list = []
    for logical_pos in range(actual_window_size):
        byte_offset_rel = traversal_model.logical_to_byte_offset(
            logical_pos=logical_pos,
            total_bytes=actual_window_size,
            coordinates=coordinates_arr,
            params=projection_params,
        )
        # Convert relative offset to absolute, clamp to window bounds
        byte_offset_abs = window_start_clamped + int(byte_offset_rel)
        if byte_offset_abs < window_start_clamped:
            byte_offset_abs = window_start_clamped
        if byte_offset_abs >= window_end:
            byte_offset_abs = window_end - 1
        byte_order_list.append(byte_offset_abs)
    
    byte_order = np.array(byte_order_list, dtype=np.int64)
    
    # Build reverse map (window-relative)
    reverse_map = np.zeros(actual_window_size, dtype=np.int64)
    for logical_pos, byte_offset_abs in enumerate(byte_order):
        window_relative = byte_offset_abs - window_start_clamped
        if 0 <= window_relative < actual_window_size:
            reverse_map[window_relative] = logical_pos
    
    build_time = time.time() - start_time
    logger.info(
        "Sliding traversal cache build completed: "
        f"window=[{window_start_clamped:,}-{window_end:,}], "
        f"entries={len(byte_order):,}, "
        f"points_per_byte={points_per_byte:.3f}, "
        f"time={build_time:.3f}s"
    )
    
    return SlidingTraversalCache(
        model_id=traversal_model.model_id,
        window_size=actual_window_size,
        window_start=window_start_clamped,
        window_end=window_end,
        byte_order=byte_order,
        reverse_map=reverse_map,
    )


def build_window_for_offset(
    file_manager: FileDataManager,
    projection_transform: ProjectionTransform,
    projection_params: dict,
    traversal_model: "TraversalModel",
    target_offset: int,
    window_size: int,
    file_length: int,
    min_window_bytes: Optional[int] = None,
    max_window_bytes: Optional[int] = None,
) -> SlidingTraversalCache:
    """
    Build traversal cache window centered around target_offset.
    
    Utility function that encapsulates window centering logic and clamping.
    Used by TraversalWorker to build windows on-demand.
    
    Args:
        file_manager: FileDataManager instance
        projection_transform: Projection transform to use
        projection_params: Projection parameters
        traversal_model: Traversal model to apply
        target_offset: Target byte offset (window will be centered around this)
        window_size: Desired window size in bytes (will be clamped)
        file_length: Total file length
        min_window_bytes: Minimum window size (if None, uses registry default)
        max_window_bytes: Maximum window size (if None, uses registry default)
    
    Returns:
        SlidingTraversalCache for window centered around target_offset
    """
    if target_offset < 0 or target_offset >= file_length:
        raise ValueError(
            f"target_offset {target_offset} out of range [0, {file_length-1}]"
        )
    
    # Get window clamping limits from registry if not provided
    if min_window_bytes is None or max_window_bytes is None:
        from registries.playback_config import get_streaming_config
        if min_window_bytes is None:
            min_window_bytes = get_streaming_config('traversal_min_window_bytes')
        if max_window_bytes is None:
            max_window_bytes = get_streaming_config('traversal_max_window_bytes')
    
    # Clamp window_size to registry-driven limits
    window_size_clamped = max(min_window_bytes, min(window_size, max_window_bytes))
    
    # Center window around target_offset
    window_start = max(0, target_offset - window_size_clamped // 2)
    # Ensure window doesn't exceed file bounds
    window_start = min(window_start, file_length - window_size_clamped)
    window_start = max(0, window_start)  # Final clamp to 0
    
    logger.debug(
        f"build_window_for_offset: target={target_offset:,}, "
        f"window_size={window_size:,} (clamped to {window_size_clamped:,}), "
        f"window_start={window_start:,}"
    )
    
    return build_sliding_traversal_cache(
        file_manager=file_manager,
        projection_transform=projection_transform,
        projection_params=projection_params,
        traversal_model=traversal_model,
        window_start=window_start,
        window_size=window_size_clamped,
        file_length=file_length,
        min_window_bytes=min_window_bytes,
        max_window_bytes=max_window_bytes,
    )
