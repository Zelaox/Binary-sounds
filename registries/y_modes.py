"""
Y-axis modes: Byte value histogram strategies
"""

from typing import Dict, Callable
import numpy as np
from core.true_byte_waterfall_engine import Y_MODES


def byte_value_0_255(x_bins: np.ndarray, params: dict) -> np.ndarray:
    """
    Classic binary waterfall: 256 rows = byte values 0-255.
    
    Params:
        (none required)
    
    Returns:
        np.ndarray: Shape (256, n_bins) - histogram matrix
            row[i] = frequency of byte value i in each bin
    """
    if x_bins.size == 0:
        return np.zeros((256, 0), dtype=np.uint32)
    
    n_bins = x_bins.shape[0]
    hist_matrix = np.zeros((256, n_bins), dtype=np.uint32)
    
    # Vectorized: bincount per bin
    for bin_idx in range(n_bins):
        bin_bytes = x_bins[bin_idx]
        # Remove padding zeros for accurate counts
        non_zero_mask = bin_bytes > 0
        if non_zero_mask.any():
            actual_bytes = bin_bytes[non_zero_mask]
        else:
            # Empty bin or all zeros
            actual_bytes = bin_bytes
        
        counts = np.bincount(actual_bytes, minlength=256)
        hist_matrix[:, bin_idx] = counts
    
    return hist_matrix


def register_y_modes():
    """Register all Y-axis modes."""
    Y_MODES['byte_value_0_255'] = byte_value_0_255
