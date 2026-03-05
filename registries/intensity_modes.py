"""
Intensity modes: Frequency/density scaling strategies
"""

from typing import Dict, Callable
import numpy as np
from core.true_byte_waterfall_engine import INTENSITY_MODES


def raw_count(hist_matrix: np.ndarray, params: dict) -> np.ndarray:
    """
    Intensity = raw count.
    
    Params:
        (none required)
    
    Returns:
        np.ndarray: Same shape as hist_matrix, raw counts
    """
    return hist_matrix.astype(np.float32)


def log_scaled(hist_matrix: np.ndarray, params: dict) -> np.ndarray:
    """
    Intensity = log(count + 1).
    
    Params:
        base: float - Logarithm base (default: 2.0)
    
    Returns:
        np.ndarray: Log-scaled intensity
    """
    base = params.get('base', 2.0)
    return np.log1p(hist_matrix) / np.log(base)


def normalized(hist_matrix: np.ndarray, params: dict) -> np.ndarray:
    """
    Intensity = count / max_in_column.
    
    Params:
        per_column: bool - Normalize per column (default: True)
        global_max: bool - Use global max instead (default: False)
    
    Returns:
        np.ndarray: Normalized intensity [0, 1]
    """
    per_column = params.get('per_column', True)
    global_max = params.get('global_max', False)
    
    if hist_matrix.size == 0:
        return hist_matrix.astype(np.float32)
    
    if global_max:
        max_val = hist_matrix.max()
        if max_val > 0:
            return (hist_matrix / max_val).astype(np.float32)
        return hist_matrix.astype(np.float32)
    
    if per_column:
        # Normalize each column independently
        col_maxs = hist_matrix.max(axis=0, keepdims=True)
        col_maxs = np.where(col_maxs > 0, col_maxs, 1.0)
        return (hist_matrix / col_maxs).astype(np.float32)
    
    # Fallback to global (shouldn't happen with per_column=True default)
    max_val = hist_matrix.max()
    if max_val > 0:
        return (hist_matrix / max_val).astype(np.float32)
    return hist_matrix.astype(np.float32)


def register_intensity_modes():
    """Register all intensity modes."""
    INTENSITY_MODES['raw_count'] = raw_count
    INTENSITY_MODES['log_scaled'] = log_scaled
    INTENSITY_MODES['normalized'] = normalized
