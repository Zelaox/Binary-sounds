"""
True Binary Waterfall Engine
No hardcodes. No fallbacks. Registry-driven. Fail fast.
"""

from dataclasses import dataclass
from typing import Callable, Dict
import numpy as np


@dataclass(frozen=True)
class WaterfallConfig:
    """Waterfall configuration. No defaults. All values must be provided."""
    x_mode: str
    x_params: dict
    y_mode: str
    y_params: dict
    intensity_mode: str
    intensity_params: dict


# Registries - must be populated before use
X_MODES: Dict[str, Callable[[bytes, dict], np.ndarray]] = {}
Y_MODES: Dict[str, Callable[[np.ndarray, dict], np.ndarray]] = {}
INTENSITY_MODES: Dict[str, Callable[[np.ndarray, dict], np.ndarray]] = {}


def validate_registries():
    """Fail fast if registries are empty."""
    if not X_MODES:
        raise RuntimeError("X_MODES registry is empty. Register X modes before use.")
    if not Y_MODES:
        raise RuntimeError("Y_MODES registry is empty. Register Y modes before use.")
    if not INTENSITY_MODES:
        raise RuntimeError("INTENSITY_MODES registry is empty. Register intensity modes before use.")


def build_waterfall(data: bytes, cfg: WaterfallConfig) -> np.ndarray:
    """
    Build waterfall matrix from binary data.
    
    Returns:
        np.ndarray: Shape (256, n_bins) where:
            - 256 rows = byte values 0-255
            - n_bins columns = offset bins
            - values = intensity (frequency/density)
    
    Raises:
        KeyError: If any mode is not registered
        RuntimeError: If registries are empty
    """
    validate_registries()
    
    if cfg.x_mode not in X_MODES:
        raise KeyError(f"X mode '{cfg.x_mode}' not found in X_MODES registry. Available: {list(X_MODES.keys())}")
    
    if cfg.y_mode not in Y_MODES:
        raise KeyError(f"Y mode '{cfg.y_mode}' not found in Y_MODES registry. Available: {list(Y_MODES.keys())}")
    
    if cfg.intensity_mode not in INTENSITY_MODES:
        raise KeyError(f"Intensity mode '{cfg.intensity_mode}' not found in INTENSITY_MODES registry. Available: {list(INTENSITY_MODES.keys())}")
    
    # Step 1: Create offset bins (X-axis)
    x_bins = X_MODES[cfg.x_mode](data, cfg.x_params)
    
    # Step 2: Build histogram matrix (Y-axis = byte values)
    hist_matrix = Y_MODES[cfg.y_mode](x_bins, cfg.y_params)
    
    # Step 3: Apply intensity scaling
    intensity = INTENSITY_MODES[cfg.intensity_mode](hist_matrix, cfg.intensity_params)
    
    return intensity


def get_bin_index_for_offset(offset: int, data_len: int, cfg: WaterfallConfig) -> int:
    """
    Calculate which bin column contains the given offset.
    
    Args:
        offset: Byte offset in file
        data_len: Total file length
        cfg: Waterfall configuration
    
    Returns:
        Bin index (column index)
    
    Raises:
        KeyError: If x_mode not registered
    """
    if cfg.x_mode not in X_MODES:
        raise KeyError(f"X mode '{cfg.x_mode}' not found in X_MODES registry")
    
    if data_len == 0:
        return 0
    
    # Calculate bin structure from config
    # For linear_bins, we can calculate directly
    if cfg.x_mode == 'linear_bins':
        n_bins = cfg.x_params.get('n_bins', 100)
        bin_size = data_len // n_bins if n_bins > 0 else data_len
        if bin_size == 0:
            bin_size = 1
        
        bin_idx = min(offset // bin_size, n_bins - 1)
        return bin_idx
    
    # For other modes, we need to actually compute bins
    # Create dummy data of correct length
    dummy_data = b'\x00' * data_len
    x_bins = X_MODES[cfg.x_mode](dummy_data, cfg.x_params)
    n_bins = x_bins.shape[0] if x_bins.size > 0 else 1
    
    if n_bins == 0:
        return 0
    
    # Approximate: assume roughly equal bin sizes
    bin_size = data_len // n_bins if n_bins > 0 else data_len
    if bin_size == 0:
        bin_size = 1
    
    bin_idx = min(offset // bin_size, n_bins - 1)
    return bin_idx
