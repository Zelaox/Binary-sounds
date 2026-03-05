"""
X-axis modes: Offset binning strategies
"""

from typing import Dict, Callable
import numpy as np
from core.true_byte_waterfall_engine import X_MODES


def linear_bins(data: bytes, params: dict) -> np.ndarray:
    """
    Divide file into N equal-sized offset bins.
    
    Params:
        n_bins: int - Number of bins (required)
    
    Returns:
        np.ndarray: Shape (n_bins, bin_size) - bytes grouped by bin
    """
    if 'n_bins' not in params:
        raise ValueError("linear_bins requires 'n_bins' in params")
    
    n_bins = params['n_bins']
    if n_bins <= 0:
        raise ValueError(f"n_bins must be > 0, got {n_bins}")
    
    data_len = len(data)
    if data_len == 0:
        return np.array([], dtype=np.uint8).reshape(0, 0)
    
    bin_size = data_len // n_bins
    if bin_size == 0:
        bin_size = 1
        n_bins = data_len
    
    # Create bins
    bins = []
    for i in range(n_bins):
        start = i * bin_size
        end = start + bin_size if i < n_bins - 1 else data_len
        bin_bytes = np.frombuffer(data[start:end], dtype=np.uint8)
        bins.append(bin_bytes)
    
    # Pad to equal size (last bin may be shorter)
    max_size = max(len(b) for b in bins) if bins else 0
    if max_size > 0:
        padded_bins = []
        for b in bins:
            if len(b) < max_size:
                pad = np.zeros(max_size - len(b), dtype=np.uint8)
                padded = np.concatenate([b, pad])
            else:
                padded = b
            padded_bins.append(padded)
        return np.array(padded_bins)
    
    return np.array(bins)


def adaptive_entropy_bins(data: bytes, params: dict) -> np.ndarray:
    """
    Dynamic bin sizes based on local entropy.
    Denser bins in high-variation regions.
    
    Params:
        min_bin_size: int - Minimum bin size (default: 64)
        max_bin_size: int - Maximum bin size (default: 4096)
        entropy_threshold: float - Entropy threshold for splitting (default: 0.5)
        target_bins: int - Approximate target number of bins (default: 100)
    
    Returns:
        np.ndarray: Shape (n_bins, bin_size) - bytes grouped by adaptive bins
    """
    min_bin_size = params.get('min_bin_size', 64)
    max_bin_size = params.get('max_bin_size', 4096)
    entropy_threshold = params.get('entropy_threshold', 0.5)
    target_bins = params.get('target_bins', 100)
    
    data_len = len(data)
    if data_len == 0:
        return np.array([], dtype=np.uint8).reshape(0, 0)
    
    data_arr = np.frombuffer(data, dtype=np.uint8)
    
    def calculate_entropy(byte_array):
        """Calculate Shannon entropy of byte array."""
        if len(byte_array) == 0:
            return 0.0
        counts = np.bincount(byte_array, minlength=256)
        probs = counts[counts > 0] / len(byte_array)
        return -np.sum(probs * np.log2(probs))
    
    # Adaptive binning
    bins = []
    i = 0
    
    while i < data_len:
        current_size = min_bin_size
        best_size = current_size
        
        # Try to find optimal bin size
        while i + current_size < data_len and current_size < max_bin_size:
            chunk = data_arr[i:i + current_size]
            entropy = calculate_entropy(chunk)
            
            if entropy > entropy_threshold and current_size < max_bin_size:
                # High entropy - can make bin larger
                best_size = current_size
                current_size = min(current_size * 2, max_bin_size)
            else:
                break
        
        # Use best size found
        end = min(i + best_size, data_len)
        bin_bytes = data_arr[i:end]
        bins.append(bin_bytes)
        i = end
    
    # Limit to target_bins by merging small bins
    if len(bins) > target_bins:
        # Merge strategy: combine adjacent small bins
        merged = []
        current = bins[0]
        for b in bins[1:]:
            if len(merged) < target_bins and len(current) + len(b) <= max_bin_size:
                current = np.concatenate([current, b])
            else:
                merged.append(current)
                current = b
        if len(current) > 0:
            merged.append(current)
        bins = merged
    
    # Pad to equal size
    max_size = max(len(b) for b in bins) if bins else 0
    if max_size > 0:
        padded_bins = []
        for b in bins:
            if len(b) < max_size:
                pad = np.zeros(max_size - len(b), dtype=np.uint8)
                padded = np.concatenate([b, pad])
            else:
                padded = b
            padded_bins.append(padded)
        return np.array(padded_bins)
    
    return np.array(bins)


def register_x_modes():
    """Register all X-axis modes."""
    X_MODES['linear_bins'] = linear_bins
    X_MODES['adaptive_entropy_bins'] = adaptive_entropy_bins
