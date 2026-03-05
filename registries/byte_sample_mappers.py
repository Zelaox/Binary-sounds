"""
Byte-to-Sample Mapping Registry
Maps byte offsets to audio sample indices and vice versa.
Registry-driven, no hardcodes, no fallbacks.
"""

from typing import Dict, Callable
from core.audio_generation_engine import BYTE_TO_SAMPLE_MAPPERS, SAMPLE_TO_BYTE_MAPPERS


def direct_byte_to_sample_mapper(byte_offset: int, params: dict) -> int:
    """
    Direct 1:1 mapping for direct_byte_to_sample generator.
    
    Args:
        byte_offset: Byte position (0 to len(data)-1)
        params: Generator parameters (unused for direct mapping)
    
    Returns:
        Sample index (same as byte_offset for 1:1 mapping)
    """
    return byte_offset


def direct_sample_to_byte_mapper(sample_index: int, data_len: int, params: dict) -> int:
    """
    Inverse mapping for direct_byte_to_sample generator.
    
    Args:
        sample_index: Sample position (0 to n_samples-1)
        data_len: Total data length in bytes
        params: Generator parameters (unused)
    
    Returns:
        Byte offset (clamped to valid range)
    """
    return min(sample_index, data_len - 1)


def normalized_byte_to_sample_mapper(byte_offset: int, params: dict) -> int:
    """
    1:1 mapping for normalized_float generator (same as direct).
    
    Args:
        byte_offset: Byte position
        params: Generator parameters (unused)
    
    Returns:
        Sample index
    """
    return byte_offset


def normalized_sample_to_byte_mapper(sample_index: int, data_len: int, params: dict) -> int:
    """
    Inverse mapping for normalized_float generator.
    
    Args:
        sample_index: Sample position
        data_len: Total data length in bytes
        params: Generator parameters (unused)
    
    Returns:
        Byte offset (clamped to valid range)
    """
    return min(sample_index, data_len - 1)


def frequency_byte_to_sample_mapper(byte_offset: int, params: dict) -> int:
    """
    Mapping for frequency_based generator.
    
    Uses sample_rate and base_freq to determine samples per byte.
    Formula: samples_per_byte = sample_rate / (base_freq * 256)
    
    Args:
        byte_offset: Byte position
        params: Must contain 'sample_rate' and 'base_freq'
    
    Returns:
        Sample index
    """
    if 'sample_rate' not in params:
        raise ValueError("frequency_byte_to_sample_mapper requires 'sample_rate' in params")
    if 'base_freq' not in params:
        raise ValueError("frequency_byte_to_sample_mapper requires 'base_freq' in params")
    
    sample_rate = float(params['sample_rate'])
    base_freq = float(params['base_freq'])
    
    if sample_rate <= 0 or base_freq <= 0:
        raise ValueError(f"sample_rate and base_freq must be > 0, got {sample_rate}, {base_freq}")
    
    # Calculate samples per byte
    samples_per_byte = sample_rate / (base_freq * 256.0)
    
    return int(byte_offset * samples_per_byte)


def frequency_sample_to_byte_mapper(sample_index: int, data_len: int, params: dict) -> int:
    """
    Inverse mapping for frequency_based generator.
    
    Args:
        sample_index: Sample position
        data_len: Total data length in bytes
        params: Must contain 'sample_rate' and 'base_freq'
    
    Returns:
        Byte offset (clamped to valid range)
    """
    if 'sample_rate' not in params:
        raise ValueError("frequency_sample_to_byte_mapper requires 'sample_rate' in params")
    if 'base_freq' not in params:
        raise ValueError("frequency_sample_to_byte_mapper requires 'base_freq' in params")
    
    sample_rate = float(params['sample_rate'])
    base_freq = float(params['base_freq'])
    
    if sample_rate <= 0 or base_freq <= 0:
        raise ValueError(f"sample_rate and base_freq must be > 0, got {sample_rate}, {base_freq}")
    
    # Calculate samples per byte
    samples_per_byte = sample_rate / (base_freq * 256.0)
    
    if samples_per_byte <= 0:
        return 0
    
    byte_offset = int(sample_index / samples_per_byte)
    return min(byte_offset, data_len - 1)


def entropy_byte_to_sample_mapper(byte_offset: int, params: dict) -> int:
    """
    Mapping for entropy_audio generator.
    
    Uses window_size to process windows. Each window generates samples.
    This is a simplified mapping - assumes each window generates window_size samples.
    
    Args:
        byte_offset: Byte position
        params: Must contain 'window_size'
    
    Returns:
        Sample index (approximate, based on window position)
    """
    if 'window_size' not in params:
        raise ValueError("entropy_byte_to_sample_mapper requires 'window_size' in params")
    
    window_size = int(params['window_size'])
    if window_size <= 0:
        raise ValueError(f"window_size must be > 0, got {window_size}")
    
    # Calculate which window this byte belongs to
    window_index = byte_offset // window_size
    # Each window generates approximately window_size samples
    # This is a simplification - actual entropy audio may generate different amounts
    return window_index * window_size


def entropy_sample_to_byte_mapper(sample_index: int, data_len: int, params: dict) -> int:
    """
    Inverse mapping for entropy_audio generator.
    
    Args:
        sample_index: Sample position
        data_len: Total data length in bytes
        params: Must contain 'window_size'
    
    Returns:
        Byte offset (clamped to valid range)
    """
    if 'window_size' not in params:
        raise ValueError("entropy_sample_to_byte_mapper requires 'window_size' in params")
    
    window_size = int(params['window_size'])
    if window_size <= 0:
        raise ValueError(f"window_size must be > 0, got {window_size}")
    
    # Reverse calculation: sample_index -> window_index -> byte_offset
    # Assuming each window generates window_size samples
    window_index = sample_index // window_size
    byte_offset = window_index * window_size
    
    return min(byte_offset, data_len - 1)


def register_byte_sample_mappers():
    """Register all mapper functions in the registries."""
    BYTE_TO_SAMPLE_MAPPERS['direct_byte_to_sample'] = direct_byte_to_sample_mapper
    SAMPLE_TO_BYTE_MAPPERS['direct_byte_to_sample'] = direct_sample_to_byte_mapper
    
    BYTE_TO_SAMPLE_MAPPERS['normalized_float'] = normalized_byte_to_sample_mapper
    SAMPLE_TO_BYTE_MAPPERS['normalized_float'] = normalized_sample_to_byte_mapper
    
    BYTE_TO_SAMPLE_MAPPERS['frequency_based'] = frequency_byte_to_sample_mapper
    SAMPLE_TO_BYTE_MAPPERS['frequency_based'] = frequency_sample_to_byte_mapper
    
    BYTE_TO_SAMPLE_MAPPERS['entropy_audio'] = entropy_byte_to_sample_mapper
    SAMPLE_TO_BYTE_MAPPERS['entropy_audio'] = entropy_sample_to_byte_mapper
