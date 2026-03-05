"""
Audio Generator Registry
PCM audio generation from binary data.
"""

from typing import Dict, Callable
import numpy as np
from core.audio_generation_engine import AUDIO_GENERATORS


def direct_byte_to_sample(data: bytes, params: dict) -> np.ndarray:
    """
    Direct byte-to-sample mapping.
    
    Maps: byte (0-255) → sample (-32768 to 32767)
    Formula: sample = int((byte - 128) * 256)
    
    Params:
        sample_rate: int - Sample rate (required, e.g., 44100)
    
    Returns:
        np.ndarray: PCM samples, dtype int16, shape (len(data),)
    """
    if 'sample_rate' not in params:
        raise ValueError("direct_byte_to_sample requires 'sample_rate' in params")
    
    sample_rate = int(params['sample_rate'])
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    
    if len(data) == 0:
        return np.array([], dtype=np.int16)
    
    # Convert bytes to int16 samples: (byte - 128) * 256
    samples = ((np.frombuffer(data, dtype=np.uint8).astype(np.int32) - 128) * 256).astype(np.int16)
    
    return samples


def normalized_float(data: bytes, params: dict) -> np.ndarray:
    """
    Normalized float mapping with amplitude control.
    
    Maps: byte → float [-1.0, 1.0] → int16
    Formula: float_val = (byte / 255.0) * 2.0 - 1.0, then scale by amplitude
    
    Params:
        sample_rate: int - Sample rate (required)
        amplitude: float - Amplitude multiplier (0.0-1.0, required)
    
    Returns:
        np.ndarray: PCM samples, dtype int16
    """
    if 'sample_rate' not in params:
        raise ValueError("normalized_float requires 'sample_rate' in params")
    if 'amplitude' not in params:
        raise ValueError("normalized_float requires 'amplitude' in params")
    
    sample_rate = int(params['sample_rate'])
    amplitude = float(params['amplitude'])
    
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if not (0.0 <= amplitude <= 1.0):
        raise ValueError(f"amplitude must be in [0.0, 1.0], got {amplitude}")
    
    if len(data) == 0:
        return np.array([], dtype=np.int16)
    
    # Normalize to [-1.0, 1.0]
    bytes_arr = np.frombuffer(data, dtype=np.uint8).astype(np.float32)
    normalized = (bytes_arr / 255.0) * 2.0 - 1.0
    
    # Apply amplitude
    normalized *= amplitude
    
    # Convert to int16
    samples = (normalized * 32767.0).astype(np.int16)
    
    return samples


def frequency_based(data: bytes, params: dict) -> np.ndarray:
    """
    Frequency-based mapping: each byte becomes a frequency.
    
    Params:
        sample_rate: int - Sample rate (required)
        base_freq: float - Base frequency in Hz (required, e.g., 440.0)
    
    Returns:
        np.ndarray: PCM samples, dtype int16
    """
    if 'sample_rate' not in params:
        raise ValueError("frequency_based requires 'sample_rate' in params")
    if 'base_freq' not in params:
        raise ValueError("frequency_based requires 'base_freq' in params")
    
    sample_rate = int(params['sample_rate'])
    base_freq = float(params['base_freq'])
    
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if base_freq <= 0:
        raise ValueError(f"base_freq must be > 0, got {base_freq}")
    
    if len(data) == 0:
        return np.array([], dtype=np.int16)
    
    # Each byte becomes a frequency: freq = base_freq * (1 + byte / 255.0)
    bytes_arr = np.frombuffer(data, dtype=np.uint8)
    frequencies = base_freq * (1.0 + bytes_arr.astype(np.float32) / 255.0)
    
    # Generate sine waves: one sample per byte
    # Duration per sample: 1 / sample_rate seconds
    t = np.arange(len(data), dtype=np.float32) / float(sample_rate)
    
    # Phase accumulation for frequency modulation
    phase = np.cumsum(2.0 * np.pi * frequencies / float(sample_rate))
    
    # Generate samples
    samples = (np.sin(phase) * 32767.0 * 0.5).astype(np.int16)
    
    return samples


def entropy_audio(data: bytes, params: dict) -> np.ndarray:
    """
    Entropy-based audio: local entropy per window maps to amplitude.
    
    Params:
        sample_rate: int - Sample rate (required)
        window_size: int - Window size for entropy calculation (required, e.g., 256)
    
    Returns:
        np.ndarray: PCM samples, dtype int16
    """
    if 'sample_rate' not in params:
        raise ValueError("entropy_audio requires 'sample_rate' in params")
    if 'window_size' not in params:
        raise ValueError("entropy_audio requires 'window_size' in params")
    
    sample_rate = int(params['sample_rate'])
    window_size = int(params['window_size'])
    
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if window_size <= 0:
        raise ValueError(f"window_size must be > 0, got {window_size}")
    
    if len(data) == 0:
        return np.array([], dtype=np.int16)
    
    bytes_arr = np.frombuffer(data, dtype=np.uint8)
    
    def calculate_entropy(window):
        """Calculate Shannon entropy of a byte window."""
        if len(window) == 0:
            return 0.0
        counts = np.bincount(window, minlength=256)
        probs = counts[counts > 0] / len(window)
        return -np.sum(probs * np.log2(probs + 1e-10))
    
    # Calculate entropy for each window
    n_windows = (len(bytes_arr) + window_size - 1) // window_size
    entropies = np.zeros(n_windows, dtype=np.float32)
    
    for i in range(n_windows):
        start = i * window_size
        end = min(start + window_size, len(bytes_arr))
        window = bytes_arr[start:end]
        entropies[i] = calculate_entropy(window)
    
    # Normalize entropy to [0, 1]
    if entropies.max() > entropies.min():
        entropies = (entropies - entropies.min()) / (entropies.max() - entropies.min())
    
    # Map to audio: entropy → amplitude → sine wave
    # Repeat each entropy value for window_size samples
    samples_per_window = window_size
    n_samples = n_windows * samples_per_window
    
    # Generate sine wave with frequency based on entropy
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    base_freq = 440.0
    freq_mod = 1.0 + entropies.repeat(samples_per_window)[:n_samples]
    phase = np.cumsum(2.0 * np.pi * base_freq * freq_mod / float(sample_rate))
    
    # Amplitude also modulated by entropy
    amplitude = entropies.repeat(samples_per_window)[:n_samples]
    samples = (np.sin(phase) * amplitude * 32767.0).astype(np.int16)
    
    return samples


def register_audio_generators():
    """Register all audio generators."""
    AUDIO_GENERATORS['direct_byte_to_sample'] = direct_byte_to_sample
    AUDIO_GENERATORS['normalized_float'] = normalized_float
    AUDIO_GENERATORS['frequency_based'] = frequency_based
    AUDIO_GENERATORS['entropy_audio'] = entropy_audio
