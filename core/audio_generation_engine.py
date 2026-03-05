"""
Audio Generation Engine
Registry-driven PCM audio generation from binary data.
No hardcodes. No fallbacks. Fail fast.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Optional
import numpy as np


@dataclass(frozen=True)
class AudioConfig:
    """
    Audio generation configuration.
    
    No defaults: all values must be provided explicitly.
    """
    generator: str  # Generator name from AUDIO_GENERATORS registry
    generator_params: dict  # Generator-specific parameters (no defaults)
    
    # Transform-aware audio fields
    use_transform_audio: bool = True  # Enable transform-aware mode (default: True - raw byte playback disabled)
    # audio_transform removed - derived from projection_type
    transform_params: Optional[dict] = None  # Transform-specific parameters (will be populated from projection settings if None)


# Registry - must be populated before use
AUDIO_GENERATORS: Dict[str, Callable[[bytes, dict], np.ndarray]] = {}

# Byte-to-sample mapping registries - must be populated before use
BYTE_TO_SAMPLE_MAPPERS: Dict[str, Callable[[int, dict], int]] = {}
SAMPLE_TO_BYTE_MAPPERS: Dict[str, Callable[[int, int, dict], int]] = {}


def validate_audio_generators():
    """Fail fast if registry is empty."""
    if not AUDIO_GENERATORS:
        raise RuntimeError(
            "AUDIO_GENERATORS registry is empty. Register audio generators before use."
        )


def validate_audio_mappers():
    """Fail fast if mapper registries are incomplete."""
    if not BYTE_TO_SAMPLE_MAPPERS:
        raise RuntimeError(
            "BYTE_TO_SAMPLE_MAPPERS registry is empty. Register mapper functions before use."
        )
    if not SAMPLE_TO_BYTE_MAPPERS:
        raise RuntimeError(
            "SAMPLE_TO_BYTE_MAPPERS registry is empty. Register mapper functions before use."
        )
    
    # Validate each generator has corresponding mappers
    for generator_name in AUDIO_GENERATORS.keys():
        if generator_name not in BYTE_TO_SAMPLE_MAPPERS:
            raise RuntimeError(
                f"Audio generator '{generator_name}' missing byte-to-sample mapper. "
                f"Register mapper in BYTE_TO_SAMPLE_MAPPERS registry."
            )
        if generator_name not in SAMPLE_TO_BYTE_MAPPERS:
            raise RuntimeError(
                f"Audio generator '{generator_name}' missing sample-to-byte mapper. "
                f"Register mapper in SAMPLE_TO_BYTE_MAPPERS registry."
            )


def generate_audio(data: bytes, cfg: AudioConfig) -> np.ndarray:
    """
    Generate PCM audio from binary data.
    
    Args:
        data: Raw binary data
        cfg: Audio configuration
    
    Returns:
        np.ndarray: PCM samples, dtype int16, shape (n_samples,)
    
    Raises:
        KeyError: If generator is not registered
        RuntimeError: If registry is empty
        ValueError: If generator raises ValueError (e.g., missing params)
    """
    validate_audio_generators()
    
    if cfg.generator not in AUDIO_GENERATORS:
        raise KeyError(
            f"Audio generator '{cfg.generator}' not found in AUDIO_GENERATORS registry. "
            f"Available: {list(AUDIO_GENERATORS.keys())}"
        )
    
    generator_func = AUDIO_GENERATORS[cfg.generator]
    
    try:
        samples = generator_func(data, cfg.generator_params)
        
        # Validate output
        if not isinstance(samples, np.ndarray):
            raise ValueError(f"Generator '{cfg.generator}' did not return numpy array")
        
        if samples.dtype != np.int16:
            raise ValueError(
                f"Generator '{cfg.generator}' returned dtype {samples.dtype}, "
                f"expected int16"
            )
        
        if samples.ndim != 1:
            raise ValueError(
                f"Generator '{cfg.generator}' returned {samples.ndim}D array, "
                f"expected 1D"
            )
        
        return samples
    except KeyError as e:
        # Re-raise KeyError from generator (missing param)
        raise ValueError(f"Generator '{cfg.generator}' missing required parameter: {e}") from e
    except Exception as e:
        raise ValueError(f"Generator '{cfg.generator}' failed: {e}") from e
