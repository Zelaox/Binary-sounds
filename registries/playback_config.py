"""
Playback Configuration Registry
Registry-driven playback settings (no hardcodes, no fallbacks).

All playback settings live here with explicit metadata:
- type: 'bool' | 'int'
- default: value used at runtime
- min/max: bounds for numeric values

Code MUST access values via get_playback_config(); it MUST NOT
reach into PLAYBACK_CONFIG directly. This lets us tighten validation
without changing callers.
"""

from typing import Dict, Any, Optional
from dataclasses import dataclass


# Playback configuration registry: key -> metadata
PLAYBACK_CONFIG: Dict[str, Dict[str, Any]] = {
    'deduplication_enabled': {
        'type': 'bool',
        'default': True,
        'label': 'Deduplicate playback channels',
        'description': 'If true, stop any existing playback before starting a new one.',
    },
    'stop_existing_on_start': {
        'type': 'bool',
        'default': True,
        'label': 'Stop existing channel on start',
        'description': 'If true, stop the active channel before playing a new chunk.',
    },
    'chunk_crossfade_samples': {
        'type': 'int',
        'default': 64,
        'min': 0,
        'max': 4096,
        'label': 'Chunk crossfade samples',
        'description': 'Number of samples to crossfade at chunk boundaries to prevent clicks/pops.',
    },
    'playhead_update_threshold_ms': {
        'type': 'int',
        'default': 50,
        'min': 10,
        'max': 500,
        'label': 'Playhead update threshold (ms)',
        'description': 'Minimum time between playhead UI updates to avoid excessive redraws.',
    },
    'phase_continuity_enabled': {
        'type': 'bool',
        'default': True,
        'label': 'Enable phase continuity',
        'description': 'If true, use PhaseState to keep oscillator phase continuous across chunks.',
    },
    'phase_reset_on_seek': {
        'type': 'bool',
        'default': True,
        'label': 'Reset phase on seek',
        'description': 'If true, reset PhaseState when seeking to a new byte offset.',
    },
}

# Streaming playback configuration registry
# All streaming-specific parameters (ring buffer, prebuffering, watermarks, etc.)
STREAMING_PLAYBACK_CONFIG: Dict[str, Dict[str, Any]] = {
    'ringbuffer_seconds': {
        'type': 'float',
        'default': 2.0,
        'min': 0.5,
        'max': 10.0,
        'label': 'Ring buffer size (seconds)',
        'description': 'Total ring buffer size in seconds of audio. Must be power-of-2 samples for efficiency.',
    },
    'prebuffer_seconds': {
        'type': 'float',
        'default': 0.5,
        'min': 0.1,
        'max': 2.0,
        'label': 'Prebuffer duration (seconds)',
        'description': 'Amount of audio to buffer before starting playback (prevents underruns).',
    },
    'audio_blocksize': {
        'type': 'int',
        'default': 1024,
        'min': 256,
        'max': 8192,
        'label': 'Audio block size (samples)',
        'description': 'sounddevice blocksize. Must be power of 2 for efficiency.',
    },
    'pcm_chunk_blocks': {
        'type': 'int',
        'default': 4,
        'min': 1,
        'max': 16,
        'label': 'PCM chunk blocks',
        'description': 'PCM chunk size = audio_blocksize × pcm_chunk_blocks. Ensures block-aligned chunks.',
    },
    'low_watermark_seconds': {
        'type': 'float',
        'default': 0.5,
        'min': 0.1,
        'max': 2.0,
        'label': 'Low watermark (seconds)',
        'description': 'Below this level, worker must quickly fill buffer. Part of triple watermark system.',
    },
    'target_watermark_seconds': {
        'type': 'float',
        'default': 1.0,
        'min': 0.2,
        'max': 5.0,
        'label': 'Target watermark (seconds)',
        'description': 'Steady-state target level. Worker tries to maintain this. Part of triple watermark system.',
    },
    'high_watermark_seconds': {
        'type': 'float',
        'default': 1.5,
        'min': 0.3,
        'max': 8.0,
        'label': 'High watermark (seconds)',
        'description': 'Above this level, worker pauses generation. Part of triple watermark system.',
    },
    'max_underflows_before_stop': {
        'type': 'int',
        'default': 10,
        'min': 1,
        'max': 100,
        'label': 'Max underflows before stop',
        'description': 'Fail fast: stop playback if this many underflows occur.',
    },
    'traversal_base_chunk_bytes': {
        'type': 'int',
        'default': 12288,  # Base chunk size for traversal window calculation
        'min': 4096,
        'max': 65536,
        'label': 'Traversal base chunk (bytes)',
        'description': 'Base chunk size used for traversal cache window calculation. window_size = base_chunk_bytes × multiplier (from traversal model).',
    },
    'traversal_min_window_bytes': {
        'type': 'int',
        'default': 65536,  # 64 KB - production default
        'min': 4096,
        'max': 1048576,  # 1 MB
        'label': 'Traversal min window (bytes)',
        'description': 'Minimum traversal cache window size. Clamps window_size to prevent tiny windows.',
    },
    'traversal_max_window_bytes': {
        'type': 'int',
        'default': 262144,  # 256 KB
        'min': 16384,
        'max': 2097152,  # 2 MB
        'label': 'Traversal max window (bytes)',
        'description': 'Maximum traversal cache window size. Clamps window_size to prevent CPU spikes (e.g., 786 KB windows).',
    },
}


def get_playback_config(key: str) -> Any:
    """
    Get playback configuration value.

    Args:
        key: Configuration key

    Returns:
        Configuration value (resolved from metadata default).

    Raises:
        KeyError: If key not found.
        RuntimeError: If metadata is malformed.
    """
    if key not in PLAYBACK_CONFIG:
        raise KeyError(f"Playback config key '{key}' not found in PLAYBACK_CONFIG")

    meta = PLAYBACK_CONFIG[key]
    if 'default' not in meta:
        raise RuntimeError(
            f"Playback config '{key}' is missing a 'default' value in metadata."
        )
    return meta['default']


@dataclass
class StreamingPlaybackConfig:
    """Streaming playback configuration (registry-driven, no hardcodes)."""
    ringbuffer_seconds: float
    prebuffer_seconds: float
    audio_blocksize: int
    pcm_chunk_blocks: int
    low_watermark_seconds: float
    target_watermark_seconds: float
    high_watermark_seconds: float
    max_underflows_before_stop: int
    traversal_base_chunk_bytes: int
    traversal_min_window_bytes: int
    traversal_max_window_bytes: int
    
    def __post_init__(self):
        """Validate watermark ordering and other invariants."""
        if not (self.low_watermark_seconds < self.target_watermark_seconds < self.high_watermark_seconds):
            raise ValueError(
                f"Watermarks must be ordered: low ({self.low_watermark_seconds}) < "
                f"target ({self.target_watermark_seconds}) < high ({self.high_watermark_seconds})"
            )
        if self.high_watermark_seconds > self.ringbuffer_seconds:
            raise ValueError(
                f"high_watermark_seconds ({self.high_watermark_seconds}) must be <= "
                f"ringbuffer_seconds ({self.ringbuffer_seconds})"
            )
        if self.audio_blocksize & (self.audio_blocksize - 1) != 0:
            raise ValueError(f"audio_blocksize must be power of 2, got {self.audio_blocksize}")
        if self.traversal_base_chunk_bytes <= 0:
            raise ValueError(
                f"traversal_base_chunk_bytes must be > 0, got {self.traversal_base_chunk_bytes}"
            )
        if self.traversal_min_window_bytes >= self.traversal_max_window_bytes:
            raise ValueError(
                f"traversal_min_window_bytes ({self.traversal_min_window_bytes}) must be < "
                f"traversal_max_window_bytes ({self.traversal_max_window_bytes})"
            )


def get_streaming_playback_config(profile_id: str = 'default') -> StreamingPlaybackConfig:
    """
    Get streaming playback configuration for profile.
    
    Args:
        profile_id: Profile identifier (currently only 'default' supported)
    
    Returns:
        StreamingPlaybackConfig with all parameters from registry
    
    Raises:
        KeyError: If profile_id not found
        RuntimeError: If registry metadata is malformed
    """
    if profile_id != 'default':
        raise KeyError(f"Streaming playback profile '{profile_id}' not found. Available: ['default']")
    
    # Build config from registry defaults
    return StreamingPlaybackConfig(
        ringbuffer_seconds=get_streaming_config('ringbuffer_seconds'),
        prebuffer_seconds=get_streaming_config('prebuffer_seconds'),
        audio_blocksize=get_streaming_config('audio_blocksize'),
        pcm_chunk_blocks=get_streaming_config('pcm_chunk_blocks'),
        low_watermark_seconds=get_streaming_config('low_watermark_seconds'),
        target_watermark_seconds=get_streaming_config('target_watermark_seconds'),
        high_watermark_seconds=get_streaming_config('high_watermark_seconds'),
        max_underflows_before_stop=get_streaming_config('max_underflows_before_stop'),
        traversal_base_chunk_bytes=get_streaming_config('traversal_base_chunk_bytes'),
        traversal_min_window_bytes=get_streaming_config('traversal_min_window_bytes'),
        traversal_max_window_bytes=get_streaming_config('traversal_max_window_bytes'),
    )


def get_streaming_config(key: str) -> Any:
    """
    Get streaming playback configuration value.
    
    Args:
        key: Configuration key
    
    Returns:
        Configuration value (resolved from metadata default)
    
    Raises:
        KeyError: If key not found
        RuntimeError: If metadata is malformed
    """
    if key not in STREAMING_PLAYBACK_CONFIG:
        raise KeyError(f"Streaming config key '{key}' not found in STREAMING_PLAYBACK_CONFIG")
    
    meta = STREAMING_PLAYBACK_CONFIG[key]
    if 'default' not in meta:
        raise RuntimeError(
            f"Streaming config '{key}' is missing a 'default' value in metadata."
        )
    return meta['default']


def validate_playback_config() -> None:
    """
    Validate playback configuration registry.

    Checks:
    - All required keys are present.
    - Each entry has a type and default.
    - Integer defaults respect min/max when present.
    """
    required_keys = [
        'deduplication_enabled',
        'stop_existing_on_start',
        'chunk_crossfade_samples',
        'playhead_update_threshold_ms',
        'phase_continuity_enabled',
        'phase_reset_on_seek',
    ]

    missing = [k for k in required_keys if k not in PLAYBACK_CONFIG]
    if missing:
        raise RuntimeError(
            "Playback configuration missing required keys: "
            + ", ".join(sorted(missing))
        )

    for key, meta in PLAYBACK_CONFIG.items():
        if 'type' not in meta:
            raise RuntimeError(f"Playback config '{key}' is missing 'type' metadata.")
        if 'default' not in meta:
            raise RuntimeError(f"Playback config '{key}' is missing 'default' metadata.")

        cfg_type = meta['type']
        default = meta['default']

        if cfg_type == 'bool':
            if not isinstance(default, bool):
                raise RuntimeError(
                    f"Playback config '{key}' default must be bool, got {type(default).__name__}"
                )
        elif cfg_type == 'int':
            if not isinstance(default, int):
                raise RuntimeError(
                    f"Playback config '{key}' default must be int, got {type(default).__name__}"
                )
            if 'min' in meta and default < meta['min']:
                raise RuntimeError(
                    f"Playback config '{key}' default {default} is below min {meta['min']}"
                )
            if 'max' in meta and default > meta['max']:
                raise RuntimeError(
                    f"Playback config '{key}' default {default} is above max {meta['max']}"
                )
        else:
            raise RuntimeError(
                f"Playback config '{key}' has unsupported type '{cfg_type}'"
            )


def validate_streaming_playback_config() -> None:
    """
    Validate streaming playback configuration registry.
    
    Checks:
    - All required keys are present.
    - Each entry has a type and default.
    - Numeric defaults respect min/max when present.
    - Watermark ordering is correct.
    """
    required_keys = [
        'ringbuffer_seconds',
        'prebuffer_seconds',
        'audio_blocksize',
        'pcm_chunk_blocks',
        'low_watermark_seconds',
        'target_watermark_seconds',
        'high_watermark_seconds',
        'max_underflows_before_stop',
        'traversal_base_chunk_bytes',
        'traversal_min_window_bytes',
        'traversal_max_window_bytes',
    ]
    
    missing = [k for k in required_keys if k not in STREAMING_PLAYBACK_CONFIG]
    if missing:
        raise RuntimeError(
            "Streaming playback configuration missing required keys: "
            + ", ".join(sorted(missing))
        )
    
    for key, meta in STREAMING_PLAYBACK_CONFIG.items():
        if 'type' not in meta:
            raise RuntimeError(f"Streaming config '{key}' is missing 'type' metadata.")
        if 'default' not in meta:
            raise RuntimeError(f"Streaming config '{key}' is missing 'default' metadata.")
        
        cfg_type = meta['type']
        default = meta['default']
        
        if cfg_type == 'bool':
            if not isinstance(default, bool):
                raise RuntimeError(
                    f"Streaming config '{key}' default must be bool, got {type(default).__name__}"
                )
        elif cfg_type == 'int':
            if not isinstance(default, int):
                raise RuntimeError(
                    f"Streaming config '{key}' default must be int, got {type(default).__name__}"
                )
            if 'min' in meta and default < meta['min']:
                raise RuntimeError(
                    f"Streaming config '{key}' default {default} is below min {meta['min']}"
                )
            if 'max' in meta and default > meta['max']:
                raise RuntimeError(
                    f"Streaming config '{key}' default {default} is above max {meta['max']}"
                )
        elif cfg_type == 'float':
            if not isinstance(default, (int, float)):
                raise RuntimeError(
                    f"Streaming config '{key}' default must be float, got {type(default).__name__}"
                )
            default_float = float(default)
            if 'min' in meta and default_float < meta['min']:
                raise RuntimeError(
                    f"Streaming config '{key}' default {default_float} is below min {meta['min']}"
                )
            if 'max' in meta and default_float > meta['max']:
                raise RuntimeError(
                    f"Streaming config '{key}' default {default_float} is above max {meta['max']}"
                )
        else:
            raise RuntimeError(
                f"Streaming config '{key}' has unsupported type '{cfg_type}'"
            )
    
    # Validate watermark ordering
    low = get_streaming_config('low_watermark_seconds')
    target = get_streaming_config('target_watermark_seconds')
    high = get_streaming_config('high_watermark_seconds')
    ringbuffer = get_streaming_config('ringbuffer_seconds')
    
    if not (low < target < high):
        raise RuntimeError(
            f"Streaming watermarks must be ordered: low ({low}) < target ({target}) < high ({high})"
        )
    if high > ringbuffer:
        raise RuntimeError(
            f"high_watermark_seconds ({high}) must be <= ringbuffer_seconds ({ringbuffer})"
        )
    
    # Validate window clamping
    min_window = get_streaming_config('traversal_min_window_bytes')
    max_window = get_streaming_config('traversal_max_window_bytes')
    if min_window >= max_window:
        raise RuntimeError(
            f"traversal_min_window_bytes ({min_window}) must be < "
            f"traversal_max_window_bytes ({max_window})"
        )
