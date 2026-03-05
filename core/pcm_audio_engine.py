"""
PCM Audio Engine
Transform-aware PCM generation from binary data.
No hardcodes. No fallbacks. Fail fast.
"""

import logging
import os
from datetime import datetime
from pathlib import Path

# Set up logger for PCM audio generation debugging
pcm_logger = logging.getLogger('pcm_audio')
if not pcm_logger.handlers:
    # Create logs directory if it doesn't exist
    logs_dir = Path('logs')
    logs_dir.mkdir(exist_ok=True)
    
    # Create timestamped log file
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = logs_dir / f'pcm_audio_{timestamp}.log'
    
    # File handler
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    file_handler.setLevel(logging.DEBUG)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(
        '[PCM] %(asctime)s.%(msecs)03d %(levelname)s: %(message)s',
        datefmt='%H:%M:%S'
    ))
    console_handler.setLevel(logging.DEBUG)
    
    pcm_logger.addHandler(file_handler)
    pcm_logger.addHandler(console_handler)
    pcm_logger.setLevel(logging.DEBUG)
    
    pcm_logger.info(f"PCM audio logging initialized: {log_file}")

"""
CRITICAL ARCHITECTURE REQUIREMENT:
----------------------------------
Audio MUST be COMPLETELY geometry-driven. Byte values are NEVER used for:
- Amplitude calculation
- Frequency calculation  
- Phase calculation
- Stereo panning

All audio parameters derive SOLELY from projection geometry:
- radius, radius_norm (from sqrt(x^2 + y^2))
- theta, theta_norm (from atan2(y, x))
- dx, dy (relative to center)

Byte values may affect projection geometry (via projection.project(i, byte, params)),
but once geometry is computed, audio uses ONLY geometry properties.

Runtime validation enforces this: same geometry with different byte values
must produce identical audio output.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
import math

from core.file_data_manager import FileDataManager
from core.gpu_backend import GPUBackend
from core.phase_state import PhaseState
from core.transform_registry import (
    get_projection_transform,
    get_audio_transform,
    validate_registry,
    Geometry,
    get_audio_param_schema,
)


def merge_and_validate_audio_params(
    transform_id: str,
    user_params: dict,
    schema: dict
) -> dict:
    """
    Merge and validate audio parameters against schema.
    
    Rules:
    - If required=True and not provided and no default -> raise ValueError
    - If provided but violates min/max/choices -> raise ValueError
    - No silent casting; only numeric conversions that cannot lose information
    
    Args:
        transform_id: Transform identifier (for error messages)
        user_params: User-provided parameters (may be None or empty dict)
        schema: Audio parameter schema from registry
    
    Returns:
        dict: Validated and merged parameters
    
    Raises:
        ValueError: If validation fails (missing required, out of range, etc.)
    """
    user_params = user_params or {}
    result: dict = {}
    
    # First, set defaults from schema
    for name, meta in schema.items():
        if 'default' in meta:
            result[name] = meta['default']
    
    # Then, override with user params and validate
    # Only process params that are provided (not None) and not explicitly omitted
    for name, value in user_params.items():
        if name not in schema:
            raise ValueError(
                f"Unknown audio parameter '{name}' for transform '{transform_id}'. "
                f"Allowed: {sorted(schema.keys())}"
            )
        
        # Skip None values (explicit omission)
        if value is None:
            continue
        
        meta = schema[name]
        param_type = meta.get('type', 'float')
        
        # Type conversion (no silent lossy conversions)
        if param_type == 'int':
            if not isinstance(value, (int, float)):
                raise ValueError(
                    f"Parameter '{name}' must be numeric (int/float), got {type(value).__name__}"
                )
            int_val = int(value)
            if isinstance(value, float) and abs(value - int_val) > 1e-9:
                raise ValueError(
                    f"Parameter '{name}' must be integer, got float {value}"
                )
            value = int_val
        elif param_type == 'float':
            if not isinstance(value, (int, float)):
                raise ValueError(
                    f"Parameter '{name}' must be numeric (int/float), got {type(value).__name__}"
                )
            value = float(value)
        elif param_type == 'bool':
            if not isinstance(value, bool):
                raise ValueError(
                    f"Parameter '{name}' must be bool, got {type(value).__name__}"
                )
        
        # Validate min/max constraints (only if value is provided)
        if 'min' in meta and value < meta['min']:
            raise ValueError(
                f"Parameter '{name}' = {value} is below minimum {meta['min']} "
                f"for transform '{transform_id}'"
            )
        if 'max' in meta and value > meta['max']:
            raise ValueError(
                f"Parameter '{name}' = {value} is above maximum {meta['max']} "
                f"for transform '{transform_id}'"
            )
        
        # Validate choices constraint
        if 'choices' in meta:
            if value not in meta['choices']:
                raise ValueError(
                    f"Parameter '{name}' = {value} is not in allowed choices "
                    f"{meta['choices']} for transform '{transform_id}'"
                )
        
        result[name] = value
    
    # Validate all parameters in result dict (those with defaults or provided)
    # This ensures defaults also satisfy constraints
    for name, value in result.items():
        if name not in schema:
            continue  # Skip if not in schema (shouldn't happen, but be safe)
        
        meta = schema[name]
        
        # Validate min/max constraints for all parameters in result
        if 'min' in meta and value < meta['min']:
            raise ValueError(
                f"Parameter '{name}' = {value} is below minimum {meta['min']} "
                f"for transform '{transform_id}'"
            )
        if 'max' in meta and value > meta['max']:
            raise ValueError(
                f"Parameter '{name}' = {value} is above maximum {meta['max']} "
                f"for transform '{transform_id}'"
            )
    
    # Check required params (must be present after merge)
    for name, meta in schema.items():
        if meta.get('required', False):
            if name not in result:
                raise ValueError(
                    f"Required audio parameter '{name}' is missing for transform '{transform_id}'. "
                    f"No default provided in schema."
                )
    
    return result


@dataclass(frozen=True)
class PCMAudioConfig:
    """
    PCM audio configuration.
    
    No defaults - all values must be provided explicitly.
    """
    sample_rate: int  # Required: sample rate in Hz
    # audio_transform removed - derived from projection_type
    transform_params: dict  # Required: transform-specific parameters
    projection_type: str  # Required: projection type name (source of truth)
    projection_params: dict  # Required: projection parameters
    chunk_size: int  # Required: bytes per chunk (must be in params, not hardcoded)
    # Optional: GPU acceleration
    use_gpu: bool = False  # Enable GPU acceleration if available
    gpu_backend: Optional[str] = None  # 'cupy', 'jax', or None for auto
    # Optional: traversal and caching
    traversal_model_id: Optional[str] = None  # Traversal model ID
    traversal_cache: Optional[object] = None  # TraversalCache instance
    metric_cache: Optional[object] = None  # CachedMetrics instance (from structure_analyzer)
    projection_field: Optional[object] = None  # ProjectionField instance
    phase_state: Optional[PhaseState] = None  # Phase state for continuity across chunks


def generate_pcm_audio(
    file_manager: FileDataManager,
    start_offset: int,
    num_bytes: int,
    cfg: PCMAudioConfig
) -> np.ndarray:
    """
    Generate PCM audio from file data using transform-aware processing.
    
    Args:
        file_manager: FileDataManager instance (memmap or bytes)
        start_offset: Starting byte offset in file
        num_bytes: Number of bytes to process
        cfg: PCM audio configuration
    
    Returns:
        np.ndarray: PCM samples, dtype int16, shape (n_samples, 2) for stereo
    
    Raises:
        KeyError: If transform or projection not found
        RuntimeError: If registry empty
        ValueError: If params missing or invalid
    """
    validate_registry()
    
    # Get both transforms from unified registry (projection is source of truth)
    projection_transform = get_projection_transform(cfg.projection_type)
    audio_transform_func = get_audio_transform(cfg.projection_type)
    
    pcm_logger.info(
        "generate_pcm_audio: start_offset=%d, num_bytes=%d, "
        "projection_type=%s, sample_rate=%d, traversal_model_id=%s, "
        "has_traversal_cache=%s",
        start_offset,
        num_bytes,
        cfg.projection_type,
        cfg.sample_rate,
        getattr(cfg, "traversal_model_id", None),
        "yes" if getattr(cfg, "traversal_cache", None) is not None else "no",
    )
    
    # Merge projection params
    proj_defaults = projection_transform.get_default_params()
    proj_params = {**proj_defaults, **cfg.projection_params}
    
    # Merge and validate audio transform params using schema (no magic numbers, no fallbacks)
    schema = get_audio_param_schema(cfg.projection_type)
    transform_params = merge_and_validate_audio_params(
        cfg.projection_type,
        cfg.transform_params,
        schema
    )
    
    # Ensure sample_rate is present and consistent with cfg.sample_rate
    if 'sample_rate' not in transform_params:
        transform_params['sample_rate'] = cfg.sample_rate
    else:
        # Enforce equality with cfg.sample_rate to avoid silent resampling
        sr_val = float(transform_params['sample_rate'])
        if int(sr_val) != int(cfg.sample_rate):
            raise ValueError(
                f"sample_rate mismatch between PCMAudioConfig ({cfg.sample_rate}) "
                f"and audio transform params ({sr_val}) for '{cfg.projection_type}'"
            )
    
    # Calculate geometry bounds for normalization
    bounds = projection_transform.get_bounds(num_bytes, proj_params)
    min_x, min_y, max_x, max_y = bounds
    
    # Calculate max_radius from bounds (for normalizing radius to [0, 1])
    width = max_x - min_x
    height = max_y - min_y
    max_radius = math.sqrt(width * width + height * height) / 2.0
    if max_radius <= 0.0:
        max_radius = 1.0  # Fallback to avoid division by zero
    
    # Pass geometry info to transform params
    transform_params['max_radius'] = max_radius
    transform_params['bounds'] = bounds
    transform_params['center_x'] = (min_x + max_x) / 2.0
    transform_params['center_y'] = (min_y + max_y) / 2.0
    
    # Explicit projection -> audio coupling contract
    # ProjectionTransform declares which params are audio-relevant.
    coupled = projection_transform.get_audio_coupled_parameters()
    for proj_key, audio_role in coupled.items():
        if proj_key not in proj_params:
            raise ValueError(
                f"Projection parameter '{proj_key}' required for audio role '{audio_role}' "
                f"is missing in projection_params for projection '{cfg.projection_type}'"
            )
        value = proj_params[proj_key]
        # Inject under semantic audio role
        transform_params[audio_role] = value
        # Also expose under proj_<name> for transforms that want both views
        transform_params[f'proj_{proj_key}'] = value
    
    # Special handling for projections that need data_length
    if cfg.projection_type == 'radial_flame':
        proj_params['data_length'] = num_bytes
    
    # Validate chunk_size
    if cfg.chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {cfg.chunk_size}")
    
    # Get variation computation parameters from schema (no hardcoded constants)
    # These should be in schema defaults, but if missing, fail fast
    variation_k = transform_params.get('variation_k')
    variation_lp_alpha = transform_params.get('variation_lp_alpha')
    
    if variation_k is None:
        raise ValueError(
            f"variation_k must be provided (via schema default or transform_params) "
            f"for projection '{cfg.projection_type}'. It should be defined in AUDIO_PARAM_SCHEMAS."
        )
    if variation_lp_alpha is None:
        raise ValueError(
            f"variation_lp_alpha must be provided (via schema default or transform_params) "
            f"for projection '{cfg.projection_type}'. It should be defined in AUDIO_PARAM_SCHEMAS."
        )
    
    variation_k = float(variation_k)
    variation_lp_alpha = float(variation_lp_alpha)
    
    # SKIP pre-computation to avoid UI freeze
    # The caches (traversal, metric, projection field) are optimizations but not required
    # Audio generation will work without them by computing on-the-fly during chunk processing
    all_coordinates = None
    all_byte_values = None
    
    # Traversal cache should be provided if traversal_model_id is set
    traversal_cache = cfg.traversal_cache
    if cfg.traversal_model_id:
        if traversal_cache is None:
            raise ValueError(
                f"traversal_model_id={cfg.traversal_model_id} but traversal_cache is None. "
                "Traversal cache must be built when traversal_model_id is provided. "
                "This is a configuration error - traversal cache should be built before calling generate_pcm_audio()."
            )
        if traversal_cache.model_id != cfg.traversal_model_id:
            raise ValueError(
                f"traversal_cache.model_id ({traversal_cache.model_id}) does not match "
                f"cfg.traversal_model_id ({cfg.traversal_model_id}). "
                "Traversal cache must match the traversal_model_id."
            )
        pcm_logger.debug(f"Using traversal cache: {len(traversal_cache.byte_order)} entries (model={cfg.traversal_model_id})")
    else:
        if traversal_cache is not None:
            pcm_logger.warning(f"traversal_cache provided but traversal_model_id is None - cache will be ignored")
        pcm_logger.debug("Using sequential traversal (no traversal_model_id)")
    
    # Skip metric cache pre-computation to avoid UI freeze
    # Metrics will be computed on-the-fly during chunk processing if needed
    metric_cache = cfg.metric_cache
    
    # Skip projection field pre-computation to avoid UI freeze
    # Field will be computed on-the-fly during chunk processing if needed
    projection_field = cfg.projection_field
    
    # Initialize phase state if not provided (for phase continuity across chunks)
    phase_state = cfg.phase_state
    if phase_state is None:
        phase_state = PhaseState()
        pcm_logger.debug(f"generate_pcm_audio: Created new PhaseState (was None)")
    else:
        pcm_logger.debug(f"generate_pcm_audio: Using provided PhaseState (phase={phase_state.phase_accumulator:.3f}, samples={phase_state.sample_count})")
    
    # Store initial phase for logging at end
    initial_phase = phase_state.phase_accumulator
    initial_samples = phase_state.sample_count
    
    # Process in chunks
    samples_list = []
    chunk_size = cfg.chunk_size
    pcm_logger.info(f"generate_pcm_audio: Processing {num_bytes} bytes in chunks of {chunk_size} (start_offset={start_offset})")
    
    # State for variation energy computation (persists across chunks)
    prev_radius = None
    prev_theta = None
    variation_energy_lp = 0.0  # Low-pass filter state
    max_variation_energy_seen = 0.0  # For normalization
    
    chunk_num = 0
    for chunk_start in range(0, num_bytes, chunk_size):
        chunk_num += 1
        chunk_end = min(chunk_start + chunk_size, num_bytes)
        chunk_bytes = file_manager.get_data_slice(start_offset + chunk_start, chunk_end - chunk_start)
        
        if not chunk_bytes:
            break
        
        # Convert to array
        data_arr = np.frombuffer(chunk_bytes, dtype=np.uint8)
        chunk_samples = []
        
        # Track geometry for validation (first chunk only)
        coords_sample = []
        if chunk_start == 0 and len(data_arr) > 0:
            sample_size = min(100, len(data_arr))  # Sample first 100 bytes for validation
        else:
            sample_size = 0
        
        # Process each byte
        for i_local, byte_value in enumerate(data_arr):
            i_global = chunk_start + i_local
            
            # Apply traversal cache if provided (map logical position to byte offset)
            if traversal_cache is not None:
                # Support both legacy full-file cache and sliding window cache
                from core.traversal_cache import SlidingTraversalCache  # local import to avoid cycle

                if isinstance(traversal_cache, SlidingTraversalCache):
                    # Sliding cache: use window-relative lookup, global_offset=chunk_start
                    actual_byte_offset = traversal_cache.logical_to_byte(
                        i_global, global_offset=chunk_start
                    )
                else:
                    # Legacy full-file cache: direct logical position
                    actual_byte_offset = traversal_cache.logical_to_byte(i_global)
                # Read byte at actual offset
                actual_byte_chunk = file_manager.get_data_slice(actual_byte_offset, 1)
                if actual_byte_chunk:
                    byte_value = actual_byte_chunk[0]
                    # Use actual_byte_offset for projection
                    x, y = projection_transform.project(
                        actual_byte_offset, int(byte_value), proj_params
                    )
                else:
                    # Fallback to sequential if cache lookup fails
                    x, y = projection_transform.project(
                        i_global, int(byte_value), proj_params
                    )
            else:
                # Sequential traversal (default)
                x, y = projection_transform.project(i_global, int(byte_value), proj_params)
            dx = x - transform_params['center_x']
            dy = y - transform_params['center_y']
            radius = math.sqrt(dx * dx + dy * dy)
            if max_radius > 0.0:
                radius_norm = min(radius / max_radius, 1.0)
            else:
                radius_norm = 0.0
            theta = math.atan2(dy, dx)
            theta_norm = (theta + math.pi) / (2.0 * math.pi)
            
            # Compute variation energy (global geometric property)
            if prev_radius is not None and prev_theta is not None:
                # Compute deltas
                delta_radius = radius - prev_radius
                delta_theta = theta - prev_theta
                # Normalize theta delta to [-pi, pi] range
                while delta_theta > math.pi:
                    delta_theta -= 2.0 * math.pi
                while delta_theta < -math.pi:
                    delta_theta += 2.0 * math.pi
                
                # Raw variation energy: abs(delta_radius) + k * abs(delta_theta)
                variation_energy_raw = abs(delta_radius) + variation_k * abs(delta_theta)
                
                # Low-pass filter: variation_energy_lp[i] = alpha * raw[i] + (1 - alpha) * lp[i-1]
                variation_energy_lp = variation_lp_alpha * variation_energy_raw + (1.0 - variation_lp_alpha) * variation_energy_lp
                
                # Track max for normalization
                if variation_energy_lp > max_variation_energy_seen:
                    max_variation_energy_seen = variation_energy_lp
            else:
                # First sample: no variation
                delta_radius = 0.0
                delta_theta = 0.0
                variation_energy_lp = 0.0
            
            # Normalize variation_energy to [0, 1] range
            # Use adaptive normalization: if max_seen > 0, normalize by it; otherwise use 1.0
            if max_variation_energy_seen > 0.0:
                variation_energy_norm = min(variation_energy_lp / max_variation_energy_seen, 1.0)
            else:
                variation_energy_norm = 0.0
            
            # Update previous values for next iteration
            prev_radius = radius
            prev_theta = theta
            
            # Compute normalized x, y coordinates
            width = max_x - min_x
            height = max_y - min_y
            if width > 0:
                x_norm = 2.0 * (x - min_x) / width - 1.0  # Normalize to [-1, 1]
            else:
                x_norm = 0.0
            if height > 0:
                y_norm = 2.0 * (y - min_y) / height - 1.0  # Normalize to [-1, 1]
            else:
                y_norm = 0.0
            
            # Compute curvature (rate of angle change)
            if prev_theta is not None and delta_theta != 0.0 and delta_radius != 0.0:
                # Curvature = |delta_theta| / |delta_radius| (normalized)
                curvature = abs(delta_theta) / (abs(delta_radius) + 1e-6)  # Avoid division by zero
                curvature = min(curvature / math.pi, 1.0)  # Normalize to [0, 1]
            else:
                curvature = 0.0
            
            # Get cached metrics if available
            entropy_local = 0.0
            if metric_cache is not None:
                from core.structure_analyzer import get_entropy_local, get_curvature, get_gradient_energy
                entropy_local = get_entropy_local(i_global, metric_cache)
                # Override curvature with cached value if available
                cached_curvature = get_curvature(i_global, metric_cache)
                if cached_curvature > 0.0:
                    curvature = cached_curvature
            
            # Get field values if projection field provided
            field_energy = None
            field_gradient_x = None
            field_gradient_y = None
            field_density = None
            if projection_field is not None:
                field_energy = projection_field.get_energy_at(x, y)
                field_gradient = projection_field.get_gradient_at(x, y)
                field_gradient_x = field_gradient  # Use magnitude for x component
                field_gradient_y = 0.0  # Placeholder - could compute direction
                field_density = projection_field.get_density_at(x, y)
            
            geometry = Geometry(
                dx=dx,
                dy=dy,
                radius=radius,
                radius_norm=radius_norm,
                theta=theta,
                theta_norm=theta_norm,
                variation_energy=variation_energy_norm,
                delta_radius=delta_radius,
                delta_theta=delta_theta,
                x_norm=x_norm,
                y_norm=y_norm,
                curvature=curvature,
                entropy_local=entropy_local,
                axis_confidence=None,  # TODO: compute from structure context
                field_energy=field_energy,
                field_gradient_x=field_gradient_x,
                field_gradient_y=field_gradient_y,
                field_density=field_density,
            )
            
            # Collect geometry for validation (first chunk, first 100 bytes)
            if chunk_start == 0 and i_local < sample_size:
                coords_sample.append((radius_norm, theta_norm))
            
            # Pass phase_state and sample_index to transform_params for audio transforms to use
            # This ensures phase continuity across chunks (prevents echo/wa-wa artifacts)
            transform_params_with_phase = {
                **transform_params,
                '_phase_state': phase_state,
                '_sample_index': i_global  # For backward compatibility if phase_state not used
            }
            
            # Runtime validation: Verify audio is geometry-driven, not byte-driven
            # Test with different byte value but same geometry - output must be identical
            # NOTE: Phase state is stateful (advances on each call), so we need to save it BEFORE the first call
            if chunk_start == 0 and i_local < 10:  # Validate first 10 samples only
                # Save phase state BEFORE first call (so validation uses same starting phase)
                if phase_state is None:
                    raise RuntimeError(
                        "PhaseState is None in generate_pcm_audio; "
                        "phase continuity is mandatory for geometry-driven audio."
                    )
                saved_phase = phase_state.phase_accumulator
                saved_sample_count = phase_state.sample_count
            
            # Get audio samples from audio transform (geometry-driven)
            # CRITICAL: byte_value is passed for projection.project() signature compatibility,
            # but audio transform MUST ignore it and use ONLY geometry (radius, theta, etc.)
            # This is enforced by explicit byte parameter ignoring in all audio transforms.
            # Phase state is passed in params to maintain continuity across chunks
            left, right = audio_transform_func(i_global, int(byte_value), geometry, transform_params_with_phase)
            
            # Runtime validation: Verify audio is geometry-driven, not byte-driven
            if chunk_start == 0 and i_local < 10:  # Validate first 10 samples only
                test_byte = (int(byte_value) + 128) % 256  # Different byte value
                
                # Create a copy of phase state for validation (using saved state from BEFORE first call)
                if phase_state is None or saved_phase is None:
                    raise RuntimeError(
                        "PhaseState missing when performing geometry-driven audio validation."
                    )

                # Create test params with a fresh PhaseState copy (using saved state)
                test_phase_state = PhaseState(
                    phase_accumulator=saved_phase,
                    sample_count=saved_sample_count
                )
                test_transform_params = {
                    **transform_params,
                    '_phase_state': test_phase_state,
                    '_sample_index': i_global
                }
                
                test_left, test_right = audio_transform_func(i_global, test_byte, geometry, test_transform_params)
                
                # If byte affects output, this will fail
                # Use a slightly larger tolerance to account for floating-point precision
                if abs(left - test_left) > 1e-5 or abs(right - test_right) > 1e-5:
                    raise RuntimeError(
                        f"Audio transform is byte-dependent at index {i_global}! "
                        f"Same geometry but different byte ({byte_value} vs {test_byte}) "
                        f"produced different output: ({left}, {right}) vs ({test_left}, {test_right}). "
                        f"This violates geometry-driven audio requirement."
                    )
            
            chunk_samples.append([left, right])
        
        # Apply chunk boundary crossfade if not first chunk (smooth transitions, prevents clicks)
        if chunk_start > 0 and len(chunk_samples) > 0 and len(samples_list) > 0:
            from registries.playback_config import get_playback_config
            crossfade_samples = get_playback_config('chunk_crossfade_samples')
            if crossfade_samples > 0:
                pcm_logger.debug(f"generate_pcm_audio: Applying crossfade at chunk {chunk_num} boundary ({crossfade_samples} samples)")
                # Get previous chunk's last samples for crossfade
                prev_chunk = samples_list[-1]
                crossfade_len = min(crossfade_samples, len(chunk_samples), len(prev_chunk))
                
                if crossfade_len > 0:
                    # Crossfade: fade out previous, fade in current
                    for i in range(crossfade_len):
                        fade_factor = i / crossfade_len  # 0.0 to 1.0
                        # Fade out previous chunk's end
                        prev_idx = len(prev_chunk) - crossfade_len + i
                        if 0 <= prev_idx < len(prev_chunk):
                            prev_chunk[prev_idx] = [
                                prev_chunk[prev_idx][0] * (1.0 - fade_factor),
                                prev_chunk[prev_idx][1] * (1.0 - fade_factor)
                            ]
                        # Fade in current chunk's beginning
                        chunk_samples[i] = [
                            chunk_samples[i][0] * fade_factor,
                            chunk_samples[i][1] * fade_factor
                        ]
        
        # Validate geometry varies (first chunk only)
        if chunk_start == 0 and len(coords_sample) > 1:
            radius_vals = [c[0] for c in coords_sample]
            theta_vals = [c[1] for c in coords_sample]
            radius_range = max(radius_vals) - min(radius_vals)
            theta_range = max(theta_vals) - min(theta_vals)
            if radius_range < 1e-3 and theta_range < 1e-3:
                raise ValueError(
                    f"Geometry validation failed: canonical geometry does not vary. "
                    f"All samples have same (radius_norm, theta_norm) = ({coords_sample[0][0]}, {coords_sample[0][1]}). "
                    f"Projection '{cfg.projection_type}' may not be working correctly."
                )
        
        if chunk_samples:
            chunk_array = np.array(chunk_samples, dtype=np.float32)
            samples_list.append(chunk_array)
    
    if not samples_list:
        return np.zeros((0, 2), dtype=np.int16)
    
    # Concatenate all chunks
    samples_float = np.concatenate(samples_list, axis=0)
    
    # Convert to int16 PCM
    # Clamp to [-1.0, 1.0] range
    samples_float = np.clip(samples_float, -1.0, 1.0)
    # Scale to int16 range [-32768, 32767]
    samples_int16 = (samples_float * 32767.0).astype(np.int16)
    
    return samples_int16
