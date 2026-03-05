"""
PCM Diagnostics
Deterministic geometry-driven audio verification helpers.

These helpers are optional and are not used in the main application flow.
They provide metrics to confirm that different projection types produce
distinct, geometry-driven audio behaviours.
"""

from typing import Dict, Any, List, Tuple

import numpy as np

from core.file_data_manager import FileDataManager
from core.pcm_audio_engine import PCMAudioConfig, generate_pcm_audio
from core.transform_registry import get_audio_param_schema
from registries.traversal_models import get_traversal_model
from core.projection_transforms import PROJECTION_TRANSFORMS
from core.traversal_cache import TraversalCache


def analyze_projection_audio(
    file_manager: FileDataManager,
    projection_type: str,
    projection_params: dict,
    transform_params: dict,
    sample_rate: int = 44100,
    num_bytes: int = 2048,
    chunk_size: int = 512,
) -> Dict[str, Any]:
    """
    Generate a short PCM excerpt for a given projection type and return
    simple deterministic metrics for inspection.

    This is intended for manual verification and debugging.
    """
    data_len = min(num_bytes, file_manager.get_data_length())
    cfg = PCMAudioConfig(
        sample_rate=sample_rate,
        transform_params=transform_params,
        projection_type=projection_type,
        projection_params=projection_params,
        chunk_size=chunk_size,
    )

    samples = generate_pcm_audio(
        file_manager=file_manager,
        start_offset=0,
        num_bytes=data_len,
        cfg=cfg,
    )

    if samples.ndim == 2 and samples.shape[1] == 2:
        left = samples[:, 0].astype(np.float64)
        right = samples[:, 1].astype(np.float64)
    else:
        left = samples.astype(np.float64)
        right = left

    # Basic metrics
    metrics: Dict[str, Any] = {}
    for channel_name, channel in (("left", left), ("right", right)):
        if channel.size == 0:
            metrics[f"{channel_name}_rms"] = 0.0
            metrics[f"{channel_name}_min"] = 0
            metrics[f"{channel_name}_max"] = 0
            continue
        metrics[f"{channel_name}_rms"] = float(np.sqrt(np.mean((channel / 32768.0) ** 2)))
        metrics[f"{channel_name}_min"] = int(channel.min())
        metrics[f"{channel_name}_max"] = int(channel.max())

    # Simple stereo correlation metric
    if left.size > 0 and right.size > 0:
        l_norm = (left - left.mean()) / (left.std() or 1.0)
        r_norm = (right - right.mean()) / (right.std() or 1.0)
        corr = float(np.clip(np.mean(l_norm * r_norm), -1.0, 1.0))
    else:
        corr = 0.0
    metrics["stereo_correlation"] = corr

    # Note: variation_energy stats would require access to Geometry objects during generation.
    # For now, this is a simple metrics function. Extended diagnostics could track variation_energy
    # if needed for debugging (e.g., mean/max variation_energy per transform).

    return metrics


def dump_audio_param_schema(transform_id: str) -> Dict[str, Any]:
    """
    Return the raw audio parameter schema for a given transform_id.

    This is a thin wrapper around the unified registry to make it easy to
    inspect the effective, validated parameter surface for geometry-driven
    audio.
    """
    schema = get_audio_param_schema(transform_id)
    # Return as plain dict for printing / inspection by callers
    return schema


def compare_projection_audio(
    file_manager: FileDataManager,
    transform_ids: List[str],
    projection_params: dict,
    transform_params: dict,
    sample_rate: int = 44100,
    num_bytes: int = 2048,
    chunk_size: int = 512,
) -> Dict[str, Dict[str, Any]]:
    """
    Generate short PCM excerpts for multiple transform_ids using the same
    bytes and basic params, and return metrics per transform.

    This is useful to confirm that different projections + geometry-driven
    audio actually produce distinct sonic fingerprints.
    """
    results: Dict[str, Dict[str, Any]] = {}
    for t_id in transform_ids:
        metrics = analyze_projection_audio(
            file_manager=file_manager,
            projection_type=t_id,
            projection_params=projection_params,
            transform_params=transform_params,
            sample_rate=sample_rate,
            num_bytes=num_bytes,
            chunk_size=chunk_size,
        )
        results[t_id] = metrics
    return results


def sample_traversal_mapping(
    file_manager: FileDataManager,
    projection_type: str,
    projection_params: dict,
    traversal_model_id: str,
    traversal_params: dict,
    num_bytes: int = 2048,
    sample_step: int = 256,
) -> Dict[str, Any]:
    """
    Sample traversal mapping for diagnostics.

    Returns a dict with:
      - 'model_id'
      - 'projection_type'
      - 'samples': List[(logical_pos, byte_offset)]
    """
    if projection_type not in PROJECTION_TRANSFORMS:
        raise KeyError(f"Unknown projection_type '{projection_type}'")

    projection = PROJECTION_TRANSFORMS[projection_type]
    traversal_model = get_traversal_model(traversal_model_id)

    data_len = min(num_bytes, file_manager.get_data_length())
    if data_len <= 0:
        raise ValueError("File has no data for traversal diagnostics")

    # Build coordinates for first data_len bytes
    coords: List[Tuple[float, float]] = []
    for i in range(data_len):
        chunk = file_manager.get_data_slice(i, 1)
        if not chunk:
            break
        b = chunk[0]
        x, y = projection.project(i, int(b), projection_params)
        coords.append((x, y))

    if not coords:
        raise RuntimeError("No coordinates generated for traversal diagnostics")

    coordinates = np.array(coords, dtype=np.float32)
    merged_params = {**projection_params, **(traversal_params or {})}

    # Sample mapping every sample_step logical positions
    samples: List[Tuple[int, int]] = []
    for logical_pos in range(0, data_len, sample_step):
        byte_offset = traversal_model.logical_to_byte_offset(
            logical_pos,
            data_len,
            coordinates,
            merged_params,
        )
        samples.append((logical_pos, int(byte_offset)))

    return {
        "model_id": traversal_model_id,
        "projection_type": projection_type,
        "samples": samples,
    }


def build_traversal_cache_preview(
    file_manager: FileDataManager,
    projection_type: str,
    projection_params: dict,
    traversal_model_id: str,
    traversal_params: dict,
    num_bytes: int = 2048,
) -> TraversalCache:
    """
    Build a small traversal cache for diagnostics and playhead debugging.

    This mirrors the playhead cache logic but is safe to call from tests
    and tooling without touching the UI.
    """
    if projection_type not in PROJECTION_TRANSFORMS:
        raise KeyError(f"Unknown projection_type '{projection_type}'")

    projection = PROJECTION_TRANSFORMS[projection_type]
    traversal_model = get_traversal_model(traversal_model_id)

    data_len = min(num_bytes, file_manager.get_data_length())
    if data_len <= 0:
        raise ValueError("File has no data for traversal cache diagnostics")

    # Build coordinates
    coords: List[Tuple[float, float]] = []
    for i in range(data_len):
        chunk = file_manager.get_data_slice(i, 1)
        if not chunk:
            break
        b = chunk[0]
        x, y = projection.project(i, int(b), projection_params)
        coords.append((x, y))

    if not coords:
        raise RuntimeError("No coordinates generated for traversal cache diagnostics")

    coordinates = np.array(coords, dtype=np.float32)
    merged_params = {**projection_params, **(traversal_params or {})}

    # Build byte_order by calling traversal model once per logical position.
    # num_bytes is small for diagnostics, so this is acceptable.
    byte_order = np.zeros(data_len, dtype=np.int64)
    for logical_pos in range(data_len):
        byte_offset = traversal_model.logical_to_byte_offset(
            logical_pos,
            data_len,
            coordinates,
            merged_params,
        )
        byte_order[logical_pos] = int(byte_offset)

    # Reverse map: original byte -> logical_pos
    reverse_map = np.zeros(data_len, dtype=np.int64)
    for logical_pos, byte_offset in enumerate(byte_order):
        if 0 <= byte_offset < data_len:
            reverse_map[byte_offset] = logical_pos

    return TraversalCache(
        model_id=traversal_model_id,
        byte_order=byte_order,
        reverse_map=reverse_map,
    )

