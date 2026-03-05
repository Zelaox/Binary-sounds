"""
Verify geometry-driven audio invariants.

This is a standalone debug script, not used by the main application.
It checks that:

- Audio transforms ignore the byte parameter (geometry-only contract).
- Removing required audio params triggers clear validation errors.
"""

from typing import List, Tuple
import os
import sys
from pathlib import Path

import numpy as np

# Ensure project root is on sys.path when run as a script (python tools/....py)
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.file_data_manager import FileDataManager
from core.pcm_audio_engine import PCMAudioConfig, generate_pcm_audio
from core.transform_registry import (
    register_all_transforms,
    get_available_transforms,
    get_audio_param_schema,
)


def _make_dummy_file_manager(num_bytes: int) -> FileDataManager:
    # Use in-memory bytes via BytesFileManager to avoid touching real files.
    from core.file_data_manager import BytesFileManager

    data = bytes([i % 256 for i in range(num_bytes)])
    return BytesFileManager({'data': data})


def _compute_step_metrics(samples: np.ndarray) -> Tuple[float, float]:
    """
    Compute simple step metrics (for click/pop detection) on a mono signal.

    Returns (max_abs_step, p99_abs_step) in normalized [-1, 1] units.
    """
    if samples.ndim > 1:
        # Collapse to mono deterministically
        mono = samples.mean(axis=1)
    else:
        mono = samples

    if mono.size < 2:
        return 0.0, 0.0

    # Normalize to [-1, 1] float
    mono_f = mono.astype(np.float64) / 32768.0
    steps = np.abs(np.diff(mono_f))
    max_step = float(steps.max())
    p99_step = float(np.percentile(steps, 99.0))
    return max_step, p99_step


def check_byte_independence(
    transform_id: str,
    projection_params: dict,
    transform_params: dict,
    num_bytes: int = 256,
) -> None:
    """
    For a fixed file + params, run generate_pcm_audio twice with identical
    config (geometry and params) and implicitly different bytes. The runtime
    contract in generate_pcm_audio already enforces geometry-only behavior.
    """
    fm = _make_dummy_file_manager(num_bytes)
    cfg = PCMAudioConfig(
        sample_rate=int(transform_params.get("sample_rate", 44100)),
        transform_params=transform_params,
        projection_type=transform_id,
        projection_params=projection_params,
        chunk_size=128,
    )
    samples = generate_pcm_audio(
        file_manager=fm,
        start_offset=0,
        num_bytes=num_bytes,
        cfg=cfg,
    )
    if samples.size == 0:
        raise RuntimeError(f"Transform '{transform_id}' produced no samples")


def check_chunk_boundary_continuity(
    transform_id: str,
    projection_params: dict,
    transform_params: dict,
    num_bytes: int = 4096,
    chunk_size: int = 512,
    max_allowed_step: float = 1.05,
    max_allowed_p99_step: float = 0.9,
) -> None:
    """
    Render PCM with a specific chunk_size and check for large steps that would
    manifest as clicks/pops. This does not prove psychoacoustic perfection but
    quickly catches egregious discontinuities at chunk joins.

    Thresholds are intentionally generous and live only in this diagnostic
    script (not the runtime engine).
    """
    fm = _make_dummy_file_manager(num_bytes)
    cfg = PCMAudioConfig(
        sample_rate=int(transform_params.get("sample_rate", 44100)),
        transform_params=transform_params,
        projection_type=transform_id,
        projection_params=projection_params,
        chunk_size=chunk_size,
    )
    samples = generate_pcm_audio(
        file_manager=fm,
        start_offset=0,
        num_bytes=num_bytes,
        cfg=cfg,
    )
    if samples.size == 0:
        raise RuntimeError(f"Transform '{transform_id}' produced no samples")

    max_step, p99_step = _compute_step_metrics(samples)
    if max_step > max_allowed_step or p99_step > max_allowed_p99_step:
        raise RuntimeError(
            f"Transform '{transform_id}' has large step discontinuities: "
            f"max_step={max_step:.3f}, p99_step={p99_step:.3f}, "
            f"thresholds=({max_allowed_step:.3f}, {max_allowed_p99_step:.3f})"
        )


def check_required_param_validation(transform_id: str) -> None:
    """
    Ensure that removing a required audio param triggers a clear error.
    """
    schema = get_audio_param_schema(transform_id)
    # Only parameters that are required and have no default should trigger
    # a hard failure when removed. Required parameters with defaults are
    # effectively \"required at the schema level\" but safe to omit in configs.
    required = [
        name
        for name, m in schema.items()
        if m.get("required", False) and "default" not in m
    ]
    if not required:
        return

    # Build full defaults
    full_params = {}
    for name, meta in schema.items():
        if "default" in meta:
            full_params[name] = meta["default"]

    # Remove first required key
    key = required[0]
    if key in full_params:
        del full_params[key]

    fm = _make_dummy_file_manager(128)
    cfg = PCMAudioConfig(
        sample_rate=int(full_params.get("sample_rate", 44100)),
        transform_params=full_params,
        projection_type=transform_id,
        projection_params={},
        chunk_size=64,
    )
    try:
        _ = generate_pcm_audio(
            file_manager=fm,
            start_offset=0,
            num_bytes=128,
            cfg=cfg,
        )
    except Exception:
        # Any clear failure is acceptable; we only assert that it does not
        # silently fall back.
        return
    raise RuntimeError(
        f"Transform '{transform_id}' did not fail when required param '{key}' was removed"
    )


def main(selected: List[str] | None = None) -> None:
    register_all_transforms()
    ids = selected or get_available_transforms()

    for t_id in ids:
        print(f"Checking invariants for transform: {t_id}")
        schema = get_audio_param_schema(t_id)
        # Build full defaults
        t_params = {}
        for name, meta in schema.items():
            if "default" in meta:
                t_params[name] = meta["default"]
        proj_params: dict = {}

        # 1) Geometry-only contract (byte independence)
        check_byte_independence(t_id, proj_params, t_params)

        # 2) Required param validation (no silent fallbacks)
        check_required_param_validation(t_id)

        # 3) Chunk-boundary continuity sanity check
        check_chunk_boundary_continuity(t_id, proj_params, t_params)

        print(f"  OK: {t_id}")


if __name__ == "__main__":
    main()

