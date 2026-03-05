"""
Run full geometry/audio/traversal diagnostics for the Binary Waterfall stack.

This script is **offline-only** and never used by the UI. It is safe to run
from the project root:

    python tools/run_full_diagnostics.py

It will:
  - Validate playback configuration and traversal model registries.
  - Run geometry-driven audio invariants for all registered transforms.
  - Build small traversal caches for a couple of projections/traversal models
    to ensure mappings are sane.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path when run as a script
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_registry_validations() -> None:
    """Validate core registries that affect audio and traversal."""
    from registries.playback_config import validate_playback_config
    from registries.traversal_models import (
        register_builtin_traversal_models,
        validate_traversal_models,
    )

    print("[diag] Validating playback configuration registry...")
    validate_playback_config()
    print("  OK: playback_config")

    print("[diag] Registering and validating traversal models...")
    register_builtin_traversal_models()
    validate_traversal_models()
    print("  OK: traversal_models")


def _run_audio_invariants() -> None:
    """Run audio invariants for all registered geometry-driven transforms."""
    from tools.verify_geometry_audio_invariants import main as audio_main

    print("[diag] Running geometry-driven audio invariants...")
    audio_main(None)
    print("  OK: geometry/audio invariants")


def _run_traversal_diagnostics() -> None:
    """Build small traversal caches and dump sample mappings."""
    from core.file_data_manager import BytesFileManager
    from core.projection_transforms import register_projection_transforms
    from core.pcm_diagnostics import (
        sample_traversal_mapping,
        build_traversal_cache_preview,
    )

    # Use a tiny synthetic file; real files are not required for structural checks.
    data = bytes([i % 256 for i in range(4096)])
    fm = BytesFileManager({"data": data})

    # Ensure projection registry is populated for diagnostics
    register_projection_transforms()

    projection_type = "linear"
    # Use minimal valid params for LinearProjection
    projection_params: dict = {"width": 256}

    # A small set of traversal models to smoke-test
    traversal_model_ids = [
        "linear_time",
        "radius_time",
        "theta_time",
        "spiral_time",
        "grid_scan",
    ]

    print("[diag] Sampling traversal mappings and building preview caches...")
    for model_id in traversal_model_ids:
        mapping_info = sample_traversal_mapping(
            file_manager=fm,
            projection_type=projection_type,
            projection_params=projection_params,
            traversal_model_id=model_id,
            traversal_params={},
            num_bytes=1024,
            sample_step=128,
        )
        cache = build_traversal_cache_preview(
            file_manager=fm,
            projection_type=projection_type,
            projection_params=projection_params,
            traversal_model_id=model_id,
            traversal_params={},
            num_bytes=1024,
        )
        # Light summary only; no large dumps.
        print(
            f"  OK: traversal '{model_id}' "
            f"(cache_size={len(cache.byte_order)}, "
            f"samples={len(mapping_info['samples'])})"
        )


def main() -> None:
    _run_registry_validations()
    _run_audio_invariants()
    _run_traversal_diagnostics()
    print("[diag] All diagnostics completed successfully.")


if __name__ == "__main__":
    main()

