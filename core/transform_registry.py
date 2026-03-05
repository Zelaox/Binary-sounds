"""
Unified Transform Registry
Projection-driven transform system. No hardcodes. No fallbacks. Fail fast.
"""

from dataclasses import dataclass
from typing import Dict, Callable, Tuple, Optional, List
from core.projection_transforms import ProjectionTransform


@dataclass(frozen=True)
class Geometry:
    """
    Canonical projection geometry for a single sample.
    
    All audio transforms receive geometry in this structured form instead of
    raw (x, y) coordinates to ensure consistent math across transforms.
    
    Global variation energy is computed from local geometric changes (delta_radius, delta_theta)
    and exposed to all transforms for optional use (AM, FM jitter, noise, etc.).
    """
    dx: float
    dy: float
    radius: float
    radius_norm: float
    theta: float
    theta_norm: float
    # Global variation energy: low-pass filtered measure of local geometric variation
    # Computed as: abs(delta_radius) + k * abs(delta_theta), then low-pass filtered
    # Normalized to [0, 1] range. All transforms can optionally use this for modulation.
    variation_energy: float
    # Optional: raw deltas for advanced transforms that need them
    delta_radius: float = 0.0
    delta_theta: float = 0.0
    # New fields for extended geometry
    x_norm: float = 0.0  # Normalized x coordinate [-1, 1]
    y_norm: float = 0.0  # Normalized y coordinate [-1, 1]
    curvature: float = 0.0  # Local curvature (rate of angle change)
    entropy_local: float = 0.0  # Local entropy (from byte neighborhood, cached)
    axis_confidence: Optional[Dict[str, float]] = None  # Confidence in each axis: {'radius': 0.8, 'theta': 0.6, ...}
    # Energy field values (if field provided)
    field_energy: Optional[float] = None
    field_gradient_x: Optional[float] = None
    field_gradient_y: Optional[float] = None
    field_density: Optional[float] = None


@dataclass(frozen=True)
class TransformEntry:
    """Single entry in unified transform registry."""
    projection: ProjectionTransform
    # Audio transform signature:
    # (i, byte, geometry, params) -> (left, right)
    audio_transform: Callable[[int, int, Geometry, dict], Tuple[float, float]]
    transform_id: str  # Unique identifier
    version: int = 1  # For future versioning
    # Optional, registry-driven audio metadata (no UI code here)
    audio_param_schema: Optional[dict] = None  # name -> schema dict
    audio_description: Optional[str] = None    # short technical description
    # Projection metadata: coordinate model, continuity axes, energy axes
    projection_metadata: Optional[dict] = None  # coordinate_model, continuity_axes, energy_axes
    # Structure requirements: which structure metrics this transform needs
    structure_requirements: Optional[List[str]] = None  # ['entropy_local', 'curvature', etc.]


# Unified registry: transform_id -> TransformEntry
TRANSFORM_REGISTRY: Dict[str, TransformEntry] = {}


def register_transform(
    transform_id: str,
    projection: ProjectionTransform,
    audio_transform: Callable,
    version: int = 1,
    audio_param_schema: Optional[dict] = None,
    audio_description: Optional[str] = None,
    projection_metadata: Optional[dict] = None,
    structure_requirements: Optional[List[str]] = None,
) -> None:
    """Register a unified transform (projection + audio + audio metadata)."""
    if not transform_id:
        raise ValueError("transform_id must be non-empty")
    if not isinstance(projection, ProjectionTransform):
        raise TypeError(f"projection must be ProjectionTransform, got {type(projection)}")
    if not callable(audio_transform):
        raise TypeError(f"audio_transform must be callable, got {type(audio_transform)}")
    
    # Auto-extract projection metadata if not provided
    if projection_metadata is None:
        projection_metadata = {
            'coordinate_model': projection.get_coordinate_model(),
            'continuity_axes': projection.get_continuity_axes(),
            'energy_axes': projection.get_energy_axes(),
        }
    
    TRANSFORM_REGISTRY[transform_id] = TransformEntry(
        projection=projection,
        audio_transform=audio_transform,
        transform_id=transform_id,
        version=version,
        audio_param_schema=audio_param_schema,
        audio_description=audio_description,
        projection_metadata=projection_metadata,
        structure_requirements=structure_requirements,
    )


def get_projection_transform(transform_id: str) -> ProjectionTransform:
    """Get projection transform by ID. Fail fast if not found."""
    if transform_id not in TRANSFORM_REGISTRY:
        raise KeyError(
            f"Transform '{transform_id}' not found in TRANSFORM_REGISTRY. "
            f"Available: {list(TRANSFORM_REGISTRY.keys())}"
        )
    return TRANSFORM_REGISTRY[transform_id].projection


def get_audio_transform(transform_id: str) -> Callable:
    """Get audio transform by ID. Fail fast if not found."""
    if transform_id not in TRANSFORM_REGISTRY:
        raise KeyError(
            f"Transform '{transform_id}' not found in TRANSFORM_REGISTRY. "
            f"Available: {list(TRANSFORM_REGISTRY.keys())}"
        )
    return TRANSFORM_REGISTRY[transform_id].audio_transform


def get_audio_param_schema(transform_id: str) -> dict:
    """
    Get audio parameter schema for a transform.

    Schema is a plain dict:
        param_name -> {
            "type": "float" | "int" | "bool",
            "required": bool,
            "default": Any (optional),
            "min": float (optional),
            "max": float (optional),
            "choices": list (optional),
            "label": str (optional UI hint),
            "group": str (optional UI grouping),
        }
    """
    if transform_id not in TRANSFORM_REGISTRY:
        raise KeyError(
            f"Transform '{transform_id}' not found in TRANSFORM_REGISTRY. "
            f"Available: {list(TRANSFORM_REGISTRY.keys())}"
        )
    schema = TRANSFORM_REGISTRY[transform_id].audio_param_schema
    if schema is None:
        raise RuntimeError(
            f"Transform '{transform_id}' has no audio_param_schema defined. "
            "Audio layer must be fully schema-driven; no implicit defaults."
        )
    if not isinstance(schema, dict) or not schema:
        raise RuntimeError(
            f"Transform '{transform_id}' has invalid or empty audio_param_schema."
        )
    return schema


@dataclass(frozen=True)
class AudioMetadata:
    """Lightweight, core-only audio metadata."""
    transform_id: str
    description: str
    param_schema: dict


def get_audio_metadata(transform_id: str) -> AudioMetadata:
    """Return audio metadata (description + param schema) for a transform."""
    if transform_id not in TRANSFORM_REGISTRY:
        raise KeyError(
            f"Transform '{transform_id}' not found in TRANSFORM_REGISTRY. "
            f"Available: {list(TRANSFORM_REGISTRY.keys())}"
        )
    entry = TRANSFORM_REGISTRY[transform_id]
    schema = get_audio_param_schema(transform_id)
    desc = entry.audio_description or ""
    return AudioMetadata(
        transform_id=transform_id,
        description=desc,
        param_schema=schema,
    )


def validate_registry() -> None:
    """Fail fast if registry is empty or incomplete."""
    if not TRANSFORM_REGISTRY:
        raise RuntimeError("TRANSFORM_REGISTRY is empty")
    
    # Validate every entry has both projection and audio
    for transform_id, entry in TRANSFORM_REGISTRY.items():
        if entry.projection is None:
            raise RuntimeError(f"Transform '{transform_id}' has no projection")
        if entry.audio_transform is None:
            raise RuntimeError(f"Transform '{transform_id}' has no audio_transform")
        # Audio metadata is optional but, if present, must be a non-empty dict
        if entry.audio_param_schema is not None:
            if not isinstance(entry.audio_param_schema, dict) or not entry.audio_param_schema:
                raise RuntimeError(
                    f"Transform '{transform_id}' has invalid audio_param_schema; "
                    "it must be a non-empty dict when provided."
                )


def get_available_transforms() -> list[str]:
    """Get list of available transform IDs."""
    return sorted(TRANSFORM_REGISTRY.keys())


def register_all_transforms() -> None:
    """Register all transforms in unified registry."""
    from core.projection_transforms import (
        LinearProjection, VortexBloomProjection, NebulaDriftProjection,
        PulseMandalaProjection, WaveFabricProjection, OrbitRingsProjection,
        QuantumScatterProjection, LiquidMetalProjection, RadialFlameProjection
    )
    from registries.audio_transforms import (
        linear_audio_transform, vortex_bloom_audio_transform,
        nebula_drift_audio_transform, pulse_mandala_audio_transform,
        wave_fabric_audio_transform, orbit_rings_audio_transform,
        quantum_scatter_audio_transform, liquid_metal_audio_transform,
        radial_flame_audio_transform,
        get_audio_param_schema,
    )
    
    # Explicit coupling - no name matching. Audio metadata comes from AUDIO_PARAM_SCHEMAS.
    register_transform(
        'linear',
        LinearProjection(),
        linear_audio_transform,
        audio_param_schema=get_audio_param_schema('linear'),
        audio_description="Geometry-driven audio for linear projection (radius/angle over rectangular grid).",
    )
    register_transform(
        'vortex_bloom',
        VortexBloomProjection(),
        vortex_bloom_audio_transform,
        audio_param_schema=get_audio_param_schema('vortex_bloom'),
        audio_description="Spiral, vortex-like audio: radius and angular motion modulate pitch and stereo.",
    )
    register_transform(
        'nebula_drift',
        NebulaDriftProjection(),
        nebula_drift_audio_transform,
        audio_param_schema=get_audio_param_schema('nebula_drift'),
        audio_description="Nebula-like audio: drifting radius and deterministic geometry noise.",
    )
    register_transform(
        'pulse_mandala',
        PulseMandalaProjection(),
        pulse_mandala_audio_transform,
        audio_param_schema=get_audio_param_schema('pulse_mandala'),
        audio_description="Mandala audio: radial pitch with symmetry-driven harmonics.",
    )
    register_transform(
        'wave_fabric',
        WaveFabricProjection(),
        wave_fabric_audio_transform,
        audio_param_schema=get_audio_param_schema('wave_fabric'),
        audio_description="Interference audio from wave-like geometry in X/Y.",
    )
    register_transform(
        'orbit_rings',
        OrbitRingsProjection(),
        orbit_rings_audio_transform,
        audio_param_schema=get_audio_param_schema('orbit_rings'),
        audio_description="Orbit ring audio: concentric radius bands controlling pitch and stereo.",
    )
    register_transform(
        'quantum_scatter',
        QuantumScatterProjection(),
        quantum_scatter_audio_transform,
        audio_param_schema=get_audio_param_schema('quantum_scatter'),
        audio_description="Quantum scatter audio: scattered orbits with geometry-driven modulation.",
    )
    register_transform(
        'liquid_metal',
        LiquidMetalProjection(),
        liquid_metal_audio_transform,
        audio_param_schema=get_audio_param_schema('liquid_metal'),
        audio_description="Liquid metal audio: flowing spiral geometry bends pitch and stereo.",
    )
    register_transform(
        'radial_flame',
        RadialFlameProjection(),
        radial_flame_audio_transform,
        audio_param_schema=get_audio_param_schema('radial_flame'),
        audio_description="Radial flame audio: outward radius and rotation drive spectral flame.",
    )
