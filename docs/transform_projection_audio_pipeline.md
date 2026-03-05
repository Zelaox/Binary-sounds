## Transform-Aware Projection → Geometry → PCM Pipeline

This document describes the **real, executable path** from:

- file bytes → **projection image**, and  
- the same bytes + geometry → **transform-aware PCM audio**.

Everything here is wired into the current code; no placeholders, no fallbacks.

---

### 1. Core Data Structures

- **`ProjectionConfig`** (`core/binary_image_projection_engine.py`)
  - `row_width: int`
  - `color_palette: str`
  - `palette_params: dict`
  - `section_colors: Optional[dict]`
  - `enable_section_tinting: bool`
  - `projection_type: str`  *(source of truth for both image + audio transforms)*
  - `projection_params: Optional[dict]`

- **`PCMAudioConfig`** (`core/pcm_audio_engine.py`)
  - `sample_rate: int`
  - `transform_params: dict`  *(audio‑side parameters, registry‑driven)*
  - `projection_type: str`  *(must match `ProjectionConfig.projection_type`)*
  - `projection_params: dict`  *(mirrors `ProjectionConfig.projection_params`)*
  - `chunk_size: int`  *(bytes per geometry/audio chunk)*
  - `use_gpu: bool`  *(enable GPU acceleration)*
  - `gpu_backend: Optional[str]`  *('cupy', 'jax', or None for auto)*
  - `traversal_model_id: Optional[str]`  *(traversal model ID for logical→byte mapping)*
  - `traversal_cache: Optional[TraversalCache]`  *(precomputed traversal order)*
  - `metric_cache: Optional[MetricCache]`  *(window-cached metrics)*
  - `projection_field: Optional[ProjectionField]`  *(spatial energy field)*

- **`Geometry`** (`core/transform_registry.py`)
  - `dx: float` - X offset from center
  - `dy: float` - Y offset from center
  - `radius: float` - Radial distance from center
  - `radius_norm: float` - Normalized radius [0, 1]
  - `theta: float` - Angular position (radians)
  - `theta_norm: float` - Normalized theta [0, 1]
  - `variation_energy: float` - Low-pass filtered geometric variation energy [0, 1]
  - `x_norm: float` - Normalized x coordinate [-1, 1]
  - `y_norm: float` - Normalized y coordinate [-1, 1]
  - `curvature: float` - Local curvature (rate of angle change)
  - `entropy_local: float` - Local entropy from byte neighborhood
  - `axis_confidence: Optional[Dict[str, float]]` - Confidence in each axis
  - `field_energy: Optional[float]` - Energy field value at this point
  - `field_gradient_x: Optional[float]` - Energy field gradient X component
  - `field_gradient_y: Optional[float]` - Energy field gradient Y component
  - `field_density: Optional[float]` - Energy field density at this point

---

### 2. Visual Path: File → Projection

**High‑level call chain**

1. **UI wiring**
   - `MainWindow._open_file` / `MainWindow._open_settings` set:
     - `self._projection_cfg: ProjectionConfig`
     - `self._view_cfg: ProjectionViewConfig`
     - `self._file_manager: FileDataManager`
   - `ProjectionWidget` receives:
     - `set_file_manager(file_manager)`
     - `set_config(proj_cfg)`
     - `set_view_config(view_cfg)`

2. **Projection widget rebuild**
   - `ProjectionWidget._rebuild_projection()` decides:
     - `projection_type == 'linear'` → linear reshape path
     - `projection_type != 'linear'` → **coordinate transform path**
   - For transform projections:
     - Reads full data via `FileDataManager.get_data_slice(0, data_len)`
     - Calls:

```160:178:core/binary_image_projection_engine.py
def build_projection(data: bytes, cfg: ProjectionConfig, sections: Optional[List[dict]] = None) -> np.ndarray:
    if cfg.projection_type == 'linear' or not cfg.projection_type:
        return _build_linear_projection(data, cfg, sections)
    else:
        return _build_transform_projection(data, cfg, sections)
```

3. **Coordinate transform projection**

```234:293:core/binary_image_projection_engine.py
def _build_transform_projection(data: bytes, cfg: ProjectionConfig, sections: Optional[List[dict]] = None) -> np.ndarray:
    from core.projection_transforms import PROJECTION_TRANSFORMS, validate_projection_transforms
    from core.projection_rasterizer import rasterize_coordinates

    validate_projection_transforms()
    validate_color_palettes()

    if cfg.projection_type not in PROJECTION_TRANSFORMS:
        raise KeyError(...)

    transform = PROJECTION_TRANSFORMS[cfg.projection_type]

    default_params = transform.get_default_params()
    user_params = cfg.projection_params or {}
    params = {**default_params, **user_params}

    data_arr = np.frombuffer(data, dtype=np.uint8) if data else np.zeros(0, dtype=np.uint8)
    n_bytes = len(data_arr)
    ...
    coordinates = np.zeros((n_bytes, 2), dtype=np.float32)
    for i in range(n_bytes):
        byte_value = int(data_arr[i])
        x, y = transform.project(i, byte_value, params)
        coordinates[i] = [x, y]

    bounds = transform.get_bounds(n_bytes, params)
    output_width = params.get('output_width', 512)
    output_height = params.get('output_height', 512)
    lut = _get_palette_lut(cfg.color_palette, cfg.palette_params)

    rgb_image = rasterize_coordinates(
        coordinates, data_arr, bounds,
        (output_width, output_height),
        method=raster_method,
        palette_lut=lut
    )
    return rgb_image
```

- **Projection transforms** (`core/projection_transforms.py`)
  - All transforms subclass `ProjectionTransform`:

```12:27:core/projection_transforms.py
class ProjectionTransform(ABC):
    @abstractmethod
    def project(self, i: int, byte: int, params: dict) -> Tuple[float, float]: ...

    @abstractmethod
    def get_bounds(self, data_len: int, params: dict) -> Tuple[float, float, float, float]: ...

    @abstractmethod
    def get_default_params(self) -> dict: ...
```

  - Examples: `VortexBloomProjection`, `PulseMandalaProjection`, `RadialFlameProjection`, etc.
  - They are registered into `PROJECTION_TRANSFORMS` with `register_projection_transform`.

---

### 3. Unified Transform Registry (Projection ↔ Audio)

**File:** `core/transform_registry.py`

```11:37:core/transform_registry.py
@dataclass(frozen=True)
class Geometry:
    dx: float
    dy: float
    radius: float
    radius_norm: float
    theta: float
    theta_norm: float

@dataclass(frozen=True)
class TransformEntry:
    projection: ProjectionTransform
    # Audio transform receives canonical geometry, never raw (x, y)
    audio_transform: Callable[[int, int, Geometry, dict], Tuple[float, float]]
    transform_id: str
    version: int = 1

TRANSFORM_REGISTRY: Dict[str, TransformEntry] = {}
```

- `transform_id` **must equal** `projection_type` (e.g. `"vortex_bloom"`, `"pulse_mandala"`).
- For each ID, we bind:
  - a `ProjectionTransform` instance, and
  - a geometry‑driven audio transform `(i, byte, geometry, params) -> (left, right)`.
- Accessors:
  - `get_projection_transform(transform_id)`
  - `get_audio_transform(transform_id)`
  - `validate_registry()` fails fast if registry is empty or incomplete.

This guarantees: **one projection type = one audio transform** – no second source of truth.

---

### 4. Audio Path: File → Geometry → PCM

**4.1 UI and manager wiring**

1. `SettingsDialog` builds an `AudioConfig` (no hardcoded transforms).
2. `MainWindow._on_play_paused` / `_open_file` / `_open_settings` create `AudioPlaybackManager`:

```852:868:main.py
if self._audio_cfg.use_transform_audio:
    ...
    self._audio_manager = AudioPlaybackManager(
        self._data,
        self._audio_cfg,
        self,
        file_manager=self._file_manager,
        projection_cfg=self._projection_cfg
    )
```

3. In **transform‑aware mode**, `AudioPlaybackManager` enforces:

```40:55:core/audio_playback_manager.py
def __init__(..., file_manager: FileDataManager = None, projection_cfg = None):
    ...
    if audio_cfg.use_transform_audio:
        if file_manager is None:
            raise ValueError("file_manager must be provided when use_transform_audio=True")
        if projection_cfg is None:
            raise ValueError("projection_cfg must be provided when use_transform_audio=True")
        self._data_len = file_manager.get_data_length()
        self._data = None
```

**4.2 Transform‑aware PCM generation**

1. `AudioPlaybackManager.__init__` constructs a `PCMAudioConfig` and calls `generate_pcm_audio`:

```83:98:core/audio_playback_manager.py
if audio_cfg.use_transform_audio:
    sample_rate = audio_cfg.generator_params.get('sample_rate')
    ...
    pcm_cfg = PCMAudioConfig(
        sample_rate=sample_rate,
        transform_params=audio_cfg.transform_params or {},
        projection_type=projection_cfg.projection_type,
        projection_params=projection_cfg.projection_params or {},
        chunk_size=audio_cfg.generator_params.get('chunk_size', 4096)
    )
    self._samples = generate_pcm_audio(
        file_manager,
        start_offset=0,
        num_bytes=self._data_len,
        cfg=pcm_cfg
    )
```

2. `generate_pcm_audio` couples projection + audio via the unified registry:

```180:196:core/pcm_audio_engine.py
validate_registry()

# Get both transforms from unified registry (projection is source of truth)
projection_transform = get_projection_transform(cfg.projection_type)
audio_transform_func = get_audio_transform(cfg.projection_type)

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
```

**Critical: No-byte, geometry-only audio contract:**
- Audio transforms receive `(i, byte, geometry, params)` but **byte is completely ignored**.
- All audio parameters (frequency, amplitude, phase, stereo) derive **solely from geometry** (radius, theta, dx, dy).
- Runtime validation enforces this: same geometry with different byte values must produce identical audio output.
- No hardcoded defaults: all params come from registry schema; missing required params cause explicit failures.

**Global geometry-variation energy:**
- A canonical `variation_energy` signal is computed once per sample in the PCM loop:
  - `delta_radius = radius[i] - radius[i-1]`
  - `delta_theta = theta[i] - theta[i-1]` (normalized to [-π, π])
  - `variation_energy_raw = abs(delta_radius) + k * abs(delta_theta)` (k from schema)
  - Low-pass filtered: `variation_energy_lp[i] = alpha * raw[i] + (1 - alpha) * lp[i-1]` (alpha from schema)
  - Normalized to [0, 1] range adaptively
- This `variation_energy` is exposed to all audio transforms via `Geometry.variation_energy`.
- Each transform can optionally use it for AM, FM jitter, noise, granular density, or ignore it.
- Parameters: `variation_k` (theta weight), `variation_lp_alpha` (low-pass coefficient), `variation_scale` (per-transform usage strength).
- All variation parameters are defined in `AUDIO_PARAM_SCHEMAS` with defaults; no hardcoded thresholds.

3. Geometry normalization (for radius/theta‑driven audio):

```75:90:core/pcm_audio_engine.py
bounds = projection_transform.get_bounds(num_bytes, proj_params)
min_x, min_y, max_x, max_y = bounds

width = max_x - min_x
height = max_y - min_y
max_radius = math.sqrt(width * width + height * height) / 2.0
if max_radius <= 0.0:
    max_radius = 1.0

transform_params['max_radius'] = max_radius
transform_params['bounds'] = bounds
transform_params['center_x'] = (min_x + max_x) / 2.0
transform_params['center_y'] = (min_y + max_y) / 2.0
```

4. Explicit projection → audio parameter coupling (only declared keys):

```92:105:core/pcm_audio_engine.py
coupled = projection_transform.get_audio_coupled_parameters()
for proj_key, audio_role in coupled.items():
    if proj_key not in proj_params:
        raise ValueError(
            f"Projection parameter '{proj_key}' required for audio role '{audio_role}' "
            f"is missing in projection_params for projection '{cfg.projection_type}'"
        )
    value = proj_params[proj_key]
    transform_params[audio_role] = value
    transform_params[f'proj_{proj_key}'] = value
```

5. **Chunked geometry + audio loop** (byte‑accurate, deterministic):

```110:147:core/pcm_audio_engine.py
samples_list = []
chunk_size = cfg.chunk_size

for chunk_start in range(0, num_bytes, chunk_size):
    chunk_end = min(chunk_start + chunk_size, num_bytes)
    chunk_bytes = file_manager.get_data_slice(start_offset + chunk_start, chunk_end - chunk_start)
    ...
    data_arr = np.frombuffer(chunk_bytes, dtype=np.uint8)
    chunk_samples = []
    coords_sample = []
    ...
    for i_local, byte_value in enumerate(data_arr):
        i_global = chunk_start + i_local

        # Projection geometry
        x, y = projection_transform.project(i_global, int(byte_value), proj_params)
        dx = x - transform_params['center_x']
        dy = y - transform_params['center_y']
        radius = math.sqrt(dx * dx + dy * dy)
        radius_norm = min(radius / max_radius, 1.0) if max_radius > 0 else 0.0
        theta = math.atan2(dy, dx)
        theta_norm = (theta + math.pi) / (2.0 * math.pi)

        geometry = Geometry(
            dx=dx,
            dy=dy,
            radius=radius,
            radius_norm=radius_norm,
            theta=theta,
            theta_norm=theta_norm,
        )

        # Geometry validation sample (first chunk)
        ...

        # Geometry-driven audio
        left, right = audio_transform_func(i_global, int(byte_value), geometry, transform_params)
        chunk_samples.append([left, right])
```

6. Geometry validation (fail fast if projection degenerates to a point):

```149:158:core/pcm_audio_engine.py
if chunk_start == 0 and len(coords_sample) > 1:
    radius_vals = [c[0] for c in coords_sample]
    theta_vals = [c[1] for c in coords_sample]
    radius_range = max(radius_vals) - min(radius_vals)
    theta_range = max(theta_vals) - min(theta_vals)
    if radius_range < 1e-3 and theta_range < 1e-3:
        raise ValueError(
            "Geometry validation failed: canonical geometry does not vary. "
            ...
        )
```

7. Final PCM packing:

```168:176:core/pcm_audio_engine.py
samples_float = np.concatenate(samples_list, axis=0)
samples_float = np.clip(samples_float, -1.0, 1.0)
samples_int16 = (samples_float * 32767.0).astype(np.int16)
return samples_int16
```

---

### 5. Audio Playback: PCM → Pygame → Playhead Sync

- `AudioPlaybackManager` stores the generated `self._samples` and `self._sample_rate`.
- `play_from_offset(byte_offset)`:
  - Maps byte offset → sample index (1:1 in transform‑aware mode).
  - Slices `self._samples[sample_index:]`.
  - Uses `_play_sound_chunk` / `_play_chunk_from_queue` to feed pygame in small chunks.
- `_update_position()`:
  - Polls `channel.get_busy()` and chunk queue to detect end of playback.
  - Emits `position_changed(byte_offset)` using `get_current_byte_offset()`.
  - On final stop, sets `_current_sample` to last sample, emits final `position_changed`, then `playback_finished`.

`MainWindow` connects these signals to:

- `ProjectionWidget.set_current_offset(...)` – advances the **visual playhead** (with geometry‑aware marker for transforms).
- `PlaybackControls.set_current_offset(...)` – moves the scrubber UI.

---

### 6. Registry & Invariant Summary

- **Color palettes**
  - `COLOR_PALETTES` (`core/binary_image_projection_engine.py`)
  - `validate_color_palettes()` → runtime failure if empty.

- **Projection transforms**
  - `PROJECTION_TRANSFORMS` (`core/projection_transforms.py`)
  - `validate_projection_transforms()` → runtime failure if empty.

- **Unified transform registry**
  - `TRANSFORM_REGISTRY` (`core/transform_registry.py`)
  - `validate_registry()` → runtime failure if empty or any entry missing projection/audio.
  - `projection_type` in `ProjectionConfig` / `PCMAudioConfig` must match a key in `TRANSFORM_REGISTRY`.
  - Each entry includes `audio_param_schema` and `audio_description` for dynamic UI/docs.

- **Audio parameter schemas**
  - `AUDIO_PARAM_SCHEMAS` (`registries/audio_transforms.py`)
  - Schema-driven validation via `merge_and_validate_audio_params()`:
    - Required params without defaults → explicit `ValueError`.
    - Params violating min/max/choices → explicit `ValueError`.
    - Unknown params → explicit `ValueError`.
    - No silent fallbacks or magic numbers.

- **Geometry-only audio contract**
  - Audio transforms receive `(i, byte, Geometry, params)` but **byte is completely ignored**.
  - All audio behavior derives **solely from geometry** (radius, theta, dx, dy, variation_energy).
  - Runtime validation: same geometry + different byte → must produce identical audio output.
  - Violations raise `RuntimeError` with precise diagnostic message.

- **Global geometry-variation energy**
  - Computed once per sample in PCM loop: `abs(delta_radius) + k * abs(delta_theta)`, low-pass filtered, normalized.
  - Exposed via `Geometry.variation_energy` to all transforms.
  - Each transform can optionally use it (AM, FM, noise, etc.) or ignore it.
  - Parameters: `variation_k`, `variation_lp_alpha`, `variation_scale` (all in schema, no hardcodes).

- **Determinism**
  - No randomness in projection transforms or audio transforms.
  - For fixed:
    - file bytes
    - `ProjectionConfig`
    - `PCMAudioConfig`
  - The projection image and PCM waveform are **bit‑identical** across runs.

---

### 7. Diagnostics and Invariant Checklist

- `core/pcm_diagnostics.py` provides `analyze_projection_audio(...)`:
  - Generates a short PCM excerpt for a given `projection_type`.
  - Computes simple deterministic metrics (per‑channel RMS, min/max, stereo correlation).
  - Useful for verifying that different projections (e.g. `vortex_bloom`, `radial_flame`, `pulse_mandala`) produce distinct geometry‑driven audio signatures.

- Invariant checklist for geometry‑driven audio and traversal:
  - **Geometry‑only audio**: For fixed geometry + params + phase state, changing the underlying byte values must not change audio output.
  - **Phase continuity**: For continuous playback (no seek), oscillator phase must advance monotonically across chunk boundaries with no resets.
  - **Single playback channel**: At most one active audio playback channel per audio context; starting new playback must tear down the previous one.
  - **Smooth chunk boundaries**: PCM at chunk joins must be free of large step discontinuities (no clicks/pops) when `chunk_crossfade_samples > 0`.
  - **Deterministic traversal**: Traversal models and `TraversalCache` must provide a deterministic mapping logical_pos ↔ byte_offset for a given configuration.
  - **Playhead alignment**: UI playhead position must agree with traversal cache mapping for the active traversal model and parameters.
  - **Settings round‑trip**: Opening the settings dialog, applying changes, and reloading must preserve all registry‑backed IDs and parameters (no silent reversion to defaults).

---

### 8. Dynamic Geometry Pipeline Features

**8.1 Traversal Models**

Traversal models map logical playback position to byte offset in 2D projections. This is critical for audio coherence - wrong traversal = incoherent audio.

**File:** `registries/traversal_models.py`

- **`TraversalModel`**: Abstract base class with:
  - `model_id: str` - Unique identifier
  - `name: str` - Human-readable name
  - `description: str` - Description
  - `required_coordinate_model: str` - Required coordinate model ('cartesian', 'polar', 'any')
  - `required_axes: List[str]` - Required continuity axes
  - `parameter_schema: Dict[str, dict]` - Parameter schema
  - `logical_to_byte_offset(logical_pos, total_bytes, coordinates, params) -> int` - Abstract method

Built-in traversal models:
- **`linear_time`**: Sequential byte order (i = logical_pos)
- **`radius_time`**: Traverse by increasing radius
- **`theta_time`**: Traverse by increasing angle
- **`spiral_time`**: Spiral traversal (radius + theta combined)
- **`grid_scan`**: Raster scan (row by row, left to right)
- **`circular_sweep`**: Circular sweep (constant radius bins, varying theta)

**File:** `core/traversal_cache.py`

- **`TraversalCache`**: Precomputed traversal order
  - `model_id: str`
  - `byte_order: np.ndarray` - Byte order array
  - `reverse_map: np.ndarray` - Reverse mapping (byte_offset → logical_pos)

**8.2 Projection Energy Fields**

Projection energy fields provide spatial energy, gradient, and density at any point in the projection.

**File:** `core/projection_energy_field.py`

- **`ProjectionField`**: Abstract base class
  - `field_energy(x, y) -> float` - Energy at point (x, y)
  - `field_gradient(x, y) -> Tuple[float, float]` - Gradient at point (x, y)
  - `field_density(x, y) -> float` - Density at point (x, y)

- **`CoordinateBasedField`**: Concrete implementation
  - Computes energy from coordinate-based metrics
  - Provides spatial grid for efficient lookup

**8.3 Structure Analysis**

Structure analysis provides runtime context with metrics about projection geometry.

**File:** `core/structure_analyzer.py`

- **`StructureMetrics`**: Structure metrics
  - `radial_continuity: float` - How smoothly radius changes
  - `angular_continuity: float` - How smoothly theta changes
  - `x_continuity: float` - How smoothly x changes
  - `y_continuity: float` - How smoothly y changes
  - `entropy_density: float` - Byte value entropy
  - `gradient_energy: float` - Rate of coordinate change
  - `curvature_variation: float` - Variation in curvature

- **`CachedMetrics`**: Window-cached metrics
  - `entropy_cache: np.ndarray` - Cached entropy per window
  - `curvature_cache: np.ndarray` - Cached curvature per window
  - `gradient_cache: np.ndarray` - Cached gradient per window
  - `window_size: int` - Window size
  - `window_indices: np.ndarray` - Which window each byte belongs to

**File:** `core/structure_context.py`

- **`StructureContext`**: Structure analysis context
  - `static_metrics: StructureMetrics`
  - `structure_profile: str` - Profile classification
  - `dynamic_metrics: Optional[StructureMetrics]`
  - `cached_metrics: Optional[CachedMetrics]`
  - `dominant_axis: Optional[str]` - Dominant continuity axis

**8.4 GPU Acceleration**

GPU acceleration provides parallel computation for coordinate projection and metric computation.

**File:** `core/gpu_backend.py`

- **`GPUBackend`**: Abstract GPU backend
  - `is_available() -> bool` - Check if GPU backend is available
  - `project_coordinates_batch(...)` - Project coordinates in parallel
  - `compute_geometry_batch(...)` - Compute geometry in parallel
  - `compute_energy_field(...)` - Compute energy field
  - `compute_cached_metrics(...)` - Compute cached metrics

- **`CuPyBackend`**: CuPy implementation (CUDA)
- **`JAXBackend`**: JAX implementation (CUDA/TPU)

**8.5 Compatibility Constraints**

Compatibility constraints prevent registry explosion by validating combinations of projections, strategies, transforms, and modes.

**File:** `core/compatibility_constraints.py`

- **`CompatibilityConstraint`**: Constraint definition
  - `constraint_id: str`
  - `description: str`
  - `required_metrics: List[str]` - Required structure metrics
  - `required_projection_axes: List[str]` - Required projection axes
  - `required_strategy_modes: List[str]` - Required strategy modes
  - `incompatible_modes: List[str]` - Incompatible modes

- **`validate_compatibility(...)`**: Validate combination
  - Returns `(is_valid, list_of_errors)`

**8.6 Projection Strategies**

Projection strategies select traversal modes based on structure context.

**File:** `registries/projection_strategies.py`

- **`ProjectionStrategy`**: Strategy definition
  - `strategy_id: str`
  - `name: str`
  - `description: str`
  - `required_axes: List[str]` - Required continuity axes
  - `traversal_mode: str` - Traversal mode ID
  - `parameter_schema: Dict[str, dict]` - Parameter schema

Built-in strategies:
- **`sequential`**: Linear sequential traversal
- **`radius_time`**: Traverse by increasing radius
- **`theta_time`**: Traverse by increasing theta
- **`spiral_time`**: Spiral traversal
- **`grid_scan`**: Grid scan traversal
