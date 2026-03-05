# Binary Waterfall 2 - API Reference

## Core Modules

### `core/projection_transforms.py`

#### `ProjectionTransform` (ABC)

Abstract base class for coordinate transform projections.

**Methods:**

```python
@abstractmethod
def project(self, i: int, byte: int, params: dict) -> Tuple[float, float]:
    """
    Transform byte index and value to (x, y) coordinates.
    
    Args:
        i: Byte index (0-based)
        byte: Byte value (0-255)
        params: Projection-specific parameters
    
    Returns:
        (x, y) coordinates (can be float, will be rasterized)
    """

@abstractmethod
def get_bounds(self, data_len: int, params: dict) -> Tuple[float, float, float, float]:
    """
    Calculate bounding box for projection.
    
    Returns:
        (min_x, min_y, max_x, max_y) bounding box
    """

@abstractmethod
def get_default_params(self) -> dict:
    """Get default parameters for this projection."""

@abstractmethod
def get_coordinate_model(self) -> str:
    """
    Return coordinate model type.
    
    Returns:
        'cartesian', 'polar', 'spiral', or 'hybrid'
    """

@abstractmethod
def get_continuity_axes(self) -> List[str]:
    """
    Return list of axes that are temporally continuous.
    
    Returns:
        List of axis names: ['x'], ['y'], ['radius', 'theta'], etc.
    """

@abstractmethod
def get_energy_axes(self) -> List[str]:
    """
    Return axes that carry energy information.
    
    Returns:
        List of axis names: ['radius'], ['x', 'y'], etc.
    """

def get_audio_coupled_parameters(self) -> dict:
    """
    Declare which projection parameters are explicitly coupled to audio.
    
    Returns:
        Dict[str, str]: mapping from projection param name -> audio role key.
    """
```

**Registry:** `PROJECTION_TRANSFORMS: Dict[str, ProjectionTransform]`

**Registration:**
```python
def register_projection_transform(name: str, transform: ProjectionTransform) -> None
```

---

### `core/transform_registry.py`

#### `Geometry` (dataclass)

Canonical projection geometry for a single sample.

**Fields:**
- `dx: float` - X offset from center
- `dy: float` - Y offset from center
- `radius: float` - Radial distance from center
- `radius_norm: float` - Normalized radius [0, 1]
- `theta: float` - Angular position (radians)
- `theta_norm: float` - Normalized theta [0, 1]
- `variation_energy: float` - Low-pass filtered geometric variation [0, 1]
- `x_norm: float` - Normalized x coordinate [-1, 1]
- `y_norm: float` - Normalized y coordinate [-1, 1]
- `curvature: float` - Local curvature
- `entropy_local: float` - Local entropy from byte neighborhood
- `field_energy: Optional[float]` - Energy field value
- `field_gradient_x: Optional[float]` - Energy field gradient X
- `field_gradient_y: Optional[float]` - Energy field gradient Y
- `field_density: Optional[float]` - Energy field density

#### `TransformEntry` (dataclass)

Single entry in unified transform registry.

**Fields:**
- `projection: ProjectionTransform`
- `audio_transform: Callable[[int, int, Geometry, dict], Tuple[float, float]]`
- `transform_id: str`
- `version: int`
- `audio_param_schema: Optional[dict]`
- `audio_description: Optional[str]`
- `projection_metadata: Optional[dict]`
- `structure_requirements: Optional[List[str]]`

**Registry:** `TRANSFORM_REGISTRY: Dict[str, TransformEntry]`

**Functions:**

```python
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
    """Register a unified transform (projection + audio)."""

def get_projection_transform(transform_id: str) -> ProjectionTransform:
    """Get projection transform by ID. Raises KeyError if not found."""

def get_audio_transform(transform_id: str) -> Callable:
    """Get audio transform function by ID. Raises KeyError if not found."""

def validate_registry() -> None:
    """Validate registry is non-empty. Raises RuntimeError if empty."""
```

---

### `core/pcm_audio_engine.py`

#### `PCMAudioConfig` (dataclass)

PCM audio configuration.

**Fields:**
- `sample_rate: int` - Sample rate in Hz
- `transform_params: dict` - Transform-specific parameters
- `projection_type: str` - Projection type name (source of truth)
- `projection_params: dict` - Projection parameters
- `chunk_size: int` - Bytes per chunk
- `use_gpu: bool` - Enable GPU acceleration
- `gpu_backend: Optional[str]` - 'cupy', 'jax', or None for auto
- `traversal_model_id: Optional[str]` - Traversal model ID
- `traversal_cache: Optional[TraversalCache]` - Precomputed traversal order
- `metric_cache: Optional[MetricCache]` - Window-cached metrics
- `projection_field: Optional[ProjectionField]` - Spatial energy field
- `phase_state: Optional[PhaseState]` - Phase state for continuity

**Functions:**

```python
def generate_pcm_audio(
    file_manager: FileDataManager,
    start_offset: int,
    num_bytes: int,
    cfg: PCMAudioConfig
) -> np.ndarray:
    """
    Generate PCM audio from file data using transform-aware processing.
    
    Args:
        file_manager: FileDataManager instance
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

def merge_and_validate_audio_params(
    transform_id: str,
    user_params: dict,
    schema: dict
) -> dict:
    """
    Merge user params with schema defaults and validate.
    
    Raises ValueError if validation fails.
    """
```

---

### `core/streaming_audio_manager.py`

#### `StreamingAudioManager` (QObject)

Streaming audio playback using ring buffer and sounddevice.

**Signals:**
- `position_changed = pyqtSignal(int)` - Emitted when playback position changes (byte_offset)
- `playback_finished = pyqtSignal()` - Emitted when playback stops

**Methods:**

```python
def __init__(
    self,
    file_manager: FileDataManager,
    audio_cfg: AudioConfig,
    projection_cfg: ProjectionConfig,
    parent=None
):
    """
    Initialize streaming audio manager.
    
    Args:
        file_manager: FileDataManager instance
        audio_cfg: Audio configuration
        projection_cfg: Projection configuration
        parent: Parent QObject
    """

def play_from_offset(self, byte_offset: int) -> None:
    """
    Start streaming from specified byte offset.
    
    Args:
        byte_offset: Byte position to start from (0 to len(data)-1)
    
    Raises:
        ValueError: If byte_offset invalid or sounddevice not available
    """

def pause(self) -> None:
    """Pause streaming."""

def resume(self) -> None:
    """Resume streaming from current position."""

def seek_to_offset(self, byte_offset: int) -> None:
    """
    Seek to new position.
    
    Args:
        byte_offset: Byte position to seek to
    """

def get_current_byte_offset(self) -> int:
    """
    Get current playback position as byte offset.
    
    Returns:
        Current byte offset (0 to len(data)-1)
    """

def is_playing(self) -> bool:
    """Check if audio is currently playing."""

def get_duration_samples(self) -> int:
    """Get total number of samples (approximate, based on data length)."""

def get_duration_bytes(self) -> int:
    """Get total data length in bytes."""

def close(self) -> None:
    """Close and cleanup resources."""
```

---

### `core/audio_ring_buffer.py`

#### `AudioRingBuffer`

Thread-safe ring buffer for streaming audio.

**Methods:**

```python
def __init__(self, size_samples: int, channels: int = 1, dtype=np.int16):
    """
    Initialize ring buffer.
    
    Args:
        size_samples: Buffer size in samples (rounded to power of 2)
        channels: Number of audio channels (1 = mono, 2 = stereo)
        dtype: Sample data type (default: int16)
    """

def write(self, samples: np.ndarray) -> int:
    """
    Write samples to buffer.
    
    Args:
        samples: Audio samples, shape (n_samples, channels) or (n_samples,)
    
    Returns:
        Number of samples actually written (may be less if buffer is full)
    """

def read(self, num_samples: int) -> np.ndarray:
    """
    Read samples from buffer.
    
    Args:
        num_samples: Number of samples to read
    
    Returns:
        Audio samples, shape (num_samples, channels)
        If buffer is empty, returns zeros (silence)
    """

def available_read(self) -> int:
    """Get number of samples available to read (thread-safe)."""

def available_write(self) -> int:
    """Get number of samples available to write (thread-safe)."""

def reset(self) -> None:
    """Reset buffer (clear all data)."""

def get_statistics(self) -> dict:
    """Get buffer statistics."""
```

---

### `core/audio_playback_manager.py`

#### `AudioPlaybackManager` (QObject)

High-level audio playback manager with position tracking.

**Signals:**
- `position_changed = pyqtSignal(int)` - Emitted when playback position changes (byte_offset)
- `playback_finished = pyqtSignal()` - Emitted when playback stops

**Methods:**

```python
def __init__(
    self,
    data: bytes,
    audio_cfg: AudioConfig,
    parent=None,
    file_manager: FileDataManager = None,
    projection_cfg: ProjectionConfig = None
):
    """
    Initialize audio playback manager.
    
    For transform audio, uses StreamingAudioManager.
    For legacy audio, uses chunk-based pygame playback.
    """

def play_from_offset(self, byte_offset: int) -> None:
    """
    Start playback from specified byte offset.
    
    Args:
        byte_offset: Byte position to start from (0 to len(data)-1)
    
    Raises:
        ValueError: If byte_offset invalid or pygame not available
    """

def pause(self) -> None:
    """Pause audio playback."""

def resume(self) -> None:
    """Resume playback from current position."""

def seek_to_offset(self, byte_offset: int) -> None:
    """
    Seek audio to specified byte offset.
    
    If currently playing, continues playback from new position.
    """

def get_current_byte_offset(self) -> int:
    """
    Get current playback position as byte offset.
    
    Returns:
        Current byte offset (0 to len(data)-1)
    """

def is_playing(self) -> bool:
    """Check if audio is currently playing."""

def get_duration_samples(self) -> int:
    """Get total number of samples in generated audio."""

def get_duration_bytes(self) -> int:
    """Get total data length in bytes."""
```

---

### `core/file_data_manager.py`

#### `FileDataManager` (ABC)

Abstract interface for file data access.

**Methods:**

```python
@abstractmethod
def get_data_slice(self, offset: int, size: int) -> bytes:
    """
    Get a slice of data from the file.
    
    Args:
        offset: Byte offset in file
        size: Number of bytes to read
    
    Returns:
        bytes: Data slice
    
    Raises:
        ValueError: If offset < 0 or size < 0
        IndexError: If offset + size exceeds file size
    """

@abstractmethod
def get_data_length(self) -> int:
    """
    Get total file size in bytes.
    
    Returns:
        int: File size in bytes
    """

@abstractmethod
def close(self) -> None:
    """Close file and release resources."""
```

**Implementations:**
- `MemoryMappedFileManager`: Memory-mapped file access
- `BytesFileManager`: In-memory bytes access

---

### `core/traversal_models.py`

#### `TraversalModel` (ABC)

Abstract base class for traversal models.

**Methods:**

```python
@abstractmethod
def logical_to_byte_offset(
    self,
    logical_pos: int,
    total_bytes: int,
    coordinates: np.ndarray,  # Pre-computed (x, y) for all bytes, shape (total_bytes, 2)
    params: dict
) -> int:
    """
    Map logical playback position to byte offset.
    
    Args:
        logical_pos: Logical position (0 to total_bytes-1)
        total_bytes: Total number of bytes
        coordinates: Pre-computed (x, y) coordinates for all bytes
        params: Traversal-specific parameters
    
    Returns:
        Byte offset (0 to total_bytes-1)
    """
```

**Fields:**
- `model_id: str`
- `name: str`
- `description: str`
- `required_coordinate_model: str` - 'cartesian', 'polar', 'spiral', 'any'
- `required_axes: List[str]`
- `parameter_schema: Dict[str, dict]`

**Registry:** `TRAVERSAL_MODELS: Dict[str, TraversalModel]`

**Functions:**

```python
def register_traversal_model(model: TraversalModel) -> None:
    """Register a traversal model."""

def get_traversal_model(model_id: str) -> TraversalModel:
    """Get traversal model by ID. Raises KeyError if not found."""

def get_compatible_traversals(
    projection_type: str,
    coordinate_model: str,
    continuity_axes: List[str]
) -> List[str]:
    """Get list of compatible traversal model IDs."""
```

---

### `core/binary_image_projection_engine.py`

#### `ProjectionConfig`

Projection configuration.

**Fields:**
- `row_width: int` - Fixed width in bytes/pixels
- `color_palette: str` - Palette name from COLOR_PALETTES
- `palette_params: dict` - Palette-specific parameters
- `section_colors: Optional[dict]` - Section type -> color params
- `enable_section_tinting: bool` - Enable/disable section coloring
- `projection_type: str` - Projection name from registry
- `projection_params: Optional[dict]` - Projection-specific parameters

**Functions:**

```python
def build_projection(
    data: bytes,
    cfg: ProjectionConfig,
    sections: Optional[List[dict]] = None
) -> np.ndarray:
    """
    Build RGB projection image from binary data.
    
    Args:
        data: Raw binary data
        cfg: Projection configuration
        sections: Optional list of section metadata
    
    Returns:
        np.ndarray: RGB image, shape (height, width, 3), dtype uint8
    
    Raises:
        KeyError: If palette or projection not found
        RuntimeError: If registry empty
        ValueError: If params missing or invalid
    """
```

---

### `core/audio_generation_engine.py`

#### `AudioConfig` (dataclass)

Audio generation configuration.

**Fields:**
- `generator: str` - Generator name from AUDIO_GENERATORS registry
- `generator_params: dict` - Generator-specific parameters
- `use_transform_audio: bool` - Enable transform-aware mode
- `transform_params: Optional[dict]` - Transform-specific parameters

**Registry:** `AUDIO_GENERATORS: Dict[str, Callable[[bytes, dict], np.ndarray]]`

**Functions:**

```python
def generate_audio(data: bytes, cfg: AudioConfig) -> np.ndarray:
    """
    Generate PCM audio from binary data.
    
    Returns:
        np.ndarray: PCM samples, dtype int16, shape (n_samples,)
    
    Raises:
        KeyError: If generator is not registered
        RuntimeError: If registry empty
        ValueError: If generator raises ValueError
    """
```

---

### `core/phase_state.py`

#### `PhaseState` (dataclass)

Oscillator phase state for continuity across chunks.

**Fields:**
- `phase_accumulator: float` - Accumulated phase in radians
- `sample_count: int` - Total samples processed

**Methods:**

```python
def advance(self, freq_rad_per_sample: float) -> float:
    """
    Advance phase and return current phase value.
    
    Args:
        freq_rad_per_sample: Frequency in radians per sample
    
    Returns:
        Current phase value
    """

def reset(self) -> None:
    """Reset phase accumulator (e.g., when seeking to new position)."""

def get_phase(self) -> float:
    """Get current phase value without advancing."""

def get_sample_count(self) -> int:
    """Get total number of samples processed."""
```

---

## Registry APIs

### `registries/audio_transforms.py`

**Registry:** `AUDIO_TRANSFORMS: Dict[str, Callable]`

**Schema Registry:** `AUDIO_PARAM_SCHEMAS: Dict[str, Dict[str, dict]]`

**Functions:**

```python
def register_audio_transform(
    name: str,
    transform_func: Callable[[int, int, Geometry, dict], Tuple[float, float]],
    param_schema: Optional[dict] = None
) -> None:
    """Register an audio transform."""

def get_audio_transform(name: str) -> Callable:
    """Get audio transform by name. Raises KeyError if not found."""

def get_audio_param_schema(name: str) -> dict:
    """Get parameter schema for audio transform. Raises KeyError if not found."""

def validate_audio_param_schemas() -> None:
    """Validate all audio param schemas. Raises RuntimeError if invalid."""
```

### `registries/color_palettes.py`

**Registry:** `COLOR_PALETTES: Dict[str, Callable[[dict], np.ndarray]]`

**Functions:**

```python
def register_color_palette(name: str, factory: Callable) -> None:
    """Register a color palette factory."""

def get_color_palette(name: str) -> Callable:
    """Get color palette factory by name. Raises KeyError if not found."""
```

### `registries/playback_config.py`

**Registry:** `PLAYBACK_CONFIG: Dict[str, dict]`

Each entry has:
- `type`: Parameter type ('int', 'float', 'bool')
- `default`: Default value
- `min`: Minimum value (optional)
- `max`: Maximum value (optional)
- `label`: Human-readable label
- `description`: Description text

**Functions:**

```python
def get_playback_config(key: str) -> Any:
    """Get playback config value by key. Returns default if not set."""

def validate_playback_config() -> None:
    """Validate playback config registry. Raises RuntimeError if invalid."""
```

---

## UI Components

### `ui/settings_dialog.py`

#### `SettingsDialog` (QDialog)

Registry-driven projection settings dialog.

**Methods:**

```python
def get_configs(self) -> tuple[ProjectionConfig, ProjectionViewConfig, ProjectionSafetyConfig, AudioConfig, int, str, bool, list, list]:
    """
    Build configs from current UI state. Validates all inputs.
    
    Returns:
        Tuple of: (projection_cfg, view_cfg, safety_cfg, audio_cfg, 
                   row_width, preset_name, manual_override, sections, resources)
    """
```

### `ui/playback_controls.py`

#### `PlaybackControls` (QWidget)

Playback controls with scrubber.

**Signals:**
- `play_paused = pyqtSignal(bool)` - True = playing, False = paused
- `offset_changed = pyqtSignal(int)` - User scrubbed to new offset
- `speed_changed = pyqtSignal(float)` - Playback speed multiplier
- `play_audio_requested = pyqtSignal()` - Request to play audio

**Methods:**

```python
def set_current_offset(self, offset: int, emit_signal: bool = False):
    """
    Set current offset (from external source).
    
    Args:
        offset: Byte offset to set
        emit_signal: If True, emit offset_changed signal
    """

def set_audio_driving(self, audio_driving: bool):
    """
    Set whether audio manager is driving playback.
    When True, timer will not emit offset_changed signals.
    """

def set_max_offset(self, max_offset: int):
    """Set maximum offset (file size)."""

def set_playback_direction(self, direction: str):
    """Set playback direction: 'horizontal' or 'vertical'."""
```

---

## Diagnostic Tools

### `tools/run_full_diagnostics.py`

**Function:**

```python
def main():
    """
    Run all diagnostic checks:
    - Registry validations
    - Geometry/audio invariants
    - Traversal mappings
    """
```

### `tools/verify_geometry_audio_invariants.py`

**Function:**

```python
def main():
    """
    Verify geometry-driven audio invariants:
    - Byte-independence check
    - Required parameter validation
    - Chunk boundary continuity
    """
```

---

## Error Types

### `KeyError`
- Registry lookup failed (component not registered)
- Missing required parameter in schema

### `ValueError`
- Invalid parameter value (out of range)
- Missing required parameter (no default)
- Invalid configuration combination

### `RuntimeError`
- Registry empty at startup
- Geometry-driven audio invariant violated (byte-dependency detected)
- Shape mismatch in audio callback

### `TypeError`
- Wrong type passed to function
- Invalid registry entry type
