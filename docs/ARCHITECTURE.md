# Binary Waterfall 2 - System Architecture

## Overview

Binary Waterfall 2 is a registry-driven binary visualization and audio generation system that transforms raw binary data into visual projections and geometry-driven audio. The system follows strict design principles: **no hardcodes, no fallbacks, fail fast**.

## Core Design Principles

### 1. Registry-Driven Architecture

All components are registered in centralized registries. No hardcoded defaults or implicit behavior.

- **Single Source of Truth**: All configurations, transforms, and modes come from registries
- **Fail Fast**: Missing registrations raise `RuntimeError` at startup
- **No Magic Numbers**: All parameters defined in schema with explicit min/max/default
- **Validation**: Startup validation ensures all registries are populated

### 2. Zero Hardcode Policy

- No default values in dataclass fields (except `Optional` with `None`)
- No implicit parameter mapping
- No static thresholds or limits
- All values come from registry schemas

### 3. Fail-Fast Enforcement

- Missing required parameters → explicit `ValueError`
- Invalid parameter ranges → explicit `ValueError`
- Unknown parameters → explicit `ValueError`
- No silent fallbacks or magic numbers

## System Architecture

### High-Level Data Flow

```mermaid
flowchart TD
    A[Binary File] -->|Load| B[FileDataManager]
    B -->|Bytes| C[Projection Transform]
    C -->|Coordinates x,y| D[Projection Rasterizer]
    D -->|RGB Image| E[Projection Widget]
    
    B -->|Bytes + Geometry| F[Audio Transform]
    F -->|PCM Samples| G[StreamingAudioManager]
    G -->|Ring Buffer| H[SoundDevice]
    H -->|Audio Output| I[Speakers]
    
    C -->|Metadata| J[Traversal Model]
    J -->|Byte Order| K[Playhead Visualization]
    
    C -->|Energy Field| L[Projection Field]
    L -->|Spatial Metrics| F
```

### Component Layers

#### 1. Data Layer

**FileDataManager** (`core/file_data_manager.py`)
- Abstract interface for file data access
- Implementations: `MemoryMappedFileManager`, `BytesFileManager`
- Supports large files via memory mapping
- Registry-driven via `FILE_DATA_STRATEGIES`

**Binary Parser Engine** (`core/binary_parser_engine.py`)
- Format detection (PE, ELF, Mach-O, PNG, MP4)
- Section extraction and metadata
- Registry-driven via `BINARY_PARSERS`

#### 2. Projection Layer

**Projection Transforms** (`core/projection_transforms.py`)
- Coordinate transforms: byte index + byte value → (x, y)
- Examples: `LinearProjection`, `VortexBloomProjection`, `PulseMandalaProjection`
- Registry: `PROJECTION_TRANSFORMS`
- Metadata: coordinate model, continuity axes, energy axes

**Projection Rasterizer** (`core/projection_rasterizer.py`)
- Converts (x, y) coordinates to pixel grid
- Applies color palettes
- Handles scaling and bounds

**Projection Field** (`core/projection_field.py`)
- Spatial energy field computation
- Gradient and density fields
- Used by audio transforms for geometry-driven audio

#### 3. Audio Layer

**Transform Registry** (`core/transform_registry.py`)
- Unified registry: projection + audio transform
- `TransformEntry`: binds projection to audio transform
- `Geometry` dataclass: canonical geometry representation
- Registry: `TRANSFORM_REGISTRY`

**PCM Audio Engine** (`core/pcm_audio_engine.py`)
- Geometry-driven PCM generation
- Uses `Geometry` dataclass (not raw bytes)
- Phase continuity via `PhaseState`
- Chunk boundary crossfading
- Runtime validation: geometry-driven invariant

**Streaming Audio Manager** (`core/streaming_audio_manager.py`)
- Streaming audio playback using sounddevice
- Ring buffer for smooth playback
- Producer-consumer pattern
- Eliminates glitches from chunk-based playback

**Audio Ring Buffer** (`core/audio_ring_buffer.py`)
- Thread-safe circular buffer
- Producer: audio generation thread
- Consumer: audio callback
- Prevents underruns

**Audio Playback Manager** (`core/audio_playback_manager.py`)
- High-level audio playback interface
- Uses `StreamingAudioManager` for transform audio
- Falls back to chunk-based pygame for legacy audio
- Position tracking and seeking

#### 4. Traversal Layer

**Traversal Models** (`registries/traversal_models.py`)
- Map logical playback position → byte offset
- Examples: `LinearTimeTraversal`, `CircularSweepTraversal`, `RadiusTimeTraversal`
- Registry: `TRAVERSAL_MODELS`
- Compatibility: coordinate model requirements

**Traversal Cache** (`core/traversal_cache.py`)
- Precomputed traversal order
- Fast lookup: logical position → byte offset
- Reverse map: byte offset → logical position

#### 5. Structure Analysis Layer

**Structure Analyzer** (`core/structure_analyzer.py`)
- Runtime structure metrics
- Entropy, curvature, gradient energy
- Window-based caching for performance
- Registry-driven via `STRUCTURE_ANALYZERS`

**Structure Context** (`core/structure_context.py`)
- Dataclass for structure analysis results
- Metrics: continuity, entropy, curvature
- Used by audio transforms for context-aware audio

**Metric Cache** (`core/metric_cache.py`)
- Window-based caching for expensive metrics
- Prevents recomputation
- Configurable window size via registry

#### 6. UI Layer

**Main Window** (`main.py`)
- PyQt5 application window
- File loading, settings, playback controls
- Coordinates all components

**Settings Dialog** (`ui/settings_dialog.py`)
- Registry-driven UI generation
- Dynamic parameter widgets
- No hardcoded defaults

**Projection Widget** (`ui/projection_widget.py`)
- Displays projection image
- Playhead visualization
- Click-to-seek

**Playback Controls** (`ui/playback_controls.py`)
- Play/pause, scrubber, speed control
- Traversal-aware position mapping
- Audio-driven mode flag

## Registry System

### Registry Types

1. **Transform Registry** (`TRANSFORM_REGISTRY`)
   - Unified projection + audio transforms
   - One projection type = one audio transform
   - Source of truth for transform pairing

2. **Projection Transforms** (`PROJECTION_TRANSFORMS`)
   - Coordinate transform implementations
   - Metadata: coordinate model, axes

3. **Audio Transforms** (`AUDIO_TRANSFORMS`)
   - Geometry-driven audio functions
   - Parameter schemas: `AUDIO_PARAM_SCHEMAS`

4. **Traversal Models** (`TRAVERSAL_MODELS`)
   - Logical → byte offset mapping
   - Compatibility constraints

5. **Color Palettes** (`COLOR_PALETTES`)
   - Color mapping functions
   - 256x3 RGB lookup tables

6. **Audio Generators** (`AUDIO_GENERATORS`)
   - Legacy audio generation (deprecated)
   - Direct byte-to-sample mapping

7. **Binary Parsers** (`BINARY_PARSERS`)
   - Format detection and parsing
   - Section extraction

8. **Playback Config** (`PLAYBACK_CONFIG`)
   - Playback behavior settings
   - Deduplication, phase continuity, etc.

### Registry Initialization

All registries are initialized at startup in `main()`:

```python
register_color_palettes()
register_audio_generators()
register_byte_sample_mappers()
register_binary_parsers()
register_layout_presets()
register_section_colors()
register_file_data_strategies()
register_playback_strategies()
register_graphics_detectors()
register_reference_strategies()
register_structure_analyzers()
register_info_providers()
register_all_transforms()  # Unified transform registry
register_projection_transforms()  # Legacy compatibility
register_audio_transforms()
register_builtin_traversal_models()
```

## Data Structures

### Geometry

```python
@dataclass(frozen=True)
class Geometry:
    dx: float              # X offset from center
    dy: float              # Y offset from center
    radius: float          # Radial distance
    radius_norm: float     # Normalized [0, 1]
    theta: float           # Angular position (radians)
    theta_norm: float      # Normalized [0, 1]
    variation_energy: float # Low-pass filtered variation
    x_norm: float          # Normalized x [-1, 1]
    y_norm: float          # Normalized y [-1, 1]
    curvature: float       # Local curvature
    entropy_local: float   # Local entropy
    field_energy: Optional[float]  # Energy field value
    field_gradient_x: Optional[float]
    field_gradient_y: Optional[float]
    field_density: Optional[float]
```

### ProjectionConfig

```python
class ProjectionConfig:
    row_width: int
    color_palette: str
    palette_params: dict
    section_colors: Optional[dict]
    enable_section_tinting: bool
    projection_type: str  # Source of truth
    projection_params: Optional[dict]
```

### PCMAudioConfig

```python
@dataclass(frozen=True)
class PCMAudioConfig:
    sample_rate: int
    transform_params: dict
    projection_type: str
    projection_params: dict
    chunk_size: int
    use_gpu: bool
    gpu_backend: Optional[str]
    traversal_model_id: Optional[str]
    traversal_cache: Optional[TraversalCache]
    metric_cache: Optional[MetricCache]
    projection_field: Optional[ProjectionField]
    phase_state: Optional[PhaseState]
```

## Audio Pipeline

### Geometry-Driven Audio Invariant

**Critical Rule**: Audio parameters (frequency, amplitude, phase, stereo) must derive **solely from projection geometry**, not raw byte values.

- Audio transforms receive: `(i, byte, geometry, params)`
- `byte` parameter is **ignored** in geometry-driven mode
- All audio derives from: `geometry.radius`, `geometry.theta`, `geometry.variation_energy`, etc.
- Runtime validation ensures byte-independence

### Phase Continuity

**PhaseState** (`core/phase_state.py`) maintains oscillator phase across chunks:
- Prevents phase resets at chunk boundaries
- Eliminates echo/wa-wa artifacts
- Accumulates continuously across all chunks
- Resets only on seek

### Streaming Audio

**StreamingAudioManager** uses:
- Ring buffer (2 seconds of audio)
- Producer thread: generates audio chunks
- Consumer callback: reads from ring buffer
- Sounddevice for low-latency playback
- Dynamic shape handling (1D/2D outdata)

## Performance Optimizations

### Window Caching

Expensive per-byte metrics are cached:
- `entropy_local`: Local entropy from byte neighborhood
- `curvature`: Rate of angle change
- `gradient_energy`: Energy field gradient

Cache window size configurable via registry (default: 1024 bytes).

### GPU Acceleration

Optional GPU backends:
- CuPy (CUDA)
- JAX
- Auto-detection via `gpu_backend.py`

### Lazy Evaluation

- Traversal cache built on-demand for playhead
- Projection field built on-demand
- Metric cache built incrementally

### Chunked Processing

- Audio generation in chunks (12288 bytes)
- Prevents UI freeze on large files
- Initial preview limited to 1.2MB

## Error Handling

### Validation Points

1. **Startup**: Registry validation
   - Empty registries → `RuntimeError`
   - Missing required components → `RuntimeError`

2. **Configuration**: Parameter validation
   - Missing required params → `ValueError`
   - Invalid ranges → `ValueError`
   - Unknown params → `ValueError`

3. **Runtime**: Geometry-driven invariant
   - Byte-dependency check → `RuntimeError`
   - Shape mismatch → `ValueError`

### Logging

Structured logging to `logs/` directory:
- `main_ui_*.log`: UI events
- `audio_playback_*.log`: Playback events
- `pcm_audio_*.log`: Audio generation

## Threading Model

### Audio Generation Thread

- Background thread generates audio chunks
- Writes to ring buffer
- Blocks if buffer full (backpressure)

### Audio Callback Thread

- Sounddevice callback thread
- Reads from ring buffer
- Low-latency (1024 sample blocks)

### UI Thread

- Main PyQt5 thread
- Position updates throttled (50ms)
- Playhead updates throttled

## File Organization

```
Binary water fall 2/
├── core/              # Core engine modules
│   ├── projection_transforms.py
│   ├── transform_registry.py
│   ├── pcm_audio_engine.py
│   ├── streaming_audio_manager.py
│   ├── audio_ring_buffer.py
│   ├── traversal_models.py
│   └── ...
├── registries/        # Registry definitions
│   ├── audio_transforms.py
│   ├── color_palettes.py
│   ├── traversal_models.py
│   └── ...
├── ui/                # UI components
│   ├── settings_dialog.py
│   ├── projection_widget.py
│   └── ...
├── tools/             # Diagnostic tools
│   ├── run_full_diagnostics.py
│   └── verify_geometry_audio_invariants.py
├── docs/              # Documentation
└── main.py            # Application entry point
```

## Extension Points

### Adding New Projections

1. Create `ProjectionTransform` subclass
2. Implement: `project()`, `get_bounds()`, `get_default_params()`
3. Implement: `get_coordinate_model()`, `get_continuity_axes()`, `get_energy_axes()`
4. Register via `register_projection_transform()`
5. Create matching audio transform
6. Register unified transform via `register_transform()`

### Adding New Audio Transforms

1. Create function: `(i, byte, geometry, params) -> (left, right)`
2. Define parameter schema in `AUDIO_PARAM_SCHEMAS`
3. Register via `register_audio_transform()`
4. Ensure geometry-driven (no byte dependency)

### Adding New Traversal Models

1. Create `TraversalModel` subclass
2. Implement: `logical_to_byte_offset()`
3. Define parameter schema
4. Register via `register_traversal_model()`

## Dependencies

### Required
- Python 3.11+ (3.11 recommended for pygame)
- PyQt5 >= 5.15.0
- numpy >= 1.20.0
- sounddevice >= 0.4.6

### Optional
- pygame >= 2.0.0 (audio playback fallback)
- cupy (GPU acceleration with CUDA)
- jax (GPU acceleration with JAX)
