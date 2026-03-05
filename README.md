# Binary Image Projection Viewer

**Registry-driven binary visualization with audio generation and format parsing. No hardcodes. No fallbacks. Fail fast.**

## Features

- **Binary Image Projection**: Visualize raw bytes as a pixel grid with color palettes
- **Dynamic Geometry Projections**: Artistic coordinate transforms (vortex, spiral, mandala, nebula, etc.)
- **Vertical Playhead**: Horizontal line that moves vertically with auto-scroll
- **PCM Audio Generation**: Convert binary data to sound with geometry-driven audio transforms
- **Traversal Models**: Map logical playback position to byte offset for coherent audio (linear, radius-time, spiral, grid scan, etc.)
- **Projection Energy Fields**: Spatial energy, gradient, and density fields derived from projection geometry
- **Structure Analysis**: Runtime context with metrics (continuity, entropy, curvature, gradient energy)
- **GPU Acceleration**: Optional GPU backends (CuPy, JAX) for parallel computation
- **Window Caching**: Performance optimization for expensive per-byte metrics
- **Compatibility Constraints**: Prevent invalid combinations of projections, strategies, and transforms
- **Binary Format Parsers**: Detect and parse PE, ELF, Mach-O, PNG, MP4 formats
- **Registry-Driven**: All modes/configs from registries, no hardcoded defaults

## Requirements

- Python 3.11+ (3.11 recommended for pygame support)
- PyQt5
- numpy

Optional:
- pygame (for audio playback) - install with: `py -3.11 -m pip install pygame`
- cupy (for GPU acceleration with CUDA) - install with: `pip install cupy-cuda11x` or `pip install cupy-cuda12x`
- jax (for GPU acceleration with JAX) - install with: `pip install jax jaxlib`

## Installation

```bash
pip install -r requirements.txt
```

For audio playback support (requires Python 3.11):
```bash
py -3.11 -m pip install pygame
```

## Running

**With Python 3.11 (recommended - supports audio):**
```bash
py -3.11 main.py
```

Or use the launcher:
```bash
run.bat
```

**With Python 3.14 (audio playback will be disabled):**
```bash
python main.py
```

## Usage

1. **File → Open File** to load binary data
2. **Settings → Projection Settings** to configure:
   - **Layout Tab**: Row width, pixel scaling, color palettes
   - **Projection Tab**: Projection type (linear, vortex_bloom, pulse_mandala, etc.) and parameters
   - **Audio Tab**: 
     - Audio generator modes (direct, normalized, frequency-based, entropy)
     - **Transform-Aware Audio**: Enable geometry-driven audio
     - **Traversal Model**: Select traversal pattern (linear, radius-time, spiral, grid scan, etc.)
     - Traversal and transform parameters
3. Use playback controls to scrub through file
4. Click **🔊 Play Audio** to generate and play PCM audio from binary data

## Architecture

### Registries (No Hardcodes)

- **COLOR_PALETTES**: Color mapping modes (rainbow, grayscale, fire, viridis)
- **PROJECTION_TRANSFORMS**: Coordinate transform projections (linear, vortex_bloom, pulse_mandala, etc.)
- **TRANSFORM_REGISTRY**: Unified projection + audio transform registry
- **TRAVERSAL_MODELS**: Logical position → byte offset mapping (linear_time, radius_time, spiral_time, etc.)
- **PROJECTION_STRATEGIES**: Strategy selector for dynamic projection traversal
- **COMPATIBILITY_CONSTRAINTS**: Validation rules to prevent invalid combinations
- **AUDIO_GENERATORS**: PCM generation modes (direct, normalized, frequency, entropy)
- **BINARY_PARSERS**: Format parsers (PE, ELF, Mach-O, PNG, MP4)

### Core Modules

- `core/binary_image_projection_engine.py` - Data → RGB projection
- `core/projection_transforms.py` - Coordinate transform projections
- `core/transform_registry.py` - Unified projection + audio transform registry
- `core/pcm_audio_engine.py` - Geometry-driven PCM audio generation
- `core/traversal_models.py` - Traversal model registry
- `core/traversal_cache.py` - Precomputed traversal order caching
- `core/projection_energy_field.py` - Spatial energy field computation
- `core/structure_analyzer.py` - Structure metrics and analysis
- `core/structure_context.py` - Structure analysis context
- `core/metric_cache.py` - Window-based metric caching
- `core/gpu_backend.py` - GPU acceleration backends (CuPy, JAX)
- `core/compatibility_constraints.py` - Compatibility validation
- `core/audio_generation_engine.py` - Legacy audio generation (deprecated)
- `core/binary_parser_engine.py` - Format detection and parsing

### Invariants

- No hardcoded defaults in dataclasses
- No fallbacks - missing configs raise `KeyError`
- Startup validation - empty registries raise `RuntimeError`
- Fail fast on invalid input

## Format Detection

The app automatically detects binary formats on file load:
- **PE** (Windows executables)
- **ELF** (Linux/Unix executables)
- **Mach-O** (macOS executables)
- **PNG** (image files)
- **MP4** (video files)

Detected format is shown in the status bar and settings dialog.
