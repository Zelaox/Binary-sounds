# Binary Waterfall 2 - User Guide

## Installation

### Requirements

- **Python 3.11+** (3.11 recommended for pygame support)
- **PyQt5** >= 5.15.0
- **numpy** >= 1.20.0
- **sounddevice** >= 0.4.6 (for streaming audio)

### Optional Dependencies

- **pygame** >= 2.0.0 (for legacy audio playback fallback)
- **cupy** (for GPU acceleration with CUDA)
- **jax** (for GPU acceleration with JAX)

### Installation Steps

1. **Install base dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Install sounddevice (required for streaming audio):**
   ```bash
   pip install sounddevice
   ```

3. **Install pygame (optional, for Python 3.11):**
   ```bash
   py -3.11 -m pip install pygame
   ```

4. **Install GPU acceleration (optional):**
   ```bash
   # For CUDA (check your CUDA version first)
   pip install cupy-cuda11x  # or cupy-cuda12x
   
   # For JAX
   pip install jax jaxlib
   ```

## Running the Application

### Windows

**Using Python 3.11 (recommended):**
```bash
py -3.11 main.py
```

**Or use the launcher:**
```bash
run.bat
```

**Using other Python versions:**
```bash
python main.py
```
Note: Audio playback may be disabled if pygame is not available.

## Basic Usage

### 1. Loading a File

1. Click **File → Open File** (or press `Ctrl+O`)
2. Select a binary file (any file type)
3. The file is loaded and displayed as a projection

### 2. Configuring Projection

1. Click **Settings → Projection Settings** (or press `Ctrl+S`)
2. Configure settings in the dialog:

#### Layout Tab
- **Row Width**: Bytes per row (or use preset)
- **Pixel Scale**: Horizontal and vertical scaling
- **Color Palette**: Select color mapping (rainbow, grayscale, fire, viridis, etc.)
- **Palette Parameters**: Adjust palette-specific settings

#### Projection Tab
- **Projection Type**: Select coordinate transform
  - `linear`: Simple linear mapping
  - `vortex_bloom`: Spiral vortex pattern
  - `pulse_mandala`: Radial pulse pattern
  - `radial_flame`: Radial flame pattern
  - `quantum_scatter`: Scattered points
  - `liquid_metal`: Liquid metal flow
  - And more...
- **Projection Parameters**: Adjust projection-specific settings

#### Audio Tab
- **Audio Generator**: Select audio generation mode
  - `direct`: Direct byte-to-sample mapping
  - `normalized`: Normalized byte values
  - `frequency`: Frequency-based mapping
  - `entropy`: Entropy-based mapping
- **Transform-Aware Audio**: Enable geometry-driven audio
  - When enabled, audio derives from projection geometry, not raw bytes
  - Eliminates byte-dependency for coherent audio
- **Traversal Model**: Select playback pattern
  - `linear_time`: Sequential byte order
  - `circular_sweep`: Circular sweep pattern
  - `radius_time`: Traverse by increasing radius
  - `spiral_time`: Spiral traversal
  - And more...
- **Audio Parameters**: Adjust audio transform settings
  - Base frequency, frequency range
  - Amplitude scale, stereo scale
  - Variation parameters
  - And more...

3. Click **OK** to apply settings

### 3. Playing Audio

1. Configure audio settings (see above)
2. Click the **▶ Play** button in playback controls
3. Audio plays from current position
4. Use **⏸ Pause** to stop playback
5. Use scrubber to seek to different positions

### 4. Navigating the Projection

- **Scroll**: Use mouse wheel or scrollbar to navigate vertically
- **Click**: Click on projection to seek to that byte position
- **Playhead**: Red line shows current playback position
- **Auto-scroll**: Playhead automatically scrolls into view during playback

## Advanced Features

### Traversal Models

Traversal models map logical playback position to actual byte offset. This is critical for coherent audio in 2D projections.

**Available Models:**

- **Linear Time**: Sequential byte order (1:1 mapping)
- **Circular Sweep**: Circular sweep from center outward
- **Radius Time**: Traverse by increasing radius
- **Spiral Time**: Spiral traversal pattern
- **Grid Scan**: Row-by-row or column-by-column scan

**Compatibility:**
- Each traversal model requires specific coordinate models
- System validates compatibility automatically
- Incompatible combinations are disabled in UI

### Geometry-Driven Audio

When **Transform-Aware Audio** is enabled:

- Audio parameters derive **solely from projection geometry**
- Raw byte values are **ignored** in audio generation
- Frequency, amplitude, phase, stereo all come from geometry
- Ensures coherent audio that matches visual projection
- Runtime validation ensures byte-independence

**Geometry Components:**
- `radius`: Radial distance from center
- `theta`: Angular position
- `variation_energy`: Low-pass filtered geometric variation
- `curvature`: Local curvature
- `entropy_local`: Local entropy (from byte neighborhood)

### Phase Continuity

The system maintains oscillator phase across audio chunks:

- Prevents phase resets at chunk boundaries
- Eliminates echo/wa-wa artifacts
- Phase accumulates continuously
- Resets only on seek

### Streaming Audio

The system uses streaming audio for smooth playback:

- Ring buffer (2 seconds of audio)
- Producer thread generates audio chunks
- Consumer callback feeds audio device
- Eliminates glitches from chunk-based playback
- Dynamic shape handling (supports both 1D and 2D audio output)

## Keyboard Shortcuts

- `Ctrl+O`: Open file
- `Ctrl+S`: Projection settings
- `Ctrl+P`: Save projection as PNG
- `Space`: Play/pause (when playback controls focused)
- `F1`: Help dictionary

## Troubleshooting

### Audio Not Playing

**Problem:** No audio output

**Solutions:**
1. Check that sounddevice is installed: `pip install sounddevice`
2. Check that sounddevice is installed in correct Python version (Python 3.11 if using run.bat)
3. Check system audio device settings
4. Check logs in `logs/` directory for errors

### Audio Glitches/Hacks

**Problem:** Audio has glitches, clicks, or hacks

**Solutions:**
1. Ensure streaming audio is enabled (uses `StreamingAudioManager`)
2. Check that sounddevice is properly installed
3. Increase chunk size in settings (if using legacy audio)
4. Check logs for underrun warnings

### Program Freezes on Large Files

**Problem:** UI freezes when loading large files

**Solutions:**
1. System limits initial audio generation to 1.2MB
2. Full generation happens on-demand during playback
3. Use memory-mapped file access (automatic for large files)
4. Disable GPU acceleration if causing issues

### Settings Revert to Default

**Problem:** Settings don't persist

**Solutions:**
1. Ensure you click **OK** in settings dialog (not Cancel)
2. Check that traversal model is explicitly selected (not None)
3. Verify that parameters differ from schema defaults (only non-defaults are saved)

### Playhead Not Following Traversal

**Problem:** Playhead shows dot instead of sweep

**Solutions:**
1. Ensure traversal model is selected in audio settings
2. Check that traversal model is compatible with projection
3. Traversal cache builds on-demand (may take a moment)

### Export Not Available

**Problem:** Export menu items missing

**Solutions:**
1. Export functionality is planned but not yet implemented
2. Use **File → Save Projection as PNG** for image export
3. Audio export (MP3/MP4) coming soon

## Configuration Files

### Logs

Log files are written to `logs/` directory:
- `main_ui_*.log`: UI events and errors
- `audio_playback_*.log`: Audio playback events
- `pcm_audio_*.log`: Audio generation events

Each run creates timestamped log files for debugging.

### Settings Persistence

Settings are stored in memory during session. To persist:
1. Configure all settings
2. Click **OK** in settings dialog
3. Settings are applied immediately

## Performance Tips

### Large Files

- System automatically uses memory-mapped file access for large files
- Initial audio preview limited to 1.2MB to prevent UI freeze
- Full audio generation happens on-demand during playback
- Traversal cache built on-demand for playhead visualization

### GPU Acceleration

To enable GPU acceleration:
1. Install cupy or jax
2. Enable in audio settings (if available)
3. System auto-detects available GPU backend

### Window Caching

Expensive metrics are cached in windows:
- Default window size: 1024 bytes
- Configurable via registry
- Reduces computation for large files

## Projection Types

### Linear
Simple linear mapping: byte index → x position, byte value → y position.

**Parameters:**
- `width`: Image width in pixels

### Vortex Bloom
Spiral vortex pattern with bloom effect.

**Parameters:**
- `spiral_tightness`: How tight the spiral is
- `bloom_intensity`: Bloom effect intensity
- `rotation_speed`: Rotation speed

### Pulse Mandala
Radial pulse pattern with mandala symmetry.

**Parameters:**
- `pulse_frequency`: Pulse frequency
- `mandala_symmetry`: Number of symmetry axes
- `radial_scale`: Radial scaling factor

### Radial Flame
Radial flame pattern with energy field.

**Parameters:**
- `flame_intensity`: Flame intensity
- `decay_rate`: Radial decay rate
- `energy_scale`: Energy field scale

### Quantum Scatter
Scattered points with quantum-like distribution.

**Parameters:**
- `scatter_density`: Point density
- `quantum_scale`: Quantum effect scale
- `coherence`: Coherence factor

### Liquid Metal
Liquid metal flow pattern.

**Parameters:**
- `viscosity`: Flow viscosity
- `surface_tension`: Surface tension
- `flow_speed`: Flow speed

## Audio Transforms

Each projection type has a matching audio transform that generates audio from geometry.

### Common Parameters

- `base_frequency_hz`: Base frequency (default: 440 Hz)
- `frequency_range_hz`: Frequency range (default: varies by transform)
- `amplitude_scale`: Amplitude scaling (default: 0.8)
- `stereo_scale`: Stereo panning scale (default: 1.0)
- `variation_k`: Variation weight (default: 1.0)
- `variation_lp_alpha`: Low-pass filter alpha (default: 0.1)
- `variation_scale`: Variation scale (default: 1.0)
- `metric_cache_window_size`: Metric cache window size (default: 1024)

### Transform-Specific Parameters

Each transform may have additional parameters. See settings dialog for full list.

## Tips and Best Practices

1. **Start Simple**: Begin with `linear` projection and `linear_time` traversal
2. **Experiment**: Try different projection types to see visual/audio relationships
3. **Use Traversal Models**: For 2D projections, use traversal models for coherent audio
4. **Check Logs**: If something doesn't work, check `logs/` directory for details
5. **Validate Settings**: System validates all settings - errors are shown in status bar
6. **Performance**: For very large files, system limits initial processing to prevent freeze

## Known Limitations

1. **Export**: MP4/MP3 export planned but not yet implemented
2. **Large Files**: Initial audio generation limited to 1.2MB preview
3. **GPU**: GPU acceleration requires compatible hardware and drivers
4. **Traversal Cache**: Built on-demand, may cause slight delay on first playhead update

## Getting Help

1. **Check Logs**: `logs/` directory contains detailed error logs
2. **Run Diagnostics**: Use `tools/run_full_diagnostics.py` to verify system
3. **Verify Invariants**: Use `tools/verify_geometry_audio_invariants.py` to check audio invariants
4. **Check Documentation**: See `docs/ARCHITECTURE.md` and `docs/API_REFERENCE.md`

## Examples

### Example 1: Simple Linear Projection

1. Load a file
2. Settings → Projection Tab → Select `linear`
3. Settings → Audio Tab → Enable Transform-Aware Audio
4. Select `linear_time` traversal
5. Play audio

### Example 2: Vortex Bloom with Circular Sweep

1. Load a file
2. Settings → Projection Tab → Select `vortex_bloom`
3. Adjust `spiral_tightness` and `bloom_intensity`
4. Settings → Audio Tab → Enable Transform-Aware Audio
5. Select `circular_sweep` traversal
6. Play audio - hear the circular sweep pattern

### Example 3: Custom Audio Parameters

1. Load a file and configure projection
2. Settings → Audio Tab → Expand audio parameters
3. Adjust `base_frequency_hz` to change pitch
4. Adjust `frequency_range_hz` to change range
5. Adjust `amplitude_scale` to change volume
6. Play audio to hear changes
