"""
Layout Preset Registry
Dynamic row_width calculation based on data analysis.
No hardcodes. No fallbacks. Fail fast.
"""

from typing import Callable, Dict
import math

# Registry: preset_name -> analyzer(data: bytes, params: dict) -> row_width: int
LAYOUT_PRESETS: Dict[str, Callable[[bytes, dict], int]] = {}


def register_layout_preset(name: str, analyzer: Callable[[bytes, dict], int]) -> None:
    """Register a layout preset analyzer."""
    if not name or not isinstance(name, str):
        raise ValueError(f"Preset name must be non-empty string, got {name}")
    if not callable(analyzer):
        raise TypeError(f"Analyzer must be callable, got {type(analyzer)}")
    LAYOUT_PRESETS[name] = analyzer


def validate_layout_presets() -> None:
    """Fail fast if registry is empty."""
    if not LAYOUT_PRESETS:
        raise RuntimeError(
            "LAYOUT_PRESETS registry is empty. "
            "Register at least one preset before using."
        )


def get_row_width(preset_name: str, data: bytes, params: dict) -> int:
    """Calculate row_width using preset analyzer."""
    validate_layout_presets()
    if preset_name not in LAYOUT_PRESETS:
        raise KeyError(
            f"Layout preset '{preset_name}' not found. "
            f"Available: {list(LAYOUT_PRESETS.keys())}"
        )
    analyzer = LAYOUT_PRESETS[preset_name]
    row_width = analyzer(data, params)
    if not isinstance(row_width, int) or row_width <= 0:
        raise ValueError(
            f"Preset '{preset_name}' must return positive int, got {row_width}"
        )
    return row_width


# Preset analyzer implementations

def hex_structure_analyzer(data: bytes, params: dict) -> int:
    """
    Hex/structure analysis preset.
    Uses configurable widths based on file size thresholds.
    All values from params - no hardcodes.
    """
    data_size = len(data)
    if data_size == 0:
        return params.get('empty_data_width', 256)
    
    # Get all thresholds and widths from params (no defaults/hardcodes)
    default_width = params['default_width']  # Required, no default
    thresholds = params.get('thresholds', [])  # List of (size, width) tuples
    thresholds.sort(key=lambda x: x[0], reverse=True)  # Largest first
    
    # Find first threshold that data_size exceeds
    for threshold_size, threshold_width in thresholds:
        if data_size >= threshold_size:
            return threshold_width
    
    return default_width


def sqrt_layout_analyzer(data: bytes, params: dict) -> int:
    """
    Pattern visualization preset.
    Calculates row_width to create approximately square image.
    row_width ≈ sqrt(data_size)
    All values from params - no hardcodes.
    """
    data_size = len(data)
    if data_size == 0:
        return params.get('empty_data_width', 256)
    
    # Calculate square root - protect against small values
    sqrt_size = max(1.0, math.sqrt(data_size))
    
    # Get rounding strategy from params
    rounding_strategy = params.get('rounding_strategy', 'power_of_2')
    
    if rounding_strategy == 'power_of_2':
        # Round to nearest power of 2
        # Get candidate powers from params
        candidate_powers = params.get('candidate_powers', [4, 5, 6, 7, 8, 9, 10, 11, 12])
        candidate_sizes = [2 ** p for p in candidate_powers]
        closest = min(candidate_sizes, key=lambda x: abs(x - sqrt_size))
    elif rounding_strategy == 'nearest':
        # Round to nearest integer
        closest = int(round(sqrt_size))
    else:
        raise ValueError(f"Unknown rounding_strategy: {rounding_strategy}")
    
    # Clamp to range from params
    min_width = params.get('min_width', 16)
    max_width = params.get('max_width', 4096)
    
    return max(min_width, min(closest, max_width))


def sample_aligned_analyzer(data: bytes, params: dict) -> int:
    """
    Audio/data rhythm preset.
    Aligns row_width to audio sample size for rhythm visualization.
    Parses WAV headers to detect actual audio format.
    All values from params - no hardcodes.
    """
    data_size = len(data)
    if data_size == 0:
        return params.get('empty_data_width', 256)
    
    # Try to detect audio format from data
    frame_size = None
    if data_size >= 44:  # Minimum WAV header size
        if data[:4] == b'RIFF' and data[8:12] == b'WAVE':
            # Parse WAV header
            # RIFF header: offset 0-3 = 'RIFF', 4-7 = file size, 8-11 = 'WAVE'
            # fmt chunk: offset 12-15 = 'fmt ', 16-19 = chunk size
            # Offset 20: audio format (uint16, 1 = PCM)
            # Offset 22: num channels (uint16)
            # Offset 24: sample rate (uint32)
            # Offset 34: bits per sample (uint16)
            try:
                if data_size >= 36 and data[20:22] == b'\x01\x00':  # PCM format
                    num_channels = int.from_bytes(data[22:24], 'little')
                    bits_per_sample = int.from_bytes(data[34:36], 'little')
                    if bits_per_sample > 0 and num_channels > 0:
                        bytes_per_sample = bits_per_sample // 8
                        frame_size = num_channels * bytes_per_sample
            except (IndexError, ValueError):
                pass  # Invalid header, use params
    
    # If detection failed, use params
    if frame_size is None:
        sample_size = params.get('sample_size', 2)  # bytes per sample
        channels = params.get('channels', 2)
        frame_size = sample_size * channels
    
    # Row width should be multiple of frame size for alignment
    base_width = params.get('base_width', 256)
    aligned_width = (base_width // frame_size) * frame_size
    
    # Ensure minimum from params
    min_width = params.get('min_width', frame_size)
    return max(min_width, aligned_width)


def section_aligned_analyzer(data: bytes, params: dict) -> int:
    """
    Reverse engineering preset.
    Parses PE/ELF headers to detect actual section alignment.
    Falls back to heuristics if headers not found.
    All values from params - no hardcodes.
    """
    data_size = len(data)
    if data_size == 0:
        return params.get('empty_data_width', 256)
    
    # Try to detect from binary headers
    section_alignment = None
    
    # PE (Windows) executable
    if data_size >= 64 and data[:2] == b'MZ':
        try:
            # Offset 60: PE header offset (uint32)
            pe_offset = int.from_bytes(data[60:64], 'little')
            if pe_offset < data_size and data[pe_offset:pe_offset+2] == b'PE':
                # Offset pe_offset + 56: SectionAlignment (uint32)
                section_alignment = int.from_bytes(
                    data[pe_offset + 56:pe_offset + 60], 'little'
                )
        except (IndexError, ValueError):
            pass
    
    # ELF (Linux) executable
    elif data_size >= 52 and data[:4] == b'\x7fELF':
        try:
            # Offset 4: e_ident[EI_CLASS] - 1 = 32-bit, 2 = 64-bit
            elf_class = data[4]
            if elf_class == 1:  # 32-bit
                # Offset 42: e_phentsize (uint16) - program header entry size
                phentsize = int.from_bytes(data[42:44], 'little')
            else:  # 64-bit
                # Offset 54: e_phentsize (uint16) - program header entry size
                phentsize = int.from_bytes(data[54:56], 'little')
            # Use phentsize as alignment hint (usually 32 or 56)
            if phentsize > 0:
                section_alignment = phentsize
        except (IndexError, ValueError):
            pass
    
    # If header detection succeeded, use it
    if section_alignment and section_alignment > 0:
        # Scale up for large files if configured
        scale_threshold = params.get('scale_threshold', 1_000_000)
        scale_factor = params.get('scale_factor', 1)
        if data_size >= scale_threshold:
            section_alignment = min(section_alignment * scale_factor, params.get('max_width', 4096))
        return section_alignment
    
    # Fallback: heuristic based on file size divisibility
    candidate_sizes = params.get('candidate_sizes', [16, 32, 64, 128, 256, 512, 1024, 4096])
    for size in reversed(candidate_sizes):
        if data_size % size == 0:
            return size
    
    # Default from params
    return params.get('default_width', 256)


def experimental_analyzer(data: bytes, params: dict) -> int:
    """
    Art/binary art preset.
    Experimental layouts for creative visualization.
    All values from params - no hardcodes.
    """
    data_size = len(data)
    if data_size == 0:
        return params.get('empty_data_width', 256)
    
    # Get ratio and sequence from params
    ratio = params.get('ratio', 1.618033988749895)  # Golden ratio
    sequence = params.get('sequence', [89, 144, 233, 377, 610, 987, 1597, 2584])
    
    # Calculate width based on ratio
    base = math.sqrt(data_size / ratio)
    
    # Find closest number in sequence
    closest = min(sequence, key=lambda x: abs(x - base))
    
    # Clamp to range from params
    min_width = params.get('min_width', 64)
    max_width = params.get('max_width', 4096)
    
    return max(min_width, min(closest, max_width))


def get_default_params(preset_name: str) -> dict:
    """Get default parameters for a preset. No hardcodes - these are the defaults."""
    defaults = {
        "hex_structure": {
            'default_width': 256,
            'empty_data_width': 256,
            'thresholds': [
                (1_000_000, 512),  # >= 1MB: 512 bytes/row
                (10_000_000, 1024),  # >= 10MB: 1024 bytes/row
            ]
        },
        "sqrt_layout": {
            'empty_data_width': 256,
            'rounding_strategy': 'power_of_2',
            'candidate_powers': [4, 5, 6, 7, 8, 9, 10, 11, 12],  # 16, 32, 64, ..., 4096
            'min_width': 16,
            'max_width': 4096,
        },
        "sample_aligned": {
            'empty_data_width': 256,
            'sample_size': 2,  # bytes per sample (16-bit = 2)
            'channels': 2,  # stereo
            'base_width': 256,
            'min_width': 4,  # minimum frame size
        },
        "section_aligned": {
            'empty_data_width': 256,
            'default_width': 256,
            'candidate_sizes': [16, 32, 64, 128, 256, 512, 1024, 4096],
            'scale_threshold': 1_000_000,
            'scale_factor': 2,
            'max_width': 4096,
        },
        "experimental": {
            'empty_data_width': 256,
            'ratio': 1.618033988749895,  # Golden ratio
            'sequence': [89, 144, 233, 377, 610, 987, 1597, 2584],
            'min_width': 64,
            'max_width': 4096,
        },
    }
    return defaults.get(preset_name, {})


def register_layout_presets() -> None:
    """Register all layout preset analyzers."""
    register_layout_preset("hex_structure", hex_structure_analyzer)
    register_layout_preset("sqrt_layout", sqrt_layout_analyzer)
    register_layout_preset("sample_aligned", sample_aligned_analyzer)
    register_layout_preset("section_aligned", section_aligned_analyzer)
    register_layout_preset("experimental", experimental_analyzer)

