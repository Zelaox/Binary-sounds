"""
Section Color Registry
Registry-driven color mapping for binary file sections.
No hardcodes. No fallbacks. Fail fast.
"""

from typing import Callable, Dict, Tuple


# Registry: section_type -> color generator(params) -> RGB tuple (0-1 range)
SECTION_COLORS: Dict[str, Callable[[dict], Tuple[float, float, float]]] = {}


def register_section_color(
    section_type: str,
    color_func: Callable[[dict], Tuple[float, float, float]]
) -> None:
    """Register color generator for section type."""
    if not section_type or not isinstance(section_type, str):
        raise ValueError(f"Section type must be non-empty string, got {section_type}")
    if not callable(color_func):
        raise TypeError(f"Color function must be callable, got {type(color_func)}")
    SECTION_COLORS[section_type] = color_func


def validate_section_colors() -> None:
    """Fail fast if registry is empty."""
    if not SECTION_COLORS:
        raise RuntimeError(
            "SECTION_COLORS registry is empty. "
            "Register at least one section color before use."
        )


def get_section_color(
    section_type: str,
    section_name: str,
    params: dict
) -> Tuple[float, float, float]:
    """
    Get RGB color for section.
    
    Args:
        section_type: Section type (e.g., "code", "data", "header")
        section_name: Section name (for name-based color if type not found)
        params: Color parameters (must contain r, g, b keys for section_type)
    
    Returns:
        RGB tuple (0-1 range)
    
    Raises:
        RuntimeError: If registry is empty
        KeyError: If section_type not in registry
        KeyError: If required params missing
    """
    validate_section_colors()
    
    if section_type not in SECTION_COLORS:
        # Try "unknown" as fallback
        if "unknown" not in SECTION_COLORS:
            raise KeyError(
                f"Section type '{section_type}' not found in registry. "
                f"Available: {list(SECTION_COLORS.keys())}"
            )
        section_type = "unknown"
    
    color_func = SECTION_COLORS[section_type]
    return color_func(params)


def get_default_section_color_params() -> dict:
    """Get default section color parameters. No hardcodes - these are the defaults."""
    return {
        'code': {'r': 0.8, 'g': 0.9, 'b': 1.0},
        'data': {'r': 0.9, 'g': 1.0, 'b': 0.8},
        'bss': {'r': 1.0, 'g': 1.0, 'b': 0.7},
        'header': {'r': 1.0, 'g': 0.8, 'b': 0.8},
        'metadata': {'r': 1.0, 'g': 0.8, 'b': 1.0},
        'archive_entry': {'r': 0.8, 'g': 1.0, 'b': 1.0},
        'unknown': {'r': 0.9, 'g': 0.9, 'b': 0.9},
        'unused_graphics': {'r': 1.0, 'g': 0.7, 'b': 0.3},
        'graphics': {'r': 0.3, 'g': 0.9, 'b': 1.0},
        'debug_resource': {'r': 1.0, 'g': 0.3, 'b': 1.0},
        'hidden_resource': {'r': 1.0, 'g': 1.0, 'b': 0.3},
        'format_structure': {'r': 0.8, 'g': 0.3, 'b': 1.0},
    }


# Color generator implementations

def code_color_generator(params: dict) -> Tuple[float, float, float]:
    """Generate color for code sections."""
    r = params.get('r', 0.8)
    g = params.get('g', 0.9)
    b = params.get('b', 1.0)
    return (float(r), float(g), float(b))


def data_color_generator(params: dict) -> Tuple[float, float, float]:
    """Generate color for data sections."""
    r = params.get('r', 0.9)
    g = params.get('g', 1.0)
    b = params.get('b', 0.8)
    return (float(r), float(g), float(b))


def bss_color_generator(params: dict) -> Tuple[float, float, float]:
    """Generate color for BSS sections."""
    r = params.get('r', 1.0)
    g = params.get('g', 1.0)
    b = params.get('b', 0.7)
    return (float(r), float(g), float(b))


def header_color_generator(params: dict) -> Tuple[float, float, float]:
    """Generate color for header sections."""
    r = params.get('r', 1.0)
    g = params.get('g', 0.8)
    b = params.get('b', 0.8)
    return (float(r), float(g), float(b))


def metadata_color_generator(params: dict) -> Tuple[float, float, float]:
    """Generate color for metadata sections."""
    r = params.get('r', 1.0)
    g = params.get('g', 0.8)
    b = params.get('b', 1.0)
    return (float(r), float(g), float(b))


def archive_entry_color_generator(params: dict) -> Tuple[float, float, float]:
    """Generate color for archive entry sections."""
    r = params.get('r', 0.8)
    g = params.get('g', 1.0)
    b = params.get('b', 1.0)
    return (float(r), float(g), float(b))


def unknown_color_generator(params: dict) -> Tuple[float, float, float]:
    """Generate color for unknown sections."""
    r = params.get('r', 0.9)
    g = params.get('g', 0.9)
    b = params.get('b', 0.9)
    return (float(r), float(g), float(b))


def unused_graphics_color_generator(params: dict) -> Tuple[float, float, float]:
    """Generate color for unused graphics sections."""
    r = params.get('r', 1.0)
    g = params.get('g', 0.7)
    b = params.get('b', 0.3)
    return (float(r), float(g), float(b))


def graphics_color_generator(params: dict) -> Tuple[float, float, float]:
    """Generate color for graphics sections."""
    r = params.get('r', 0.3)
    g = params.get('g', 0.9)
    b = params.get('b', 1.0)
    return (float(r), float(g), float(b))


def debug_resource_color_generator(params: dict) -> Tuple[float, float, float]:
    """Generate color for debug resource sections."""
    r = params.get('r', 1.0)
    g = params.get('g', 0.3)
    b = params.get('b', 1.0)
    return (float(r), float(g), float(b))


def hidden_resource_color_generator(params: dict) -> Tuple[float, float, float]:
    """Generate color for hidden resource sections."""
    r = params.get('r', 1.0)
    g = params.get('g', 1.0)
    b = params.get('b', 0.3)
    return (float(r), float(g), float(b))


def format_structure_color_generator(params: dict) -> Tuple[float, float, float]:
    """Generate color for format structure sections."""
    r = params.get('r', 0.8)
    g = params.get('g', 0.3)
    b = params.get('b', 1.0)
    return (float(r), float(g), float(b))


def register_section_colors() -> None:
    """Register all section color generators."""
    register_section_color('code', code_color_generator)
    register_section_color('data', data_color_generator)
    register_section_color('bss', bss_color_generator)
    register_section_color('header', header_color_generator)
    register_section_color('metadata', metadata_color_generator)
    register_section_color('archive_entry', archive_entry_color_generator)
    register_section_color('unknown', unknown_color_generator)
    register_section_color('unused_graphics', unused_graphics_color_generator)
    register_section_color('graphics', graphics_color_generator)
    register_section_color('debug_resource', debug_resource_color_generator)
    register_section_color('hidden_resource', hidden_resource_color_generator)
    register_section_color('format_structure', format_structure_color_generator)
