"""
Binary Parser Engine
Registry-driven binary format detection and parsing.
No hardcodes. No fallbacks. Fail fast.
"""

from typing import Callable, Dict, Optional


# Registry - must be populated before use
BINARY_PARSERS: Dict[str, Callable[[bytes], dict]] = {}


def validate_binary_parsers():
    """Fail fast if registry is empty."""
    if not BINARY_PARSERS:
        raise RuntimeError(
            "BINARY_PARSERS registry is empty. Register binary parsers before use."
        )


def detect_format(data: bytes) -> Optional[str]:
    """
    Detect binary format from magic bytes.
    
    Args:
        data: Raw binary data
    
    Returns:
        Format name (str) if detected, None if no match.
        No fallback - returns None if no parser matches.
    
    Raises:
        RuntimeError: If registry is empty
    """
    validate_binary_parsers()
    
    if len(data) == 0:
        return None
    
    # Try each parser in registry
    for format_name, parser_func in BINARY_PARSERS.items():
        try:
            result = parser_func(data)
            if isinstance(result, dict) and result.get('is_valid', False):
                return format_name
        except (ValueError, IndexError, KeyError):
            # Parser failed (data too short, invalid format, etc.)
            # Try next parser
            continue
        except Exception:
            # Unexpected error - skip this parser
            continue
    
    # No match found
    return None


def parse_binary(data: bytes, format_name: str) -> dict:
    """
    Parse binary data with specified parser.
    
    Args:
        data: Raw binary data
        format_name: Parser name from BINARY_PARSERS registry
    
    Returns:
        dict: Structure information (format_name, is_valid, header_info, sections, metadata)
    
    Raises:
        KeyError: If format_name is not registered
        RuntimeError: If registry is empty
        ValueError: If parser raises ValueError (e.g., data too short)
    """
    validate_binary_parsers()
    
    if format_name not in BINARY_PARSERS:
        raise KeyError(
            f"Binary parser '{format_name}' not found in BINARY_PARSERS registry. "
            f"Available: {list(BINARY_PARSERS.keys())}"
        )
    
    parser_func = BINARY_PARSERS[format_name]
    
    try:
        result = parser_func(data)
        
        # Validate result structure
        if not isinstance(result, dict):
            raise ValueError(f"Parser '{format_name}' did not return dict")
        
        # Ensure required keys exist
        if 'format_name' not in result:
            result['format_name'] = format_name
        if 'is_valid' not in result:
            result['is_valid'] = False
        
        return result
    except ValueError as e:
        # Re-raise ValueError from parser (data too short, invalid format, etc.)
        raise ValueError(f"Parser '{format_name}' failed: {e}") from e
    except Exception as e:
        raise ValueError(f"Parser '{format_name}' raised unexpected error: {e}") from e
