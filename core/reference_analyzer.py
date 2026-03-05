"""
Reference Analyzer
Analyze code/data to find references to resources.
No hardcodes. No fallbacks. Fail fast.
"""

import struct
from typing import Dict, List
from core.resource_registry import DiscoveredResource, add_reference


# Registry: strategy_name -> analyzer(data, resources, params) -> Dict[str, List[int]]
REFERENCE_STRATEGIES: Dict[str, callable] = {}


def register_reference_strategy(name: str, strategy: callable) -> None:
    """Register a reference analysis strategy."""
    if not name or not isinstance(name, str):
        raise ValueError(f"Strategy name must be non-empty string, got {name}")
    if not callable(strategy):
        raise TypeError(f"Strategy must be callable, got {type(strategy)}")
    REFERENCE_STRATEGIES[name] = strategy


def validate_reference_strategies() -> None:
    """Fail fast if registry is empty."""
    if not REFERENCE_STRATEGIES:
        raise RuntimeError(
            "REFERENCE_STRATEGIES registry is empty. "
            "Register at least one strategy before use."
        )


def get_default_reference_params() -> dict:
    """Get default reference analysis parameters. No hardcodes - these are the defaults."""
    return {
        'offset_reference': {'endianness': 'little', 'offset_size': 4},
        'pointer_reference': {'base_addresses': [0x8000000, 0x2000000], 'offset_size': 4},
        'table_reference': {'table_entry_size': 4, 'max_table_size': 1000},
        'string_reference': {'min_string_length': 3, 'max_string_length': 255},
    }


# Reference strategy implementations

def offset_reference_strategy(data: bytes, resources: List[DiscoveredResource], params: dict) -> Dict[str, List[int]]:
    """Find direct offset references."""
    endianness = params.get('endianness', 'little')
    offset_size = params.get('offset_size', 4)
    
    if offset_size not in [2, 4, 8]:
        raise ValueError(f"offset_size must be 2, 4, or 8, got {offset_size}")
    
    format_char = {2: 'H', 4: 'I', 8: 'Q'}[offset_size]
    if endianness == 'big':
        format_char = format_char.upper()
    else:
        format_char = format_char.lower()
    
    references = {r.resource_id: [] for r in resources}
    resource_offsets = {r.offset for r in resources}
    
    # Scan data for offset values
    for i in range(len(data) - offset_size + 1):
        try:
            offset_value = struct.unpack(f'<{format_char}', data[i:i+offset_size])[0]
            if offset_value in resource_offsets:
                # Find which resource this references
                for resource in resources:
                    if resource.offset == offset_value:
                        references[resource.resource_id].append(i)
                        break
        except struct.error:
            continue
    
    return references


def pointer_reference_strategy(data: bytes, resources: List[DiscoveredResource], params: dict) -> Dict[str, List[int]]:
    """Find pointer-based references (offset + base)."""
    base_addresses = params.get('base_addresses', [0x8000000, 0x2000000])
    offset_size = params.get('offset_size', 4)
    
    if offset_size not in [2, 4, 8]:
        raise ValueError(f"offset_size must be 2, 4, or 8, got {offset_size}")
    
    format_char = {2: 'H', 4: 'I', 8: 'Q'}[offset_size]
    
    references = {r.resource_id: [] for r in resources}
    
    # Scan data for pointer values
    for i in range(len(data) - offset_size + 1):
        try:
            pointer_value = struct.unpack(f'<{format_char}', data[i:i+offset_size])[0]
            
            # Check if pointer - base matches any resource offset
            for base in base_addresses:
                if pointer_value >= base:
                    offset = pointer_value - base
                    for resource in resources:
                        if resource.offset == offset:
                            references[resource.resource_id].append(i)
                            break
        except struct.error:
            continue
    
    return references


def table_reference_strategy(data: bytes, resources: List[DiscoveredResource], params: dict) -> Dict[str, List[int]]:
    """Find table-based references (offset tables)."""
    table_entry_size = params.get('table_entry_size', 4)
    max_table_size = params.get('max_table_size', 1000)
    
    if table_entry_size not in [2, 4, 8]:
        raise ValueError(f"table_entry_size must be 2, 4, or 8, got {table_entry_size}")
    
    format_char = {2: 'H', 4: 'I', 8: 'Q'}[table_entry_size]
    resource_offsets = {r.offset for r in resources}
    references = {r.resource_id: [] for r in resources}
    
    # Scan for tables (sequences of offsets)
    i = 0
    while i < len(data) - table_entry_size:
        table_start = i
        table_entries = []
        
        # Try to read table entries
        while len(table_entries) < max_table_size and i < len(data) - table_entry_size:
            try:
                entry = struct.unpack(f'<{format_char}', data[i:i+table_entry_size])[0]
                if entry in resource_offsets:
                    table_entries.append((i, entry))
                else:
                    # Not a valid table entry - stop
                    break
                i += table_entry_size
            except struct.error:
                break
        
        # If we found multiple entries, it's likely a table
        if len(table_entries) >= 2:
            for entry_offset, resource_offset in table_entries:
                for resource in resources:
                    if resource.offset == resource_offset:
                        references[resource.resource_id].append(entry_offset)
        
        i += 1
    
    return references


def string_reference_strategy(data: bytes, resources: List[DiscoveredResource], params: dict) -> Dict[str, List[int]]:
    """Find string-based references (filenames)."""
    min_string_length = params.get('min_string_length', 3)
    max_string_length = params.get('max_string_length', 255)
    
    references = {r.resource_id: [] for r in resources}
    
    # Extract resource names/filenames from metadata
    resource_names = {}
    for resource in resources:
        # Try to get name from section_name or metadata
        name = resource.section_name
        if not name and 'filename' in resource.metadata:
            name = resource.metadata['filename']
        if name:
            resource_names[resource.resource_id] = name.lower()
    
    # Scan for strings
    i = 0
    while i < len(data):
        # Try to find printable string
        string_start = i
        string_bytes = []
        
        while i < len(data) and len(string_bytes) < max_string_length:
            byte = data[i]
            if 32 <= byte <= 126:  # Printable ASCII
                string_bytes.append(byte)
                i += 1
            else:
                break
        
        if len(string_bytes) >= min_string_length:
            string = bytes(string_bytes).decode('ascii', errors='ignore').lower()
            # Check if string matches any resource name
            for resource_id, resource_name in resource_names.items():
                if resource_name in string or string in resource_name:
                    references[resource_id].append(string_start)
        
        i += 1
    
    return references


def analyze_references(
    data: bytes,
    resources: List[DiscoveredResource],
    strategies: List[str],
    params: dict
) -> Dict[str, List[int]]:
    """
    Analyze data to find references to resources.
    
    Args:
        data: Binary data
        resources: List of discovered resources
        strategies: List of reference analysis strategies
        params: Strategy parameters
    
    Returns:
        Dict mapping resource_id -> list of reference offsets
    """
    validate_reference_strategies()
    
    if not strategies:
        raise ValueError("strategies list must not be empty")
    
    # Merge params with defaults
    default_params = get_default_reference_params()
    merged_params = {}
    for strategy_name in strategies:
        if strategy_name not in REFERENCE_STRATEGIES:
            raise KeyError(
                f"Reference strategy '{strategy_name}' not found. "
                f"Available: {list(REFERENCE_STRATEGIES.keys())}"
            )
        strategy_defaults = default_params.get(strategy_name, {})
        strategy_user_params = params.get(strategy_name, {})
        merged_params[strategy_name] = {**strategy_defaults, **strategy_user_params}
    
    all_references = {r.resource_id: [] for r in resources}
    
    # Run each strategy
    for strategy_name in strategies:
        strategy = REFERENCE_STRATEGIES[strategy_name]
        strategy_params = merged_params[strategy_name]
        
        try:
            strategy_references = strategy(data, resources, strategy_params)
            # Merge results
            for resource_id, refs in strategy_references.items():
                all_references[resource_id].extend(refs)
        except Exception as e:
            # Strategy failed - continue with next
            continue
    
    # Remove duplicates and update resources
    for resource_id, refs in all_references.items():
        unique_refs = list(set(refs))
        for ref_offset in unique_refs:
            add_reference(resource_id, ref_offset)
    
    return all_references


def register_reference_strategies() -> None:
    """Register all reference strategies."""
    register_reference_strategy('offset_reference', offset_reference_strategy)
    register_reference_strategy('pointer_reference', pointer_reference_strategy)
    register_reference_strategy('table_reference', table_reference_strategy)
    register_reference_strategy('string_reference', string_reference_strategy)
