"""
File Data Strategy Registry
Registry-driven file data access strategies.
No hardcodes. No fallbacks. Fail fast.
"""

from typing import Callable, Dict
from core.file_data_manager import FileDataManager, MemoryMappedFileManager, BytesFileManager


# Registry: strategy_name -> manager_factory(params) -> FileDataManager
FILE_DATA_STRATEGIES: Dict[str, Callable[[dict], FileDataManager]] = {}


def register_file_data_strategy(
    name: str,
    factory: Callable[[dict], FileDataManager]
) -> None:
    """Register a file data strategy factory."""
    if not name or not isinstance(name, str):
        raise ValueError(f"Strategy name must be non-empty string, got {name}")
    if not callable(factory):
        raise TypeError(f"Factory must be callable, got {type(factory)}")
    FILE_DATA_STRATEGIES[name] = factory


def validate_file_data_strategies() -> None:
    """Fail fast if registry is empty."""
    if not FILE_DATA_STRATEGIES:
        raise RuntimeError(
            "FILE_DATA_STRATEGIES registry is empty. "
            "Register at least one strategy before use."
        )


def create_file_data_manager(strategy_name: str, params: dict) -> FileDataManager:
    """
    Create file data manager from registry.
    
    Args:
        strategy_name: Strategy name from registry
        params: Strategy-specific parameters
    
    Returns:
        FileDataManager instance
    
    Raises:
        RuntimeError: If registry is empty
        KeyError: If strategy not found
    """
    validate_file_data_strategies()
    
    if strategy_name not in FILE_DATA_STRATEGIES:
        raise KeyError(
            f"File data strategy '{strategy_name}' not found. "
            f"Available: {list(FILE_DATA_STRATEGIES.keys())}"
        )
    
    factory = FILE_DATA_STRATEGIES[strategy_name]
    return factory(params)


def get_default_file_data_params() -> dict:
    """Get default file data parameters. No hardcodes - these are the defaults."""
    return {
        'memory_mapped': {
            'mode': 'r',
            'dtype': 'uint8',
        },
        'bytes': {
            'data': b'',
        },
    }


# Strategy factory implementations

def memory_mapped_factory(params: dict) -> FileDataManager:
    """Factory for memory-mapped file manager."""
    file_path = params.get('file_path')
    if not file_path:
        raise KeyError("params must contain 'file_path' key for memory_mapped strategy")
    
    # Merge with defaults
    default_params = get_default_file_data_params()['memory_mapped']
    merged_params = {**default_params, **params}
    
    return MemoryMappedFileManager(file_path, merged_params)


def bytes_factory(params: dict) -> FileDataManager:
    """Factory for bytes file manager."""
    # Merge with defaults
    default_params = get_default_file_data_params()['bytes']
    merged_params = {**default_params, **params}
    
    return BytesFileManager(merged_params)


def register_file_data_strategies() -> None:
    """Register all file data strategies."""
    register_file_data_strategy('memory_mapped', memory_mapped_factory)
    register_file_data_strategy('bytes', bytes_factory)
