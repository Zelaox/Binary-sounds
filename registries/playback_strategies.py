"""
Playback Strategy Registry
Registry-driven playback step size strategies.
No hardcodes. No fallbacks. Fail fast.
"""

from typing import Callable, Dict


# Registry: strategy_name -> step_calculator(file_size, params) -> step_size
PLAYBACK_STRATEGIES: Dict[str, Callable[[int, dict], int]] = {}


def register_playback_strategy(
    name: str,
    calculator: Callable[[int, dict], int]
) -> None:
    """Register a playback strategy calculator."""
    if not name or not isinstance(name, str):
        raise ValueError(f"Strategy name must be non-empty string, got {name}")
    if not callable(calculator):
        raise TypeError(f"Calculator must be callable, got {type(calculator)}")
    PLAYBACK_STRATEGIES[name] = calculator


def validate_playback_strategies() -> None:
    """Fail fast if registry is empty."""
    if not PLAYBACK_STRATEGIES:
        raise RuntimeError(
            "PLAYBACK_STRATEGIES registry is empty. "
            "Register at least one strategy before use."
        )


def calculate_step_size(strategy_name: str, file_size: int, params: dict) -> int:
    """
    Calculate playback step size from registry.
    
    Args:
        strategy_name: Strategy name from registry
        file_size: Total file size in bytes
        params: Strategy-specific parameters
    
    Returns:
        int: Step size in bytes
    
    Raises:
        RuntimeError: If registry is empty
        KeyError: If strategy not found
    """
    validate_playback_strategies()
    
    if strategy_name not in PLAYBACK_STRATEGIES:
        raise KeyError(
            f"Playback strategy '{strategy_name}' not found. "
            f"Available: {list(PLAYBACK_STRATEGIES.keys())}"
        )
    
    calculator = PLAYBACK_STRATEGIES[strategy_name]
    return calculator(file_size, params)


def get_default_playback_params() -> dict:
    """Get default playback parameters. No hardcodes - these are the defaults."""
    return {
        'fixed_step': {
            'step_size': 1024,
        },
        'adaptive_step': {
            'min_step': 1,
            'max_step': 65536,
            'step_ratio': 0.0001,  # step = file_size * step_ratio, clamped to min/max
        },
        'time_based': {
            'bytes_per_second': 10000,
            'tick_interval_ms': 100,
        },
    }


# Strategy implementations

def fixed_step_calculator(file_size: int, params: dict) -> int:
    """Fixed step size from params."""
    step_size = params.get('step_size')
    if step_size is None:
        raise KeyError("params must contain 'step_size' key for fixed_step strategy")
    step_size = int(step_size)
    if step_size < 1:
        raise ValueError(f"step_size must be >= 1, got {step_size}")
    return step_size


def adaptive_step_calculator(file_size: int, params: dict) -> int:
    """Adaptive step size calculated from file size."""
    default_params = get_default_playback_params()['adaptive_step']
    merged_params = {**default_params, **params}
    
    min_step = int(merged_params['min_step'])
    max_step = int(merged_params['max_step'])
    step_ratio = float(merged_params['step_ratio'])
    
    if min_step < 1:
        raise ValueError(f"min_step must be >= 1, got {min_step}")
    if max_step < min_step:
        raise ValueError(f"max_step must be >= min_step, got {max_step} < {min_step}")
    if step_ratio <= 0:
        raise ValueError(f"step_ratio must be > 0, got {step_ratio}")
    
    calculated_step = int(file_size * step_ratio)
    return max(min_step, min(calculated_step, max_step))


def time_based_calculator(file_size: int, params: dict) -> int:
    """Time-based step size from bytes-per-second rate."""
    default_params = get_default_playback_params()['time_based']
    merged_params = {**default_params, **params}
    
    bytes_per_second = float(merged_params['bytes_per_second'])
    tick_interval_ms = float(merged_params['tick_interval_ms'])
    
    if bytes_per_second <= 0:
        raise ValueError(f"bytes_per_second must be > 0, got {bytes_per_second}")
    if tick_interval_ms <= 0:
        raise ValueError(f"tick_interval_ms must be > 0, got {tick_interval_ms}")
    
    # Calculate bytes per tick
    bytes_per_tick = int((bytes_per_second * tick_interval_ms) / 1000.0)
    return max(1, bytes_per_tick)


def register_playback_strategies() -> None:
    """Register all playback strategies."""
    register_playback_strategy('fixed_step', fixed_step_calculator)
    register_playback_strategy('adaptive_step', adaptive_step_calculator)
    register_playback_strategy('time_based', time_based_calculator)
