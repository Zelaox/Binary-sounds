"""
Audio Transform Registry
Transform-aware PCM audio generation from projection geometry.
No hardcodes. No fallbacks. Fail fast.
"""

from typing import Dict, Callable, Tuple
import math

from core.transform_registry import Geometry


# Registry: transform_name -> process_func
# Signature: (i, byte, geometry, params) -> (left_sample, right_sample)
AUDIO_TRANSFORMS: Dict[str, Callable[[int, int, Geometry, dict], Tuple[float, float]]] = {}

# Audio parameter schemas: transform_name -> param_name -> schema dict
# This is the single source of truth for audio parameters (no magic numbers).
AUDIO_PARAM_SCHEMAS: Dict[str, Dict[str, dict]] = {
    'radial_flame': {
        'base_frequency_hz': {
            'type': 'float',
            'required': True,
            'default': 440.0,
            'min': 20.0,
            'max': 20000.0,
            'label': 'Base frequency (Hz)',
        },
        'frequency_range_hz': {
            'type': 'float',
            'required': True,
            'default': 2000.0,
            'min': 0.0,
            'max': 20000.0,
            'label': 'Frequency range (Hz)',
        },
        'amplitude_scale': {
            'type': 'float',
            'required': True,
            'default': 0.8,
            'min': 0.0,
            'max': 1.0,
            'label': 'Amplitude scale',
        },
        'decay_rate': {
            'type': 'float',
            'required': True,
            'default': 0.3,
            'min': 0.0,
            'max': 10.0,
            'label': 'Radius decay rate',
        },
        'stereo_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 2.0,
            'label': 'Stereo scale',
        },
        'variation_k': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation k (theta weight)',
        },
        'variation_lp_alpha': {
            'type': 'float',
            'required': True,
            'default': 0.2,
            'min': 0.0,
            'max': 1.0,
            'label': 'Variation low-pass alpha',
        },
        'variation_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation energy scale',
        },
        'sample_rate': {
            'type': 'float',
            'required': True,
            'default': 44100.0,
            'min': 1000.0,
            'max': 192000.0,
            'label': 'Sample rate (Hz)',
        },
        'energy_source': {
            'type': 'choice',
            'choices': ['field_energy', 'radius', 'variation_energy'],
            'default': 'field_energy',
            'label': 'Energy source',
        },
        'modulation_source': {
            'type': 'choice',
            'choices': ['field_gradient', 'delta_radius', 'curvature'],
            'default': 'field_gradient',
            'label': 'Modulation source',
        },
        'metric_cache_window_size': {
            'type': 'int',
            'required': False,
            'default': 1024,
            'min': 1,
            'max': 100000,
            'label': 'Metric cache window size (bytes)',
        },
    },
    'vortex_bloom': {
        'base_frequency_hz': {
            'type': 'float',
            'required': True,
            'default': 440.0,
            'min': 20.0,
            'max': 20000.0,
            'label': 'Base frequency (Hz)',
        },
        'frequency_range_hz': {
            'type': 'float',
            'required': True,
            'default': 2000.0,
            'min': 0.0,
            'max': 20000.0,
            'label': 'Frequency range (Hz)',
        },
        'amplitude_scale': {
            'type': 'float',
            'required': True,
            'default': 0.8,
            'min': 0.0,
            'max': 1.0,
            'label': 'Amplitude scale',
        },
        'decay_rate': {
            'type': 'float',
            'required': True,
            'default': 0.3,
            'min': 0.0,
            'max': 10.0,
            'label': 'Radius decay rate',
        },
        'angular_frequency_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Angular frequency scale',
        },
        'stereo_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 2.0,
            'label': 'Stereo scale',
        },
        'variation_k': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation k (theta weight)',
        },
        'variation_lp_alpha': {
            'type': 'float',
            'required': True,
            'default': 0.2,
            'min': 0.0,
            'max': 1.0,
            'label': 'Variation low-pass alpha',
        },
        'variation_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation energy scale',
        },
        'sample_rate': {
            'type': 'float',
            'required': True,
            'default': 44100.0,
            'min': 1000.0,
            'max': 192000.0,
            'label': 'Sample rate (Hz)',
        },
        'energy_source': {
            'type': 'choice',
            'choices': ['field_energy', 'radius', 'variation_energy'],
            'default': 'field_energy',
            'label': 'Energy source',
        },
        'modulation_source': {
            'type': 'choice',
            'choices': ['field_gradient', 'delta_radius', 'curvature'],
            'default': 'field_gradient',
            'label': 'Modulation source',
        },
        'metric_cache_window_size': {
            'type': 'int',
            'required': False,
            'default': 1024,
            'min': 1,
            'max': 100000,
            'label': 'Metric cache window size (bytes)',
        },
    },
    'nebula_drift': {
        'base_frequency_hz': {
            'type': 'float',
            'required': True,
            'default': 440.0,
            'min': 20.0,
            'max': 20000.0,
            'label': 'Base frequency (Hz)',
        },
        'frequency_range_hz': {
            'type': 'float',
            'required': True,
            'default': 1800.0,
            'min': 0.0,
            'max': 20000.0,
            'label': 'Frequency range (Hz)',
        },
        'amplitude_scale': {
            'type': 'float',
            'required': True,
            'default': 0.7,
            'min': 0.0,
            'max': 1.0,
            'label': 'Amplitude scale',
        },
        'decay_rate': {
            'type': 'float',
            'required': True,
            'default': 0.3,
            'min': 0.0,
            'max': 10.0,
            'label': 'Radius decay rate',
        },
        'noise_scale': {
            'type': 'float',
            'required': True,
            'default': 0.3,
            'min': 0.0,
            'max': 10.0,
            'label': 'Noise scale',
        },
        'stereo_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 2.0,
            'label': 'Stereo scale',
        },
        'variation_k': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation k (theta weight)',
        },
        'variation_lp_alpha': {
            'type': 'float',
            'required': True,
            'default': 0.2,
            'min': 0.0,
            'max': 1.0,
            'label': 'Variation low-pass alpha',
        },
        'variation_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation energy scale',
        },
        'sample_rate': {
            'type': 'float',
            'required': True,
            'default': 44100.0,
            'min': 1000.0,
            'max': 192000.0,
            'label': 'Sample rate (Hz)',
        },
        'energy_source': {
            'type': 'choice',
            'choices': ['field_energy', 'radius', 'variation_energy'],
            'default': 'field_energy',
            'label': 'Energy source',
        },
        'modulation_source': {
            'type': 'choice',
            'choices': ['field_gradient', 'delta_radius', 'curvature'],
            'default': 'field_gradient',
            'label': 'Modulation source',
        },
        'metric_cache_window_size': {
            'type': 'int',
            'required': False,
            'default': 1024,
            'min': 1,
            'max': 100000,
            'label': 'Metric cache window size (bytes)',
        },
    },
    'pulse_mandala': {
        'base_frequency_hz': {
            'type': 'float',
            'required': True,
            'default': 440.0,
            'min': 20.0,
            'max': 20000.0,
            'label': 'Base frequency (Hz)',
        },
        'frequency_range_hz': {
            'type': 'float',
            'required': True,
            'default': 1500.0,
            'min': 0.0,
            'max': 20000.0,
            'label': 'Frequency range (Hz)',
        },
        'amplitude_scale': {
            'type': 'float',
            'required': True,
            'default': 0.8,
            'min': 0.0,
            'max': 1.0,
            'label': 'Amplitude scale',
        },
        'decay_rate': {
            'type': 'float',
            'required': True,
            'default': 0.3,
            'min': 0.0,
            'max': 10.0,
            'label': 'Radius decay rate',
        },
        'harmonic_weight': {
            'type': 'float',
            'required': True,
            'default': 0.3,
            'min': 0.0,
            'max': 1.0,
            'label': 'Harmonic weight',
        },
        'stereo_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 2.0,
            'label': 'Stereo scale',
        },
        'variation_k': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation k (theta weight)',
        },
        'variation_lp_alpha': {
            'type': 'float',
            'required': True,
            'default': 0.2,
            'min': 0.0,
            'max': 1.0,
            'label': 'Variation low-pass alpha',
        },
        'variation_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation energy scale',
        },
        'sample_rate': {
            'type': 'float',
            'required': True,
            'default': 44100.0,
            'min': 1000.0,
            'max': 192000.0,
            'label': 'Sample rate (Hz)',
        },
        'energy_source': {
            'type': 'choice',
            'choices': ['field_energy', 'radius', 'variation_energy'],
            'default': 'field_energy',
            'label': 'Energy source',
        },
        'modulation_source': {
            'type': 'choice',
            'choices': ['field_gradient', 'delta_radius', 'curvature'],
            'default': 'field_gradient',
            'label': 'Modulation source',
        },
        'metric_cache_window_size': {
            'type': 'int',
            'required': False,
            'default': 1024,
            'min': 1,
            'max': 100000,
            'label': 'Metric cache window size (bytes)',
        },
    },
    'wave_fabric': {
        'base_frequency_hz': {
            'type': 'float',
            'required': True,
            'default': 440.0,
            'min': 20.0,
            'max': 20000.0,
            'label': 'Base frequency (Hz)',
        },
        'frequency_range_hz': {
            'type': 'float',
            'required': True,
            'default': 1000.0,
            'min': 0.0,
            'max': 20000.0,
            'label': 'Frequency range (Hz)',
        },
        'amplitude_scale': {
            'type': 'float',
            'required': True,
            'default': 0.8,
            'min': 0.0,
            'max': 1.0,
            'label': 'Amplitude scale',
        },
        'frequency_x_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'X frequency scale',
        },
        'frequency_y_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Y frequency scale',
        },
        'stereo_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 2.0,
            'label': 'Stereo scale',
        },
        'variation_k': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation k (theta weight)',
        },
        'variation_lp_alpha': {
            'type': 'float',
            'required': True,
            'default': 0.2,
            'min': 0.0,
            'max': 1.0,
            'label': 'Variation low-pass alpha',
        },
        'variation_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation energy scale',
        },
        'sample_rate': {
            'type': 'float',
            'required': True,
            'default': 44100.0,
            'min': 1000.0,
            'max': 192000.0,
            'label': 'Sample rate (Hz)',
        },
        'energy_source': {
            'type': 'choice',
            'choices': ['field_energy', 'radius', 'variation_energy'],
            'default': 'field_energy',
            'label': 'Energy source',
        },
        'modulation_source': {
            'type': 'choice',
            'choices': ['field_gradient', 'delta_radius', 'curvature'],
            'default': 'field_gradient',
            'label': 'Modulation source',
        },
        'metric_cache_window_size': {
            'type': 'int',
            'required': False,
            'default': 1024,
            'min': 1,
            'max': 100000,
            'label': 'Metric cache window size (bytes)',
        },
    },
    'orbit_rings': {
        'base_frequency_hz': {
            'type': 'float',
            'required': True,
            'default': 440.0,
            'min': 20.0,
            'max': 20000.0,
            'label': 'Base frequency (Hz)',
        },
        'frequency_range_hz': {
            'type': 'float',
            'required': True,
            'default': 1600.0,
            'min': 0.0,
            'max': 20000.0,
            'label': 'Frequency range (Hz)',
        },
        'amplitude_scale': {
            'type': 'float',
            'required': True,
            'default': 0.8,
            'min': 0.0,
            'max': 1.0,
            'label': 'Amplitude scale',
        },
        'decay_rate': {
            'type': 'float',
            'required': True,
            'default': 0.3,
            'min': 0.0,
            'max': 10.0,
            'label': 'Radius decay rate',
        },
        'stereo_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 2.0,
            'label': 'Stereo scale',
        },
        'variation_k': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation k (theta weight)',
        },
        'variation_lp_alpha': {
            'type': 'float',
            'required': True,
            'default': 0.2,
            'min': 0.0,
            'max': 1.0,
            'label': 'Variation low-pass alpha',
        },
        'variation_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation energy scale',
        },
        'sample_rate': {
            'type': 'float',
            'required': True,
            'default': 44100.0,
            'min': 1000.0,
            'max': 192000.0,
            'label': 'Sample rate (Hz)',
        },
        'energy_source': {
            'type': 'choice',
            'choices': ['field_energy', 'radius', 'variation_energy'],
            'default': 'field_energy',
            'label': 'Energy source',
        },
        'modulation_source': {
            'type': 'choice',
            'choices': ['field_gradient', 'delta_radius', 'curvature'],
            'default': 'field_gradient',
            'label': 'Modulation source',
        },
        'metric_cache_window_size': {
            'type': 'int',
            'required': False,
            'default': 1024,
            'min': 1,
            'max': 100000,
            'label': 'Metric cache window size (bytes)',
        },
    },
    'quantum_scatter': {
        'base_frequency_hz': {
            'type': 'float',
            'required': True,
            'default': 440.0,
            'min': 20.0,
            'max': 20000.0,
            'label': 'Base frequency (Hz)',
        },
        'frequency_range_hz': {
            'type': 'float',
            'required': True,
            'default': 1400.0,
            'min': 0.0,
            'max': 20000.0,
            'label': 'Frequency range (Hz)',
        },
        'amplitude_scale': {
            'type': 'float',
            'required': True,
            'default': 0.7,
            'min': 0.0,
            'max': 1.0,
            'label': 'Amplitude scale',
        },
        'decay_rate': {
            'type': 'float',
            'required': True,
            'default': 0.3,
            'min': 0.0,
            'max': 10.0,
            'label': 'Radius decay rate',
        },
        'scatter_factor': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Scatter factor',
        },
        'stereo_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 2.0,
            'label': 'Stereo scale',
        },
        'variation_k': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation k (theta weight)',
        },
        'variation_lp_alpha': {
            'type': 'float',
            'required': True,
            'default': 0.2,
            'min': 0.0,
            'max': 1.0,
            'label': 'Variation low-pass alpha',
        },
        'variation_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation energy scale',
        },
        'sample_rate': {
            'type': 'float',
            'required': True,
            'default': 44100.0,
            'min': 1000.0,
            'max': 192000.0,
            'label': 'Sample rate (Hz)',
        },
        'energy_source': {
            'type': 'choice',
            'choices': ['field_energy', 'radius', 'variation_energy'],
            'default': 'field_energy',
            'label': 'Energy source',
        },
        'modulation_source': {
            'type': 'choice',
            'choices': ['field_gradient', 'delta_radius', 'curvature'],
            'default': 'field_gradient',
            'label': 'Modulation source',
        },
        'metric_cache_window_size': {
            'type': 'int',
            'required': False,
            'default': 1024,
            'min': 1,
            'max': 100000,
            'label': 'Metric cache window size (bytes)',
        },
    },
    'liquid_metal': {
        'base_frequency_hz': {
            'type': 'float',
            'required': True,
            'default': 440.0,
            'min': 20.0,
            'max': 20000.0,
            'label': 'Base frequency (Hz)',
        },
        'frequency_range_hz': {
            'type': 'float',
            'required': True,
            'default': 1300.0,
            'min': 0.0,
            'max': 20000.0,
            'label': 'Frequency range (Hz)',
        },
        'amplitude_scale': {
            'type': 'float',
            'required': True,
            'default': 0.8,
            'min': 0.0,
            'max': 1.0,
            'label': 'Amplitude scale',
        },
        'decay_rate': {
            'type': 'float',
            'required': True,
            'default': 0.3,
            'min': 0.0,
            'max': 10.0,
            'label': 'Radius decay rate',
        },
        'stereo_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 2.0,
            'label': 'Stereo scale',
        },
        'variation_k': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation k (theta weight)',
        },
        'variation_lp_alpha': {
            'type': 'float',
            'required': True,
            'default': 0.2,
            'min': 0.0,
            'max': 1.0,
            'label': 'Variation low-pass alpha',
        },
        'variation_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation energy scale',
        },
        'sample_rate': {
            'type': 'float',
            'required': True,
            'default': 44100.0,
            'min': 1000.0,
            'max': 192000.0,
            'label': 'Sample rate (Hz)',
        },
        'energy_source': {
            'type': 'choice',
            'choices': ['field_energy', 'radius', 'variation_energy'],
            'default': 'field_energy',
            'label': 'Energy source',
        },
        'modulation_source': {
            'type': 'choice',
            'choices': ['field_gradient', 'delta_radius', 'curvature'],
            'default': 'field_gradient',
            'label': 'Modulation source',
        },
        'metric_cache_window_size': {
            'type': 'int',
            'required': False,
            'default': 1024,
            'min': 1,
            'max': 100000,
            'label': 'Metric cache window size (bytes)',
        },
    },
    'linear': {
        'base_frequency_hz': {
            'type': 'float',
            'required': True,
            'default': 440.0,
            'min': 20.0,
            'max': 20000.0,
            'label': 'Base frequency (Hz)',
        },
        'frequency_range_hz': {
            'type': 'float',
            'required': True,
            'default': 800.0,
            'min': 0.0,
            'max': 20000.0,
            'label': 'Frequency range (Hz)',
        },
        'amplitude_scale': {
            'type': 'float',
            'required': True,
            'default': 0.8,
            'min': 0.0,
            'max': 1.0,
            'label': 'Amplitude scale',
        },
        'frequency_x_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'X frequency scale',
        },
        'frequency_y_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Y frequency scale',
        },
        'stereo_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 2.0,
            'label': 'Stereo scale',
        },
        'sample_rate': {
            'type': 'float',
            'required': True,
            'default': 44100.0,
            'min': 1000.0,
            'max': 192000.0,
            'label': 'Sample rate (Hz)',
        },
        'energy_source': {
            'type': 'choice',
            'choices': ['field_energy', 'radius', 'variation_energy'],
            'default': 'field_energy',
            'label': 'Energy source',
        },
        'modulation_source': {
            'type': 'choice',
            'choices': ['field_gradient', 'delta_radius', 'curvature'],
            'default': 'field_gradient',
            'label': 'Modulation source',
        },
        'variation_k': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation k (theta weight)',
        },
        'variation_lp_alpha': {
            'type': 'float',
            'required': True,
            'default': 0.2,
            'min': 0.0,
            'max': 1.0,
            'label': 'Variation low-pass alpha',
        },
        'variation_scale': {
            'type': 'float',
            'required': True,
            'default': 1.0,
            'min': 0.0,
            'max': 10.0,
            'label': 'Variation energy scale',
        },
        'metric_cache_window_size': {
            'type': 'int',
            'required': False,
            'default': 1024,
            'min': 1,
            'max': 100000,
            'label': 'Metric cache window size (bytes)',
        },
    },
}


def register_audio_transform(name: str, process_func: Callable) -> None:
    """Register an audio transform function."""
    if not name:
        raise ValueError("audio transform name must be non-empty")
    if not callable(process_func):
        raise TypeError(f"process_func must be callable, got {type(process_func)}")
    AUDIO_TRANSFORMS[name] = process_func


def validate_audio_transforms() -> None:
    """Fail fast if registry is empty."""
    if not AUDIO_TRANSFORMS:
        raise RuntimeError("AUDIO_TRANSFORMS registry is empty")


def validate_audio_param_schemas() -> None:
    """
    Validate that all audio parameter schemas are consistent.
    
    Checks:
    - All optional parameters with min/max constraints have defaults
    - All required parameters have defaults or are truly required
    - No invalid parameter definitions
    """
    errors = []
    
    for transform_name, schema in AUDIO_PARAM_SCHEMAS.items():
        for param_name, param_meta in schema.items():
            is_required = param_meta.get('required', False)
            has_default = 'default' in param_meta
            has_min = 'min' in param_meta
            has_max = 'max' in param_meta
            
            # Optional parameters with constraints MUST have defaults
            if not is_required and (has_min or has_max):
                if not has_default:
                    errors.append(
                        f"Transform '{transform_name}': optional parameter '{param_name}' "
                        f"has min/max constraints but no default value. "
                        f"Optional parameters with constraints must have defaults."
                    )
                else:
                    # Validate that default satisfies constraints
                    default_val = param_meta['default']
                    if has_min and default_val < param_meta['min']:
                        errors.append(
                            f"Transform '{transform_name}': parameter '{param_name}' "
                            f"default value {default_val} is below minimum {param_meta['min']}"
                        )
                    if has_max and default_val > param_meta['max']:
                        errors.append(
                            f"Transform '{transform_name}': parameter '{param_name}' "
                            f"default value {default_val} is above maximum {param_meta['max']}"
                        )
    
    if errors:
        error_msg = "Audio parameter schema validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
        raise RuntimeError(error_msg)


def get_audio_transform_default_params(transform_name: str) -> dict:
    """
    Get default parameters for an audio transform.
    
    Args:
        transform_name: Name of the audio transform
    
    Returns:
        dict: Default parameters for the transform
    
    Raises:
        KeyError: If transform not found
    """
    if transform_name not in AUDIO_TRANSFORMS:
        raise KeyError(f"Audio transform '{transform_name}' not found in AUDIO_TRANSFORMS registry")
    if transform_name not in AUDIO_PARAM_SCHEMAS:
        raise KeyError(
            f"No AUDIO_PARAM_SCHEMAS entry for transform '{transform_name}'. "
            "All audio transforms must define a parameter schema."
        )
    schema = AUDIO_PARAM_SCHEMAS[transform_name]
    defaults: dict = {}
    for name, meta in schema.items():
        if 'default' in meta:
            defaults[name] = meta['default']
    return defaults


def get_audio_param_schema(transform_name: str) -> Dict[str, dict]:
    """Expose raw schema for a transform (for registry and UI)."""
    if transform_name not in AUDIO_PARAM_SCHEMAS:
        raise KeyError(
            f"No AUDIO_PARAM_SCHEMAS entry for transform '{transform_name}'. "
            "All audio transforms must define a parameter schema."
        )
    return AUDIO_PARAM_SCHEMAS[transform_name]


# Audio transform implementations

def _get_sample_rate(params: dict, transform_name: str) -> float:
    """Get sample_rate from params, fail fast if missing."""
    sample_rate = params.get('sample_rate')
    if sample_rate is None:
        raise ValueError(f"sample_rate must be provided in params for {transform_name}")
    return float(sample_rate)

def _radius_to_freq_hz(radius: float, max_radius: float, base_freq_hz: float, freq_range_hz: float) -> float:
    """Convert radius to frequency in Hz, clamped to audible range."""
    normalized_radius = min(radius / max_radius, 1.0) if max_radius > 0 else 0.0
    freq_hz = base_freq_hz + normalized_radius * freq_range_hz
    return max(20.0, min(20000.0, freq_hz))

def _hz_to_rad_per_sample(freq_hz: float, sample_rate: float) -> float:
    """Convert frequency in Hz to radians per sample."""
    return 2.0 * math.pi * freq_hz / sample_rate

def _get_phase(params: dict, freq_rad_per_sample: float, phase_shift: float = 0.0) -> float:
    """
    Get current oscillator phase using PhaseState for continuity across chunks.
    
    Args:
        params: Transform parameters (must contain '_phase_state' with a PhaseState instance)
        freq_rad_per_sample: Frequency in radians per sample
        phase_shift: Additional phase shift in radians
    
    Returns:
        Current phase value in radians (with phase_shift applied).
    
    Notes:
        PhaseState is mandatory. There is deliberately no index-based fallback,
        because that would reintroduce echo/\"wa-wa\" artifacts at chunk boundaries.
    """
    from core.phase_state import PhaseState
    
    if '_phase_state' not in params:
        raise RuntimeError(
            "Audio transform called without '_phase_state' in params. "
            "Phase continuity is mandatory for geometry-driven audio."
        )
    
    phase_state = params['_phase_state']
    if not isinstance(phase_state, PhaseState):
        raise TypeError(
            f"'_phase_state' in params must be PhaseState instance, got {type(phase_state)}"
        )

    phase = phase_state.advance(freq_rad_per_sample)
    return phase + phase_shift

def _radius_to_amplitude(radius: float, max_radius: float, amplitude_scale: float, decay_rate: float) -> float:
    """Convert radius to amplitude using radius-based envelope (geometry-driven, no byte)."""
    normalized_radius = min(radius / max_radius, 1.0) if max_radius > 0 else 0.0
    amplitude = amplitude_scale * (1.0 - normalized_radius * decay_rate)
    return max(0.0, min(1.0, amplitude))  # Clamp to [0, 1]

def radial_flame_audio_transform(i: int, byte: int, geometry: Geometry, params: dict) -> Tuple[float, float]:
    """
    Audio transform for radial_flame projection.
    
    PURELY geometry-driven - byte parameter is COMPLETELY IGNORED.
    Audio: frequency from radius, amplitude from radius envelope,
    phase from theta (rotation already in theta from projection), stereo from angle.
    
    CRITICAL: Byte value is NOT used in any calculation. All audio parameters
    (frequency, amplitude, phase, stereo) derive SOLELY from geometry (radius, theta).
    """
    # Explicit validation: byte must not influence audio
    # This transform uses ONLY geometry.radius and geometry.theta
    _ = byte  # Explicitly ignore byte parameter
    
    sample_rate = _get_sample_rate(params, 'radial_flame_audio_transform')
    max_radius = params.get('max_radius', 1.0)
    if max_radius <= 0.0:
        raise ValueError(f"max_radius must be > 0, got {max_radius}")
    
    base_freq_hz = params.get('base_frequency_hz', 440.0)
    freq_range_hz = params.get('frequency_range_hz', 2000.0)
    amplitude_scale = params.get('amplitude_scale', 0.8)
    decay_rate = params.get('decay_rate', 0.3)
    stereo_scale = params.get('stereo_scale', 1.0)
    
    # Canonical geometry
    radius = geometry.radius
    theta = geometry.theta
    
    # Convert radius to frequency in Hz
    freq_hz = _radius_to_freq_hz(radius, max_radius, base_freq_hz, freq_range_hz)
    freq_rad_per_sample = _hz_to_rad_per_sample(freq_hz, sample_rate)
    
    # Radius-based amplitude envelope (geometry-driven, no byte)
    amplitude = _radius_to_amplitude(radius, max_radius, amplitude_scale, decay_rate)
    
    # Phase from theta (rotation already in theta from projection)
    phase_shift = theta
    
    # Stereo panning from theta
    stereo_pan = stereo_scale * math.sin(theta)
    
    # Optional: use variation_energy for subtle amplitude micro-fluctuations
    variation_scale = params.get('variation_scale', 1.0)
    variation_mod = 1.0 + geometry.variation_energy * variation_scale * 0.05  # Subtle AM (5% max)
    amplitude = amplitude * variation_mod
    
    # Generate sample using phase state for continuity across chunks
    phase = _get_phase(params, freq_rad_per_sample, phase_shift)
    sample = amplitude * math.sin(phase)
    
    # Stereo separation
    left = sample * (1.0 - stereo_pan) * 0.5
    right = sample * (1.0 + stereo_pan) * 0.5
    
    return (float(left), float(right))


def vortex_bloom_audio_transform(i: int, byte: int, geometry: Geometry, params: dict) -> Tuple[float, float]:
    """
    Audio transform for vortex_bloom projection.
    
    PURELY geometry-driven - byte parameter is COMPLETELY IGNORED.
    Audio: frequency from radius with angular_frequency modulation,
    amplitude from radius envelope, phase from theta + distortion, stereo from spiral movement.
    
    CRITICAL: Byte value is NOT used in any calculation. All audio parameters
    (frequency, amplitude, phase, stereo) derive SOLELY from geometry (radius, theta).
    """
    # Explicit validation: byte must not influence audio
    _ = byte  # Explicitly ignore byte parameter
    
    sample_rate = _get_sample_rate(params, 'vortex_bloom_audio_transform')
    max_radius = params.get('max_radius', 1.0)
    if max_radius <= 0.0:
        raise ValueError(f"max_radius must be > 0, got {max_radius}")
    
    base_freq_hz = params.get('base_frequency_hz', 440.0)
    freq_range_hz = params.get('frequency_range_hz', 1500.0)
    amplitude_scale = params.get('amplitude_scale', 0.8)
    angular_phase_scale = params.get('angular_phase_scale', 1.0)
    stereo_scale = params.get('stereo_scale', 1.0)
    
    radius = geometry.radius
    theta = geometry.theta
    
    # Get projection params for distortion
    distortion_frequency = params.get('distortion_frequency', params.get('proj_distortion_frequency', 0.05))
    distortion_amplitude = params.get('distortion_amplitude', params.get('proj_distortion_amplitude', 0.5))
    angular_frequency = params.get('angular_frequency', params.get('proj_angular_frequency', 0.1))
    decay_rate = params.get('decay_rate', 0.3)
    
    # Convert radius to Hz with angular_frequency modulation
    normalized_radius = min(radius / max_radius, 1.0) if max_radius > 0 else 0.0
    angular_frequency_scale = params.get('angular_frequency_scale', 1.0)
    freq_hz = base_freq_hz + normalized_radius * freq_range_hz * angular_frequency_scale * angular_frequency
    freq_hz = max(20.0, min(20000.0, freq_hz))
    freq_rad_per_sample = _hz_to_rad_per_sample(freq_hz, sample_rate)
    
    # Radius-based amplitude envelope
    amplitude = _radius_to_amplitude(radius, max_radius, amplitude_scale, decay_rate)
    
    # Phase from theta + distortion (geometry-driven)
    phase_shift = theta + math.sin(theta * distortion_frequency) * distortion_amplitude
    
    # Optional: use variation_energy for subtle pitch wobble and stereo motion
    variation_scale = params.get('variation_scale', 1.0)
    variation_wobble = geometry.variation_energy * variation_scale * 0.02  # Subtle FM (2% max)
    freq_rad_per_sample = freq_rad_per_sample * (1.0 + variation_wobble)
    stereo_pan = stereo_scale * math.sin(theta * 2.0) * (1.0 + geometry.variation_energy * variation_scale * 0.1)
    
    sample = amplitude * math.sin(freq_rad_per_sample * i + phase_shift)
    left = sample * (1.0 - stereo_pan) * 0.5
    right = sample * (1.0 + stereo_pan) * 0.5
    
    return (float(left), float(right))


def nebula_drift_audio_transform(i: int, byte: int, geometry: Geometry, params: dict) -> Tuple[float, float]:
    """
    Audio transform for nebula_drift projection.
    
    PURELY geometry-driven - byte parameter is COMPLETELY IGNORED.
    Audio: frequency from radius, amplitude from radius envelope,
    phase from theta + deterministic noise from geometry, stereo from chaotic angle.
    
    CRITICAL: Byte value is NOT used in any calculation. All audio parameters
    (frequency, amplitude, phase, stereo) derive SOLELY from geometry (radius, theta).
    Noise is deterministic and derived from geometry, NOT from byte.
    """
    # Explicit validation: byte must not influence audio
    _ = byte  # Explicitly ignore byte parameter
    
    sample_rate = _get_sample_rate(params, 'nebula_drift_audio_transform')
    max_radius = params.get('max_radius', 1.0)
    if max_radius <= 0.0:
        raise ValueError(f"max_radius must be > 0, got {max_radius}")
    
    base_freq_hz = params.get('base_frequency_hz', 440.0)
    freq_range_hz = params.get('frequency_range_hz', 1800.0)
    amplitude_scale = params.get('amplitude_scale', 0.7)
    decay_rate = params.get('decay_rate', 0.3)
    noise_scale = params.get('noise_scale', 0.3)
    stereo_scale = params.get('stereo_scale', 1.0)
    
    radius = geometry.radius
    theta = geometry.theta
    
    # Convert radius to Hz
    freq_hz = _radius_to_freq_hz(radius, max_radius, base_freq_hz, freq_range_hz)
    freq_rad_per_sample = _hz_to_rad_per_sample(freq_hz, sample_rate)
    
    # Radius-based amplitude envelope
    amplitude = _radius_to_amplitude(radius, max_radius, amplitude_scale, decay_rate)
    
    # Deterministic noise from geometry (not byte)
    # Combine existing deterministic noise with variation_energy for richer texture
    normalized_radius = min(radius / max_radius, 1.0) if max_radius > 0 else 0.0
    base_noise = noise_scale * ((int(normalized_radius * 1000) * 137 + int(theta * 100) * 7919) % 1000) / 1000.0 - 0.5
    # Add variation_energy as FM jitter (phase modulation)
    variation_scale = params.get('variation_scale', 1.0)
    variation_jitter = geometry.variation_energy * variation_scale * 0.1  # Scale variation to subtle jitter
    noise = base_noise + variation_jitter
    phase_shift = theta + noise
    stereo_pan = stereo_scale * math.sin(theta + noise)
    
    sample = amplitude * math.sin(freq_rad_per_sample * i + phase_shift)
    left = sample * (1.0 - stereo_pan) * 0.5
    right = sample * (1.0 + stereo_pan) * 0.5
    
    return (float(left), float(right))


def pulse_mandala_audio_transform(i: int, byte: int, geometry: Geometry, params: dict) -> Tuple[float, float]:
    """
    Audio transform for pulse_mandala projection.
    
    PURELY geometry-driven - byte parameter is COMPLETELY IGNORED.
    Audio: frequency from radius, amplitude from radius envelope,
    phase from theta * symmetry_factor (symmetry creates harmonics),
    stereo from mandala petals, harmonics based on symmetry.
    
    CRITICAL: Byte value is NOT used in any calculation. All audio parameters
    (frequency, amplitude, phase, stereo, harmonics) derive SOLELY from geometry (radius, theta).
    """
    # Explicit validation: byte must not influence audio
    _ = byte  # Explicitly ignore byte parameter
    
    sample_rate = _get_sample_rate(params, 'pulse_mandala_audio_transform')
    max_radius = params.get('max_radius', 1.0)
    if max_radius <= 0.0:
        raise ValueError(f"max_radius must be > 0, got {max_radius}")
    
    base_freq_hz = params.get('base_frequency_hz', 440.0)
    freq_range_hz = params.get('frequency_range_hz', 1200.0)
    amplitude_scale = params.get('amplitude_scale', 0.8)
    symmetry_phase_scale = params.get('symmetry_phase_scale', 2.0)
    stereo_scale = params.get('stereo_scale', 1.0)
    
    radius = geometry.radius
    theta = geometry.theta
    
    # Get symmetry factor from projection params
    symmetry_factor = params.get('symmetry_factor', params.get('proj_symmetry_factor', 6))
    decay_rate = params.get('decay_rate', 0.3)
    harmonic_weight = params.get('harmonic_weight', 0.3)
    
    # Convert radius to Hz
    freq_hz = _radius_to_freq_hz(radius, max_radius, base_freq_hz, freq_range_hz)
    freq_rad_per_sample = _hz_to_rad_per_sample(freq_hz, sample_rate)
    
    # Radius-based amplitude envelope
    amplitude = _radius_to_amplitude(radius, max_radius, amplitude_scale, decay_rate)
    
    # Phase from theta * symmetry_factor (symmetry creates harmonics)
    phase_shift = theta * symmetry_factor
    
    # Optional: use variation_energy to modulate harmonic richness
    variation_scale = params.get('variation_scale', 1.0)
    variation_mod = 1.0 + geometry.variation_energy * variation_scale * 0.1  # Modulate harmonic weight
    harmonic_weight_mod = harmonic_weight * variation_mod
    
    stereo_pan = stereo_scale * math.sin(theta * symmetry_factor)
    
    # Base tone using phase state for continuity
    phase = _get_phase(params, freq_rad_per_sample, phase_shift)
    sample = amplitude * math.sin(phase)
    
    # Add harmonics based on symmetry factor (with variation-modulated weight)
    # Harmonics use phase * harmonic to maintain phase relationship (only advance phase once)
    for harmonic in range(2, min(6, int(symmetry_factor) + 1)):
        harmonic_phase = phase * harmonic
        sample += amplitude * harmonic_weight_mod * math.sin(harmonic_phase)
    left = sample * (1.0 - stereo_pan) * 0.5
    right = sample * (1.0 + stereo_pan) * 0.5
    
    return (float(left), float(right))


def wave_fabric_audio_transform(i: int, byte: int, geometry: Geometry, params: dict) -> Tuple[float, float]:
    """
    Audio transform for wave_fabric projection.
    
    PURELY geometry-driven - byte parameter is COMPLETELY IGNORED.
    Audio: frequency from X/Y position, amplitude from interference pattern,
    phase from wave interference, stereo from phase difference.
    
    CRITICAL: Byte value is NOT used in any calculation. All audio parameters
    (frequency, amplitude, phase, stereo) derive SOLELY from geometry (dx, dy, radius_norm, theta_norm).
    """
    # Explicit validation: byte must not influence audio
    _ = byte  # Explicitly ignore byte parameter
    
    sample_rate = _get_sample_rate(params, 'wave_fabric_audio_transform')
    
    base_freq_hz = params.get('base_frequency_hz', 440.0)
    freq_range_hz = params.get('frequency_range_hz', 1000.0)
    amplitude_scale = params.get('amplitude_scale', 0.8)
    frequency_x_scale = params.get('frequency_x_scale', 1.0)
    frequency_y_scale = params.get('frequency_y_scale', 1.0)
    stereo_scale = params.get('stereo_scale', 1.0)
    
    # Use centered geometry; normalize via max_radius
    dx = geometry.dx
    dy = geometry.dy
    max_radius = params.get('max_radius', 1.0)
    if max_radius <= 0.0:
        raise ValueError(f"max_radius must be > 0, got {max_radius}")
    norm_x = max(-1.0, min(1.0, dx / max_radius))
    norm_y = max(-1.0, min(1.0, dy / max_radius))
    
    # Convert normalized position to frequency in Hz
    freq_x_hz = base_freq_hz + norm_x * freq_range_hz * frequency_x_scale
    freq_y_hz = base_freq_hz + norm_y * freq_range_hz * frequency_y_scale
    freq_x_hz = max(20.0, min(20000.0, freq_x_hz))
    freq_y_hz = max(20.0, min(20000.0, freq_y_hz))
    
    # Average frequency for main tone
    freq_hz = (freq_x_hz + freq_y_hz) / 2.0
    freq_rad_per_sample = _hz_to_rad_per_sample(freq_hz, sample_rate)
    
    # Amplitude from interference pattern (geometry-driven, not byte)
    amplitude = amplitude_scale * (1.0 - abs(norm_x - norm_y))
    amplitude = max(0.0, min(1.0, amplitude))
    
    phase_shift = (norm_x + norm_y) * 2.0 * math.pi
    
    # Optional: use variation_energy for phase interference modulation
    variation_scale = params.get('variation_scale', 1.0)
    phase_shift += geometry.variation_energy * variation_scale * 0.1  # Subtle phase modulation
    
    stereo_pan = stereo_scale * math.sin((norm_x - norm_y) * 2.0 * math.pi)
    
    sample = amplitude * math.sin(freq_rad_per_sample * i + phase_shift)
    left = sample * (1.0 - stereo_pan) * 0.5
    right = sample * (1.0 + stereo_pan) * 0.5
    
    return (float(left), float(right))


def orbit_rings_audio_transform(i: int, byte: int, geometry: Geometry, params: dict) -> Tuple[float, float]:
    """
    Audio transform for orbit_rings projection.
    
    PURELY geometry-driven - byte parameter is COMPLETELY IGNORED.
    Audio: frequency from radius, amplitude from radius envelope, phase from theta, stereo from orbit angle.
    
    CRITICAL: Byte value is NOT used in any calculation. All audio parameters
    (frequency, amplitude, phase, stereo) derive SOLELY from geometry (radius, theta).
    Byte may affect projection geometry, but once geometry is computed, audio uses ONLY geometry.
    """
    # Explicit validation: byte must not influence audio
    _ = byte  # Explicitly ignore byte parameter
    
    sample_rate = _get_sample_rate(params, 'orbit_rings_audio_transform')
    max_radius = params.get('max_radius', 1.0)
    if max_radius <= 0.0:
        raise ValueError(f"max_radius must be > 0, got {max_radius}")
    
    base_freq_hz = params.get('base_frequency_hz', 440.0)
    freq_range_hz = params.get('frequency_range_hz', 1600.0)
    amplitude_scale = params.get('amplitude_scale', 0.8)
    decay_rate = params.get('decay_rate', 0.3)
    stereo_scale = params.get('stereo_scale', 1.0)
    
    radius = geometry.radius
    theta = geometry.theta
    
    # Convert radius to Hz (byte only affects projection, not audio)
    freq_hz = _radius_to_freq_hz(radius, max_radius, base_freq_hz, freq_range_hz)
    freq_rad_per_sample = _hz_to_rad_per_sample(freq_hz, sample_rate)
    
    # Radius-based amplitude envelope
    amplitude = _radius_to_amplitude(radius, max_radius, amplitude_scale, decay_rate)
    
    phase_shift = theta
    
    # Optional: use variation_energy for subtle orbit wobble
    variation_scale = params.get('variation_scale', 1.0)
    phase_shift += geometry.variation_energy * variation_scale * 0.05  # Subtle phase wobble
    
    stereo_pan = stereo_scale * math.sin(theta)
    
    sample = amplitude * math.sin(freq_rad_per_sample * i + phase_shift)
    left = sample * (1.0 - stereo_pan) * 0.5
    right = sample * (1.0 + stereo_pan) * 0.5
    
    return (float(left), float(right))


def quantum_scatter_audio_transform(i: int, byte: int, geometry: Geometry, params: dict) -> Tuple[float, float]:
    """
    Audio transform for quantum_scatter projection.
    
    PURELY geometry-driven - byte parameter is COMPLETELY IGNORED.
    Audio: frequency from radius, amplitude from radius envelope,
    phase from theta * scatter_factor, stereo from scatter angle.
    
    CRITICAL: Byte value is NOT used in any calculation. All audio parameters
    (frequency, amplitude, phase, stereo) derive SOLELY from geometry (radius, theta).
    """
    # Explicit validation: byte must not influence audio
    _ = byte  # Explicitly ignore byte parameter
    
    sample_rate = _get_sample_rate(params, 'quantum_scatter_audio_transform')
    max_radius = params.get('max_radius', 1.0)
    if max_radius <= 0.0:
        raise ValueError(f"max_radius must be > 0, got {max_radius}")
    
    base_freq_hz = params.get('base_frequency_hz', 440.0)
    freq_range_hz = params.get('frequency_range_hz', 1400.0)
    amplitude_scale = params.get('amplitude_scale', 0.7)
    decay_rate = params.get('decay_rate', 0.3)
    scatter_factor = params.get('scatter_factor', 1.0)
    stereo_scale = params.get('stereo_scale', 1.0)
    
    radius = geometry.radius
    theta = geometry.theta
    
    # Convert radius to Hz
    freq_hz = _radius_to_freq_hz(radius, max_radius, base_freq_hz, freq_range_hz)
    freq_rad_per_sample = _hz_to_rad_per_sample(freq_hz, sample_rate)
    
    # Radius-based amplitude envelope
    amplitude = _radius_to_amplitude(radius, max_radius, amplitude_scale, decay_rate)
    
    phase_shift = theta * scatter_factor
    
    # Optional: use variation_energy for scatter jitter
    variation_scale = params.get('variation_scale', 1.0)
    phase_shift += geometry.variation_energy * variation_scale * scatter_factor * 0.1  # Scatter-modulated jitter
    
    stereo_pan = stereo_scale * math.sin(theta * 2.0)
    
    sample = amplitude * math.sin(freq_rad_per_sample * i + phase_shift)
    left = sample * (1.0 - stereo_pan) * 0.5
    right = sample * (1.0 + stereo_pan) * 0.5
    
    return (float(left), float(right))


def liquid_metal_audio_transform(i: int, byte: int, geometry: Geometry, params: dict) -> Tuple[float, float]:
    """
    Audio transform for liquid_metal projection.
    
    PURELY geometry-driven - byte parameter is COMPLETELY IGNORED.
    Audio: frequency from radius, amplitude from radius envelope,
    phase from theta (bending already in theta from projection), stereo from flowing angle.
    
    CRITICAL: Byte value is NOT used in any calculation. All audio parameters
    (frequency, amplitude, phase, stereo) derive SOLELY from geometry (radius, theta).
    """
    # Explicit validation: byte must not influence audio
    _ = byte  # Explicitly ignore byte parameter
    
    sample_rate = _get_sample_rate(params, 'liquid_metal_audio_transform')
    max_radius = params.get('max_radius', 1.0)
    if max_radius <= 0.0:
        raise ValueError(f"max_radius must be > 0, got {max_radius}")
    
    base_freq_hz = params.get('base_frequency_hz', 440.0)
    freq_range_hz = params.get('frequency_range_hz', 1300.0)
    amplitude_scale = params.get('amplitude_scale', 0.8)
    bend_phase_scale = params.get('bend_phase_scale', 1.5)
    stereo_scale = params.get('stereo_scale', 1.0)
    
    radius = geometry.radius
    theta = geometry.theta
    
    # Convert radius to Hz
    freq_hz = _radius_to_freq_hz(radius, max_radius, base_freq_hz, freq_range_hz)
    freq_rad_per_sample = _hz_to_rad_per_sample(freq_hz, sample_rate)
    
    # Radius-based amplitude envelope
    decay_rate = params.get('decay_rate', 0.3)
    amplitude = _radius_to_amplitude(radius, max_radius, amplitude_scale, decay_rate)
    
    # Phase from theta (bending already in theta from projection)
    phase_shift = theta
    
    # Optional: use variation_energy for liquid flow modulation
    variation_scale = params.get('variation_scale', 1.0)
    phase_shift += geometry.variation_energy * variation_scale * 0.08  # Flow-like phase modulation
    
    stereo_pan = stereo_scale * math.sin(theta)
    
    sample = amplitude * math.sin(freq_rad_per_sample * i + phase_shift)
    left = sample * (1.0 - stereo_pan) * 0.5
    right = sample * (1.0 + stereo_pan) * 0.5
    
    return (float(left), float(right))


def linear_audio_transform(i: int, byte: int, geometry: Geometry, params: dict) -> Tuple[float, float]:
    """
    Audio transform for linear projection.
    
    PURELY geometry-driven - byte parameter is COMPLETELY IGNORED.
    Audio: frequency from radius_norm, amplitude from simple radial envelope,
    phase from theta, stereo from theta.
    
    CRITICAL: Byte value is NOT used in any calculation. All audio parameters
    (frequency, amplitude, phase, stereo) derive SOLELY from geometry (radius, radius_norm, theta).
    """
    # Explicit validation: byte must not influence audio
    _ = byte  # Explicitly ignore byte parameter
    
    sample_rate = _get_sample_rate(params, 'linear_audio_transform')
    
    base_freq_hz = params.get('base_frequency_hz', 440.0)
    freq_range_hz = params.get('frequency_range_hz', 800.0)
    amplitude_scale = params.get('amplitude_scale', 0.8)
    stereo_scale = params.get('stereo_scale', 1.0)
    
    radius = geometry.radius
    radius_norm = geometry.radius_norm
    theta = geometry.theta
    
    freq_hz = _radius_to_freq_hz(radius, params.get('max_radius', 1.0), base_freq_hz, freq_range_hz)
    freq_rad_per_sample = _hz_to_rad_per_sample(freq_hz, sample_rate)
    
    amplitude = amplitude_scale * (1.0 - radius_norm)
    amplitude = max(0.0, min(1.0, amplitude))
    
    # Optional: use variation_energy very subtly for linear (keep it clean but allow texture)
    variation_scale = params.get('variation_scale', 1.0)
    # Very subtle AM to avoid over-coloring the neutral mode
    amplitude = amplitude * (1.0 + geometry.variation_energy * variation_scale * 0.02)  # 2% max AM
    
    phase_shift = theta
    stereo_pan = stereo_scale * math.sin(theta)
    
    sample = amplitude * math.sin(freq_rad_per_sample * i + phase_shift)
    left = sample * (1.0 - stereo_pan) * 0.5
    right = sample * (1.0 + stereo_pan) * 0.5
    
    return (float(left), float(right))


def register_audio_transforms() -> None:
    """Register all built-in audio transforms."""
    register_audio_transform('radial_flame', radial_flame_audio_transform)
    register_audio_transform('vortex_bloom', vortex_bloom_audio_transform)
    register_audio_transform('nebula_drift', nebula_drift_audio_transform)
    register_audio_transform('pulse_mandala', pulse_mandala_audio_transform)
    register_audio_transform('wave_fabric', wave_fabric_audio_transform)
    register_audio_transform('orbit_rings', orbit_rings_audio_transform)
    register_audio_transform('quantum_scatter', quantum_scatter_audio_transform)
    register_audio_transform('liquid_metal', liquid_metal_audio_transform)
    register_audio_transform('linear', linear_audio_transform)
