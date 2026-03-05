"""
Projection Transform Registry
Registry-driven coordinate transform projections.
No hardcodes. No fallbacks. Fail fast.
"""

from abc import ABC, abstractmethod
from typing import Dict, Tuple, List
import math


class ProjectionTransform(ABC):
    """Abstract base class for coordinate transform projections."""
    
    @abstractmethod
    def project(self, i: int, byte: int, params: dict) -> Tuple[float, float]:
        """
        Transform byte index and value to (x, y) coordinates.
        
        Args:
            i: Byte index (0-based)
            byte: Byte value (0-255)
            params: Projection-specific parameters
        
        Returns:
            (x, y) coordinates (can be float, will be rasterized)
        """
        pass
    
    @abstractmethod
    def get_bounds(self, data_len: int, params: dict) -> Tuple[float, float, float, float]:
        """
        Calculate bounding box for projection.
        
        Args:
            data_len: Total number of bytes
            params: Projection parameters
        
        Returns:
            (min_x, min_y, max_x, max_y) bounding box
        """
        pass
    
    @abstractmethod
    def get_default_params(self) -> dict:
        """Get default parameters for this projection."""
        pass

    def get_audio_coupled_parameters(self) -> dict:
        """
        Declare which projection parameters are explicitly coupled to audio.

        Returns:
            Dict[str, str]: mapping from projection param name -> audio role key.
            The audio role key will be injected into transform_params for the
            corresponding audio transform (and also mirrored as proj_<name>).

        Default implementation returns {} and is overridden by projections
        that expose audio-relevant geometry parameters.
        """
        return {}
    
    @abstractmethod
    def get_coordinate_model(self) -> str:
        """
        Return coordinate model type.
        
        Returns:
            'cartesian', 'polar', 'spiral', or 'hybrid'
        """
        pass
    
    @abstractmethod
    def get_continuity_axes(self) -> List[str]:
        """
        Return list of axes that are temporally continuous.
        
        Returns:
            List of axis names: ['x'], ['y'], ['radius', 'theta'], etc.
            These axes change smoothly as byte index increases.
        """
        pass
    
    @abstractmethod
    def get_energy_axes(self) -> List[str]:
        """
        Return axes that carry energy information.
        
        Returns:
            List of axis names: ['radius'], ['x', 'y'], etc.
            These axes represent intensity/density in the projection.
        """
        pass
    
    def get_parameter_schema(self) -> Dict[str, dict]:
        """
        Return parameter schema for this projection.
        
        Returns:
            Dict mapping parameter name to schema dict:
            {
                'param_name': {
                    'type': 'float' | 'int' | 'bool',
                    'required': bool,
                    'default': Any (optional),
                    'min': float (optional),
                    'max': float (optional),
                    'label': str (optional),
                }
            }
        
        Default implementation returns empty dict.
        Subclasses should override to provide schemas.
        """
        return {}


# Registry: projection_name -> ProjectionTransform instance
PROJECTION_TRANSFORMS: Dict[str, ProjectionTransform] = {}


def register_projection_transform(name: str, transform: ProjectionTransform) -> None:
    """Register a projection transform."""
    if not isinstance(transform, ProjectionTransform):
        raise TypeError(f"transform must be ProjectionTransform, got {type(transform)}")
    if not name:
        raise ValueError("projection name must be non-empty")
    PROJECTION_TRANSFORMS[name] = transform


def validate_projection_transforms() -> None:
    """Fail fast if registry is empty."""
    if not PROJECTION_TRANSFORMS:
        raise RuntimeError("PROJECTION_TRANSFORMS registry is empty")


class LinearProjection(ProjectionTransform):
    """Linear/rectangular projection (current reshape-based system)."""
    
    def project(self, i: int, byte: int, params: dict) -> Tuple[float, float]:
        if 'width' not in params:
            raise ValueError("LinearProjection requires 'width' in params")
        width = params['width']
        x = float(i % width)
        y = float(i // width)
        return x, y
    
    def get_bounds(self, data_len: int, params: dict) -> Tuple[float, float, float, float]:
        if 'width' not in params:
            raise ValueError("LinearProjection requires 'width' in params")
        width = params['width']
        height = (data_len + width - 1) // width if width > 0 else 0
        return 0.0, 0.0, float(width - 1), float(height - 1)
    
    def get_default_params(self) -> dict:
        return {'width': 256}
    
    def get_coordinate_model(self) -> str:
        return 'cartesian'
    
    def get_continuity_axes(self) -> List[str]:
        return ['x', 'y']
    
    def get_energy_axes(self) -> List[str]:
        return ['x', 'y']
    
    def get_parameter_schema(self) -> Dict[str, dict]:
        return {
            'width': {
                'type': 'int',
                'required': True,
                'min': 1,
                'max': 100000,
                'label': 'Row width (bytes)'
            }
        }


class VortexBloomProjection(ProjectionTransform):
    """Organic spiral with sinus distortion - galaxy-like appearance."""
    
    def project(self, i: int, byte: int, params: dict) -> Tuple[float, float]:
        a = params.get('radial_scale', 1.0)
        k = params.get('angular_frequency', 0.1)
        f = params.get('distortion_frequency', 0.05)
        distortion = params.get('distortion_amplitude', 0.5)
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        
        r = a * math.sqrt(float(i))
        theta = i * k + math.sin(i * f) * distortion
        
        x = cx + r * math.cos(theta)
        y = cy + r * math.sin(theta)
        return x, y
    
    def get_bounds(self, data_len: int, params: dict) -> Tuple[float, float, float, float]:
        a = params.get('radial_scale', 1.0)
        if data_len > 0:
            max_r = a * math.sqrt(float(data_len - 1))
        else:
            max_r = 0.0
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        return (cx - max_r, cy - max_r, cx + max_r, cy + max_r)
    
    def get_default_params(self) -> dict:
        return {
            'radial_scale': 1.0,
            'angular_frequency': 0.1,
            'distortion_frequency': 0.05,
            'distortion_amplitude': 0.5,
            'center_x': 0.0,
            'center_y': 0.0,
        }

    def get_audio_coupled_parameters(self) -> dict:
        # Angular frequency & distortion parameters shape spiral audio
        return {
            'angular_frequency': 'angular_frequency',
            'distortion_frequency': 'distortion_frequency',
            'distortion_amplitude': 'distortion_amplitude',
        }
    
    def get_coordinate_model(self) -> str:
        return 'spiral'
    
    def get_continuity_axes(self) -> List[str]:
        return ['radius', 'theta']
    
    def get_energy_axes(self) -> List[str]:
        return ['radius']
    
    def get_parameter_schema(self) -> Dict[str, dict]:
        return {
            'radial_scale': {
                'type': 'float',
                'required': False,
                'default': 1.0,
                'min': 0.01,
                'max': 100.0,
                'label': 'Radial scale'
            },
            'angular_frequency': {
                'type': 'float',
                'required': False,
                'default': 0.1,
                'min': 0.0,
                'max': 10.0,
                'label': 'Angular frequency'
            },
            'distortion_frequency': {
                'type': 'float',
                'required': False,
                'default': 0.05,
                'min': 0.0,
                'max': 1.0,
                'label': 'Distortion frequency'
            },
            'distortion_amplitude': {
                'type': 'float',
                'required': False,
                'default': 0.5,
                'min': 0.0,
                'max': 10.0,
                'label': 'Distortion amplitude'
            },
            'center_x': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center X'
            },
            'center_y': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center Y'
            }
        }


class NebulaDriftProjection(ProjectionTransform):
    """Smoky, chaotic projection with noise - cosmic gas appearance."""
    
    def project(self, i: int, byte: int, params: dict) -> Tuple[float, float]:
        k = params.get('angular_frequency', 0.1)
        amplitude = params.get('noise_amplitude', 0.3)
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        
        r = math.sqrt(float(i))
        theta = i * k
        
        # Simple deterministic pseudo-noise using byte and index
        noise_x = ((byte * 137 + i * 7919) % 1000) / 1000.0 - 0.5
        noise_y = ((byte * 241 + i * 9973) % 1000) / 1000.0 - 0.5
        
        x = cx + r * math.cos(theta) + noise_x * amplitude
        y = cy + r * math.sin(theta) + noise_y * amplitude
        return x, y
    
    def get_bounds(self, data_len: int, params: dict) -> Tuple[float, float, float, float]:
        amplitude = params.get('noise_amplitude', 0.3)
        if data_len > 0:
            max_r = math.sqrt(float(data_len - 1)) + amplitude
        else:
            max_r = amplitude
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        return (cx - max_r, cy - max_r, cx + max_r, cy + max_r)
    
    def get_default_params(self) -> dict:
        return {
            'angular_frequency': 0.1,
            'noise_amplitude': 0.3,
            'center_x': 0.0,
            'center_y': 0.0,
        }

    def get_audio_coupled_parameters(self) -> dict:
        # Angular frequency influences theta evolution; noise_amplitude shapes
        # deterministic geometric noise used by audio.
        return {
            'angular_frequency': 'angular_frequency',
            'noise_amplitude': 'noise_amplitude',
        }
    
    def get_coordinate_model(self) -> str:
        return 'polar'
    
    def get_continuity_axes(self) -> List[str]:
        return ['radius', 'theta']
    
    def get_energy_axes(self) -> List[str]:
        return ['radius']
    
    def get_parameter_schema(self) -> Dict[str, dict]:
        return {
            'angular_frequency': {
                'type': 'float',
                'required': False,
                'default': 0.1,
                'min': 0.0,
                'max': 10.0,
                'label': 'Angular frequency'
            },
            'noise_amplitude': {
                'type': 'float',
                'required': False,
                'default': 0.3,
                'min': 0.0,
                'max': 10.0,
                'label': 'Noise amplitude'
            },
            'center_x': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center X'
            },
            'center_y': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center Y'
            }
        }


class PulseMandalaProjection(ProjectionTransform):
    """Circular symmetry with wave interference - mandala-like."""
    
    def project(self, i: int, byte: int, params: dict) -> Tuple[float, float]:
        k = params.get('angular_frequency', 0.1)
        m = params.get('symmetry_factor', 6)
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        
        r = math.sqrt(float(i))
        theta = i * k
        
        x = cx + r * math.cos(theta * m)
        y = cy + r * math.sin(theta * m)
        return x, y
    
    def get_bounds(self, data_len: int, params: dict) -> Tuple[float, float, float, float]:
        if data_len > 0:
            max_r = math.sqrt(float(data_len - 1))
        else:
            max_r = 0.0
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        return (cx - max_r, cy - max_r, cx + max_r, cy + max_r)
    
    def get_default_params(self) -> dict:
        return {
            'angular_frequency': 0.1,
            'symmetry_factor': 6,
            'center_x': 0.0,
            'center_y': 0.0,
        }

    def get_audio_coupled_parameters(self) -> dict:
        # Symmetry factor drives harmonic structure; angular_frequency shapes rotation.
        return {
            'angular_frequency': 'angular_frequency',
            'symmetry_factor': 'symmetry_factor',
        }
    
    def get_coordinate_model(self) -> str:
        return 'polar'
    
    def get_continuity_axes(self) -> List[str]:
        return ['radius', 'theta']
    
    def get_energy_axes(self) -> List[str]:
        return ['radius']
    
    def get_parameter_schema(self) -> Dict[str, dict]:
        return {
            'angular_frequency': {
                'type': 'float',
                'required': False,
                'default': 0.1,
                'min': 0.0,
                'max': 10.0,
                'label': 'Angular frequency'
            },
            'symmetry_factor': {
                'type': 'int',
                'required': False,
                'default': 6,
                'min': 1,
                'max': 100,
                'label': 'Symmetry factor'
            },
            'center_x': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center X'
            },
            'center_y': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center Y'
            }
        }


class WaveFabricProjection(ProjectionTransform):
    """Textile / kaleidoscope feel – woven energy appearance."""
    
    def project(self, i: int, byte: int, params: dict) -> Tuple[float, float]:
        fx = params.get('frequency_x', 0.1)
        fy = params.get('frequency_y', 0.15)
        phase = params.get('phase', 0.0)
        scale = params.get('scale', 1.0)
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        
        x = math.sin(i * fx) * scale + cx
        y = math.sin(i * fy + phase) * scale + cy
        return x, y
    
    def get_bounds(self, data_len: int, params: dict) -> Tuple[float, float, float, float]:
        scale = params.get('scale', 1.0)
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        return (cx - scale, cy - scale, cx + scale, cy + scale)
    
    def get_default_params(self) -> dict:
        return {
            'frequency_x': 0.1,
            'frequency_y': 0.15,
            'phase': 0.0,
            'scale': 1.0,
            'center_x': 0.0,
            'center_y': 0.0,
        }

    def get_audio_coupled_parameters(self) -> dict:
        # Frequency parameters define lattice; scale controls spatial extent.
        return {
            'frequency_x': 'frequency_x',
            'frequency_y': 'frequency_y',
            'scale': 'scale',
        }
    
    def get_coordinate_model(self) -> str:
        return 'cartesian'
    
    def get_continuity_axes(self) -> List[str]:
        return ['x', 'y']
    
    def get_energy_axes(self) -> List[str]:
        return ['x', 'y']
    
    def get_parameter_schema(self) -> Dict[str, dict]:
        return {
            'frequency_x': {
                'type': 'float',
                'required': False,
                'default': 0.1,
                'min': 0.0,
                'max': 10.0,
                'label': 'Frequency X'
            },
            'frequency_y': {
                'type': 'float',
                'required': False,
                'default': 0.15,
                'min': 0.0,
                'max': 10.0,
                'label': 'Frequency Y'
            },
            'phase': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'min': -math.pi,
                'max': math.pi,
                'label': 'Phase'
            },
            'scale': {
                'type': 'float',
                'required': False,
                'default': 1.0,
                'min': 0.01,
                'max': 100.0,
                'label': 'Scale'
            },
            'center_x': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center X'
            },
            'center_y': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center Y'
            }
        }


class OrbitRingsProjection(ProjectionTransform):
    """Radius controlled by byte value – radar / vinyl record appearance."""
    
    def project(self, i: int, byte: int, params: dict) -> Tuple[float, float]:
        base = params.get('base_radius', 0.0)
        scale = params.get('byte_scale', 0.1)
        k = params.get('angular_frequency', 0.1)
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        
        r = base + float(byte) * scale
        theta = i * k
        
        x = cx + r * math.cos(theta)
        y = cy + r * math.sin(theta)
        return x, y
    
    def get_bounds(self, data_len: int, params: dict) -> Tuple[float, float, float, float]:
        base = params.get('base_radius', 0.0)
        scale = params.get('byte_scale', 0.1)
        max_r = base + 255.0 * scale
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        return (cx - max_r, cy - max_r, cx + max_r, cy + max_r)
    
    def get_default_params(self) -> dict:
        return {
            'base_radius': 0.0,
            'byte_scale': 0.1,
            'angular_frequency': 0.1,
            'center_x': 0.0,
            'center_y': 0.0,
        }

    def get_audio_coupled_parameters(self) -> dict:
        # Angular frequency controls orbital speed; base_radius sets ring band.
        return {
            'angular_frequency': 'angular_frequency',
            'base_radius': 'base_radius',
        }
    
    def get_coordinate_model(self) -> str:
        return 'polar'
    
    def get_continuity_axes(self) -> List[str]:
        return ['theta']
    
    def get_energy_axes(self) -> List[str]:
        return ['radius']
    
    def get_parameter_schema(self) -> Dict[str, dict]:
        return {
            'base_radius': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'min': 0.0,
                'max': 1000.0,
                'label': 'Base radius'
            },
            'byte_scale': {
                'type': 'float',
                'required': False,
                'default': 0.1,
                'min': 0.0,
                'max': 10.0,
                'label': 'Byte scale'
            },
            'angular_frequency': {
                'type': 'float',
                'required': False,
                'default': 0.1,
                'min': 0.0,
                'max': 10.0,
                'label': 'Angular frequency'
            },
            'center_x': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center X'
            },
            'center_y': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center Y'
            }
        }


class QuantumScatterProjection(ProjectionTransform):
    """Semi-structured but coherent – particle accelerator appearance."""
    
    def project(self, i: int, byte: int, params: dict) -> Tuple[float, float]:
        k = params.get('angular_frequency', 0.1)
        scale = params.get('scale', 1.0)
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        
        radius = (float(byte) + 1.0) * scale
        x = cx + math.cos(i * k) * radius
        y = cy + math.sin(i * k) * radius
        return x, y
    
    def get_bounds(self, data_len: int, params: dict) -> Tuple[float, float, float, float]:
        scale = params.get('scale', 1.0)
        max_r = 256.0 * scale
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        return (cx - max_r, cy - max_r, cx + max_r, cy + max_r)
    
    def get_default_params(self) -> dict:
        return {
            'angular_frequency': 0.1,
            'scale': 1.0,
            'center_x': 0.0,
            'center_y': 0.0,
        }

    def get_audio_coupled_parameters(self) -> dict:
        # Angular frequency and scale define scatter ring structure.
        return {
            'angular_frequency': 'angular_frequency',
            'scale': 'scale',
        }
    
    def get_coordinate_model(self) -> str:
        return 'polar'
    
    def get_continuity_axes(self) -> List[str]:
        return ['theta']
    
    def get_energy_axes(self) -> List[str]:
        return ['radius']
    
    def get_parameter_schema(self) -> Dict[str, dict]:
        return {
            'angular_frequency': {
                'type': 'float',
                'required': False,
                'default': 0.1,
                'min': 0.0,
                'max': 10.0,
                'label': 'Angular frequency'
            },
            'scale': {
                'type': 'float',
                'required': False,
                'default': 1.0,
                'min': 0.01,
                'max': 100.0,
                'label': 'Scale'
            },
            'center_x': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center X'
            },
            'center_y': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center Y'
            }
        }


class LiquidMetalProjection(ProjectionTransform):
    """Smooth flowing movement – byte values bend the spiral."""
    
    def project(self, i: int, byte: int, params: dict) -> Tuple[float, float]:
        k = params.get('angular_frequency', 0.1)
        f = params.get('bend_frequency', 0.01)
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        
        r = math.sqrt(float(i))
        theta = i * k + math.sin(float(byte) * f)
        
        x = cx + r * math.cos(theta)
        y = cy + r * math.sin(theta)
        return x, y
    
    def get_bounds(self, data_len: int, params: dict) -> Tuple[float, float, float, float]:
        if data_len > 0:
            max_r = math.sqrt(float(data_len - 1))
        else:
            max_r = 0.0
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        return (cx - max_r, cy - max_r, cx + max_r, cy + max_r)
    
    def get_default_params(self) -> dict:
        return {
            'angular_frequency': 0.1,
            'bend_frequency': 0.01,
            'center_x': 0.0,
            'center_y': 0.0,
        }

    def get_audio_coupled_parameters(self) -> dict:
        # Angular frequency and bend_frequency shape flowing spiral geometry.
        return {
            'angular_frequency': 'angular_frequency',
            'bend_frequency': 'bend_frequency',
        }
    
    def get_coordinate_model(self) -> str:
        return 'spiral'
    
    def get_continuity_axes(self) -> List[str]:
        return ['radius', 'theta']
    
    def get_energy_axes(self) -> List[str]:
        return ['radius']
    
    def get_parameter_schema(self) -> Dict[str, dict]:
        return {
            'angular_frequency': {
                'type': 'float',
                'required': False,
                'default': 0.1,
                'min': 0.0,
                'max': 10.0,
                'label': 'Angular frequency'
            },
            'bend_frequency': {
                'type': 'float',
                'required': False,
                'default': 0.01,
                'min': 0.0,
                'max': 1.0,
                'label': 'Bend frequency'
            },
            'center_x': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center X'
            },
            'center_y': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center Y'
            }
        }


class RadialFlameProjection(ProjectionTransform):
    """Byte controls rotation – solar storm appearance."""
    
    def project(self, i: int, byte: int, params: dict) -> Tuple[float, float]:
        N = params.get('data_length', 1000)
        max_radius = params.get('max_radius', 100.0)
        k = params.get('angular_scale', 0.1)
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        
        r = (float(i) / float(N)) * max_radius if N > 0 else 0.0
        theta = float(byte) * k
        
        x = cx + r * math.cos(theta)
        y = cy + r * math.sin(theta)
        return x, y
    
    def get_bounds(self, data_len: int, params: dict) -> Tuple[float, float, float, float]:
        max_radius = params.get('max_radius', 100.0)
        cx = params.get('center_x', 0.0)
        cy = params.get('center_y', 0.0)
        return (cx - max_radius, cy - max_radius, cx + max_radius, cy + max_radius)
    
    def get_default_params(self) -> dict:
        return {
            'max_radius': 100.0,
            'angular_scale': 0.1,
            'center_x': 0.0,
            'center_y': 0.0,
        }

    def get_audio_coupled_parameters(self) -> dict:
        # max_radius and angular_scale determine radial spread and rotation.
        return {
            'max_radius': 'max_radius',
            'angular_scale': 'angular_scale',
        }
    
    def get_coordinate_model(self) -> str:
        return 'polar'
    
    def get_continuity_axes(self) -> List[str]:
        return ['radius', 'theta']
    
    def get_energy_axes(self) -> List[str]:
        return ['radius']
    
    def get_parameter_schema(self) -> Dict[str, dict]:
        return {
            'max_radius': {
                'type': 'float',
                'required': False,
                'default': 100.0,
                'min': 0.1,
                'max': 10000.0,
                'label': 'Max radius'
            },
            'angular_scale': {
                'type': 'float',
                'required': False,
                'default': 0.1,
                'min': 0.0,
                'max': 10.0,
                'label': 'Angular scale'
            },
            'center_x': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center X'
            },
            'center_y': {
                'type': 'float',
                'required': False,
                'default': 0.0,
                'label': 'Center Y'
            },
            'data_length': {
                'type': 'int',
                'required': True,
                'min': 1,
                'max': 1000000000,
                'label': 'Data length (bytes)'
            }
        }


def register_projection_transforms() -> None:
    """Register all built-in projection transforms."""
    register_projection_transform('linear', LinearProjection())
    register_projection_transform('vortex_bloom', VortexBloomProjection())
    register_projection_transform('nebula_drift', NebulaDriftProjection())
    register_projection_transform('pulse_mandala', PulseMandalaProjection())
    register_projection_transform('wave_fabric', WaveFabricProjection())
    register_projection_transform('orbit_rings', OrbitRingsProjection())
    register_projection_transform('quantum_scatter', QuantumScatterProjection())
    register_projection_transform('liquid_metal', LiquidMetalProjection())
    register_projection_transform('radial_flame', RadialFlameProjection())
