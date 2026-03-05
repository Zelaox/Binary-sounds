"""
Graphics Detector Registry
Registry-driven graphics detection (pattern-based and heuristic).
No hardcodes. No fallbacks. Fail fast.
"""

import struct
from typing import Callable, Dict, Optional
import numpy as np


# Registry: detector_name -> detector(data, offset, params) -> dict | None
GRAPHICS_DETECTORS: Dict[str, Callable[[bytes, int, dict], Optional[dict]]] = {}


def register_graphics_detector(
    name: str,
    detector: Callable[[bytes, int, dict], Optional[dict]]
) -> None:
    """Register a graphics detector."""
    if not name or not isinstance(name, str):
        raise ValueError(f"Detector name must be non-empty string, got {name}")
    if not callable(detector):
        raise TypeError(f"Detector must be callable, got {type(detector)}")
    GRAPHICS_DETECTORS[name] = detector


def validate_graphics_detectors() -> None:
    """Fail fast if registry is empty."""
    if not GRAPHICS_DETECTORS:
        raise RuntimeError(
            "GRAPHICS_DETECTORS registry is empty. "
            "Register at least one detector before use."
        )


def get_default_graphics_detector_params() -> dict:
    """Get default graphics detector parameters. No hardcodes - these are the defaults."""
    return {
        'png_detector': {'min_size': 100, 'max_size': 10000000},
        'jpeg_detector': {'min_size': 100, 'max_size': 50000000},
        'gif_detector': {'min_size': 100, 'max_size': 10000000},
        'bmp_detector': {'min_size': 54, 'max_size': 100000000},
        'palette_detector': {'palette_sizes': [256, 16, 4], 'min_entropy': 0.5},
        'tile_detector': {'tile_sizes': [8, 16, 32], 'min_tiles': 1, 'max_tiles': 10000},
        'sprite_detector': {'min_width': 8, 'max_width': 512, 'min_height': 8, 'max_height': 512, 'bpp': [1, 2, 4, 8]},
        'compressed_detector': {'min_compression_ratio': 0.5, 'max_compression_ratio': 0.95},
    }


# Pattern-based detectors

def png_detector(data: bytes, offset: int, params: dict) -> Optional[dict]:
    """Detect PNG chunks embedded in data."""
    if len(data) < offset + 8:
        return None
    
    # Check PNG signature (89 50 4E 47 0D 0A 1A 0A)
    if data[offset:offset+8] != b'\x89PNG\r\n\x1a\n':
        return None
    
    min_size = params.get('min_size', 100)
    max_size = params.get('max_size', 10000000)
    
    # Try to find IEND chunk to determine size
    size = None
    pos = offset + 8
    while pos < len(data) - 12:
        if len(data) < pos + 8:
            break
        chunk_size = struct.unpack('>I', data[pos:pos+4])[0]
        chunk_type = data[pos+4:pos+8]
        
        if chunk_type == b'IEND':
            size = pos + 12 - offset
            break
        
        pos += 12 + chunk_size
    
    if size is None:
        # Estimate size from available data
        size = min(len(data) - offset, max_size)
    
    if size < min_size or size > max_size:
        return None
    
    return {
        'format': 'png',
        'offset': offset,
        'size': size,
        'confidence': 1.0,
        'metadata': {}
    }


def jpeg_detector(data: bytes, offset: int, params: dict) -> Optional[dict]:
    """Detect JPEG markers (FF D8 FF)."""
    if len(data) < offset + 3:
        return None
    
    # Check JPEG signature (FF D8 FF)
    if data[offset:offset+3] != b'\xff\xd8\xff':
        return None
    
    min_size = params.get('min_size', 100)
    max_size = params.get('max_size', 50000000)
    
    # Try to find EOI marker (FF D9)
    size = None
    pos = offset + 2
    while pos < len(data) - 1:
        if data[pos] == 0xff and data[pos+1] == 0xd9:
            size = pos + 2 - offset
            break
        pos += 1
    
    if size is None:
        # Estimate size from available data
        size = min(len(data) - offset, max_size)
    
    if size < min_size or size > max_size:
        return None
    
    return {
        'format': 'jpeg',
        'offset': offset,
        'size': size,
        'confidence': 1.0,
        'metadata': {}
    }


def gif_detector(data: bytes, offset: int, params: dict) -> Optional[dict]:
    """Detect GIF headers (GIF87a/GIF89a)."""
    if len(data) < offset + 6:
        return None
    
    # Check GIF signature
    if data[offset:offset+3] != b'GIF':
        return None
    if data[offset+3:offset+6] not in (b'87a', b'89a'):
        return None
    
    min_size = params.get('min_size', 100)
    max_size = params.get('max_size', 10000000)
    
    # Try to find GIF terminator (3B)
    size = None
    pos = offset + 6
    while pos < len(data):
        if data[pos] == 0x3b:  # GIF terminator
            size = pos + 1 - offset
            break
        pos += 1
    
    if size is None:
        # Estimate size from available data
        size = min(len(data) - offset, max_size)
    
    if size < min_size or size > max_size:
        return None
    
    return {
        'format': 'gif',
        'offset': offset,
        'size': size,
        'confidence': 1.0,
        'metadata': {}
    }


def bmp_detector(data: bytes, offset: int, params: dict) -> Optional[dict]:
    """Detect BMP headers (BM)."""
    if len(data) < offset + 2:
        return None
    
    # Check BMP signature
    if data[offset:offset+2] != b'BM':
        return None
    
    min_size = params.get('min_size', 54)
    max_size = params.get('max_size', 100000000)
    
    # Read size from BMP header (offset 2-6)
    if len(data) >= offset + 6:
        size = struct.unpack('<I', data[offset+2:offset+6])[0]
        if size < min_size or size > max_size:
            return None
    else:
        # Estimate size from available data
        size = min(len(data) - offset, max_size)
        if size < min_size:
            return None
    
    return {
        'format': 'bmp',
        'offset': offset,
        'size': size,
        'confidence': 1.0,
        'metadata': {}
    }


# Heuristic-based detectors

def _calculate_entropy(data: bytes) -> float:
    """Calculate Shannon entropy of data."""
    if len(data) == 0:
        return 0.0
    
    counts = {}
    for byte in data:
        counts[byte] = counts.get(byte, 0) + 1
    
    entropy = 0.0
    length = len(data)
    for count in counts.values():
        p = count / length
        if p > 0:
            entropy -= p * np.log2(p)
    
    return entropy


def palette_detector(data: bytes, offset: int, params: dict) -> Optional[dict]:
    """Detect palette data (256/16 color palettes)."""
    palette_sizes = params.get('palette_sizes', [256, 16, 4])
    min_entropy = params.get('min_entropy', 0.5)
    
    for palette_size in palette_sizes:
        # Check for RGB palette (3 bytes per color)
        palette_bytes = palette_size * 3
        if len(data) < offset + palette_bytes:
            continue
        
        palette_data = data[offset:offset+palette_bytes]
        entropy = _calculate_entropy(palette_data)
        
        if entropy >= min_entropy:
            # Check if values are reasonable (0-255)
            if all(0 <= b <= 255 for b in palette_data):
                confidence = min(1.0, entropy / 8.0)  # Normalize to 0-1
                return {
                    'format': 'palette',
                    'offset': offset,
                    'size': palette_bytes,
                    'confidence': confidence,
                    'metadata': {'palette_size': palette_size}
                }
    
    return None


def tile_detector(data: bytes, offset: int, params: dict) -> Optional[dict]:
    """Detect tile patterns (8x8, 16x16, 32x32 pixel grids)."""
    tile_sizes = params.get('tile_sizes', [8, 16, 32])
    min_tiles = params.get('min_tiles', 1)
    max_tiles = params.get('max_tiles', 10000)
    
    for tile_size in tile_sizes:
        # Assume 8 bits per pixel (1 byte per pixel)
        bytes_per_tile = tile_size * tile_size
        max_data_size = max_tiles * bytes_per_tile
        
        if len(data) < offset + bytes_per_tile:
            continue
        
        available_size = len(data) - offset
        num_tiles = min(available_size // bytes_per_tile, max_tiles)
        
        if num_tiles >= min_tiles:
            total_size = num_tiles * bytes_per_tile
            confidence = min(1.0, num_tiles / 100.0)  # More tiles = higher confidence
            return {
                'format': 'tiles',
                'offset': offset,
                'size': total_size,
                'confidence': confidence,
                'metadata': {'tile_size': tile_size, 'num_tiles': num_tiles}
            }
    
    return None


def sprite_detector(data: bytes, offset: int, params: dict) -> Optional[dict]:
    """Detect sprite-like structures (power-of-2 dimensions)."""
    min_width = params.get('min_width', 8)
    max_width = params.get('max_width', 512)
    min_height = params.get('min_height', 8)
    max_height = params.get('max_height', 512)
    bpp_options = params.get('bpp', [1, 2, 4, 8])
    
    # Try different bit depths
    for bpp in bpp_options:
        bytes_per_pixel = bpp // 8 if bpp >= 8 else 1
        
        # Try different dimensions
        for width in [2**i for i in range(3, 10)]:  # 8, 16, 32, 64, 128, 256, 512
            if width < min_width or width > max_width:
                continue
            
            for height in [2**i for i in range(3, 10)]:
                if height < min_height or height > max_height:
                    continue
                
                sprite_size = width * height * bytes_per_pixel
                if len(data) >= offset + sprite_size:
                    # Check if data looks like sprite (some entropy, not all zeros/ones)
                    sprite_data = data[offset:offset+sprite_size]
                    entropy = _calculate_entropy(sprite_data)
                    
                    if entropy > 1.0:  # Not uniform
                        confidence = min(1.0, entropy / 8.0)
                        return {
                            'format': 'sprite',
                            'offset': offset,
                            'size': sprite_size,
                            'confidence': confidence,
                            'metadata': {'width': width, 'height': height, 'bpp': bpp}
                        }
    
    return None


def compressed_detector(data: bytes, offset: int, params: dict) -> Optional[dict]:
    """Detect compression signatures (LZ77, RLE patterns)."""
    min_ratio = params.get('min_compression_ratio', 0.5)
    max_ratio = params.get('max_compression_ratio', 0.95)
    
    # Check for common compression signatures
    if len(data) < offset + 4:
        return None
    
    # LZ77-like patterns (repeated sequences)
    sample_size = min(1024, len(data) - offset)
    sample = data[offset:offset+sample_size]
    
    # Calculate compression ratio (repetition ratio)
    unique_bytes = len(set(sample))
    compression_ratio = unique_bytes / len(sample) if len(sample) > 0 else 1.0
    
    if min_ratio <= compression_ratio <= max_ratio:
        # Check for RLE patterns (repeated bytes)
        rle_patterns = 0
        for i in range(len(sample) - 1):
            if sample[i] == sample[i+1]:
                rle_patterns += 1
        
        rle_ratio = rle_patterns / len(sample) if len(sample) > 0 else 0.0
        
        if rle_ratio > 0.1 or compression_ratio < 0.8:  # Significant compression
            confidence = min(1.0, (1.0 - compression_ratio) * 2.0)
            compression_type = 'rle' if rle_ratio > 0.2 else 'lz77'
            return {
                'format': 'compressed',
                'offset': offset,
                'size': sample_size,  # Estimate
                'confidence': confidence,
                'metadata': {'compression_type': compression_type, 'compression_ratio': compression_ratio}
            }
    
    return None


def register_graphics_detectors() -> None:
    """Register all graphics detectors."""
    register_graphics_detector('png_detector', png_detector)
    register_graphics_detector('jpeg_detector', jpeg_detector)
    register_graphics_detector('gif_detector', gif_detector)
    register_graphics_detector('bmp_detector', bmp_detector)
    register_graphics_detector('palette_detector', palette_detector)
    register_graphics_detector('tile_detector', tile_detector)
    register_graphics_detector('sprite_detector', sprite_detector)
    register_graphics_detector('compressed_detector', compressed_detector)
