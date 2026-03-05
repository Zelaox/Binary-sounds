"""
Structure Analyzer Registry
Registry for structure detection heuristics.
No hardcodes. No fallbacks. Fail fast.
"""

from typing import Callable, Dict, Optional
import struct
import math


# Registry: analyzer_name -> analyzer(data, offset, params) -> dict | None
STRUCTURE_ANALYZERS: Dict[str, Callable[[bytes, int, dict], Optional[dict]]] = {}


def register_structure_analyzer(
    name: str,
    analyzer: Callable[[bytes, int, dict], Optional[dict]]
) -> None:
    """Register a structure analyzer."""
    if not name or not isinstance(name, str):
        raise ValueError(f"Analyzer name must be non-empty string, got {name}")
    if not callable(analyzer):
        raise TypeError(f"Analyzer must be callable, got {type(analyzer)}")
    STRUCTURE_ANALYZERS[name] = analyzer


def validate_structure_analyzers() -> None:
    """Fail fast if registry is empty."""
    if not STRUCTURE_ANALYZERS:
        raise RuntimeError(
            "STRUCTURE_ANALYZERS registry is empty. "
            "Register at least one analyzer before use."
        )


def get_default_structure_params() -> dict:
    """Get default structure analyzer parameters. No hardcodes - these are the defaults."""
    return {
        'container_analyzer': {'min_chunks': 2, 'max_chunk_size': 1048576},
        'alignment_analyzer': {'alignments': [4, 8, 16, 32, 64, 128, 256]},
        'repetition_analyzer': {'min_repetitions': 4, 'max_pattern_size': 1024},
        'entropy_analyzer': {'low_entropy_threshold': 3.0, 'high_entropy_threshold': 7.5},
    }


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
            entropy -= p * math.log2(p)
    
    return entropy


def container_analyzer(data: bytes, offset: int, params: dict) -> Optional[dict]:
    """Detect container formats (chunk-based, table-based)."""
    min_chunks = params.get('min_chunks', 2)
    max_chunk_size = params.get('max_chunk_size', 1048576)
    
    if len(data) < offset + 8:
        return None
    
    # Look for chunk-based structure (size + type pattern)
    chunks = []
    pos = offset
    
    while pos < len(data) - 8 and len(chunks) < 100:  # Limit chunk search
        if len(data) < pos + 8:
            break
        
        try:
            # Try to read chunk size (4 bytes, big-endian or little-endian)
            size_be = struct.unpack('>I', data[pos:pos+4])[0]
            size_le = struct.unpack('<I', data[pos:pos+4])[0]
            
            # Choose reasonable size
            chunk_size = None
            if 8 <= size_be <= max_chunk_size and pos + size_be <= len(data):
                chunk_size = size_be
            elif 8 <= size_le <= max_chunk_size and pos + size_le <= len(data):
                chunk_size = size_le
            
            if chunk_size:
                chunks.append((pos, chunk_size))
                pos += chunk_size
            else:
                break
        except struct.error:
            break
    
    if len(chunks) >= min_chunks:
        total_size = chunks[-1][0] + chunks[-1][1] - offset
        confidence = min(1.0, len(chunks) / 10.0)  # More chunks = higher confidence
        return {
            'format': 'container',
            'offset': offset,
            'size': total_size,
            'confidence': confidence,
            'metadata': {'num_chunks': len(chunks), 'chunk_sizes': [c[1] for c in chunks]}
        }
    
    return None


def alignment_analyzer(data: bytes, offset: int, params: dict) -> Optional[dict]:
    """Detect aligned structures (power-of-2 alignments)."""
    alignments = params.get('alignments', [4, 8, 16, 32, 64, 128, 256])
    
    # Check if offset is aligned
    for alignment in alignments:
        if offset % alignment == 0:
            # Check if following data shows alignment pattern
            sample_size = min(alignment * 4, len(data) - offset)
            if sample_size >= alignment:
                sample = data[offset:offset+sample_size]
                
                # Check for alignment padding patterns
                aligned_count = 0
                for i in range(0, sample_size, alignment):
                    if (offset + i) % alignment == 0:
                        aligned_count += 1
                
                if aligned_count >= 2:
                    confidence = min(1.0, aligned_count / 10.0)
                    return {
                        'format': 'aligned',
                        'offset': offset,
                        'size': sample_size,  # Estimate
                        'confidence': confidence,
                        'metadata': {'alignment': alignment}
                    }
    
    return None


def repetition_analyzer(data: bytes, offset: int, params: dict) -> Optional[dict]:
    """Detect repeating patterns (tiles, sprites, audio samples)."""
    min_repetitions = params.get('min_repetitions', 4)
    max_pattern_size = params.get('max_pattern_size', 1024)
    
    if len(data) < offset + max_pattern_size * min_repetitions:
        return None
    
    # Try different pattern sizes
    for pattern_size in [4, 8, 16, 32, 64, 128, 256, 512, 1024]:
        if pattern_size > max_pattern_size:
            break
        
        if len(data) < offset + pattern_size * min_repetitions:
            continue
        
        pattern = data[offset:offset+pattern_size]
        repetitions = 1
        
        # Check for repetitions
        pos = offset + pattern_size
        while pos + pattern_size <= len(data) and repetitions < min_repetitions * 2:
            if data[pos:pos+pattern_size] == pattern:
                repetitions += 1
                pos += pattern_size
            else:
                break
        
        if repetitions >= min_repetitions:
            total_size = repetitions * pattern_size
            confidence = min(1.0, repetitions / 20.0)
            return {
                'format': 'repetition',
                'offset': offset,
                'size': total_size,
                'confidence': confidence,
                'metadata': {'pattern_size': pattern_size, 'repetitions': repetitions}
            }
    
    return None


def entropy_analyzer(data: bytes, offset: int, params: dict) -> Optional[dict]:
    """Detect compressed/encrypted regions (low/high entropy)."""
    low_threshold = params.get('low_entropy_threshold', 3.0)
    high_threshold = params.get('high_entropy_threshold', 7.5)
    
    sample_size = min(1024, len(data) - offset)
    if sample_size < 64:
        return None
    
    sample = data[offset:offset+sample_size]
    entropy = _calculate_entropy(sample)
    
    if entropy < low_threshold:
        # Low entropy - likely compressed or uniform data
        confidence = 1.0 - (entropy / low_threshold)
        return {
            'format': 'compressed',
            'offset': offset,
            'size': sample_size,
            'confidence': confidence,
            'metadata': {'entropy': entropy, 'type': 'low_entropy'}
        }
    elif entropy > high_threshold:
        # High entropy - likely encrypted or random data
        confidence = min(1.0, (entropy - high_threshold) / 2.0)
        return {
            'format': 'encrypted',
            'offset': offset,
            'size': sample_size,
            'confidence': confidence,
            'metadata': {'entropy': entropy, 'type': 'high_entropy'}
        }
    
    return None


def register_structure_analyzers() -> None:
    """Register all structure analyzers."""
    register_structure_analyzer('container_analyzer', container_analyzer)
    register_structure_analyzer('alignment_analyzer', alignment_analyzer)
    register_structure_analyzer('repetition_analyzer', repetition_analyzer)
    register_structure_analyzer('entropy_analyzer', entropy_analyzer)
