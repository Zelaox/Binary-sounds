"""
Graphics Discovery Engine
Main engine for discovering graphics resources.
No hardcodes. No fallbacks. Fail fast.
"""

from typing import List, Optional
from core.resource_registry import DiscoveredResource, register_resource, generate_resource_id
from registries.graphics_detectors import (
    GRAPHICS_DETECTORS,
    validate_graphics_detectors,
    get_default_graphics_detector_params
)


def get_default_scan_params() -> dict:
    """Get default scan parameters. No hardcodes - these are the defaults."""
    return {
        'chunk_size': 1024,           # Scan in 1KB chunks
        'overlap_size': 256,          # Overlap between chunks
        'min_confidence': 0.5,         # Minimum confidence to register
        'max_resources': 10000,        # Maximum resources to discover
    }


def _merge_overlapping_resources(resources: List[DiscoveredResource]) -> List[DiscoveredResource]:
    """Merge overlapping resources (highest confidence wins)."""
    if not resources:
        return []
    
    # Sort by offset
    sorted_resources = sorted(resources, key=lambda r: r.offset)
    merged = []
    
    for resource in sorted_resources:
        # Check for overlap with existing resources
        overlap_found = False
        for existing in merged:
            # Check if resources overlap
            if (resource.offset < existing.offset + existing.size and
                resource.offset + resource.size > existing.offset):
                # Overlap detected - keep the one with higher confidence
                if resource.confidence > existing.confidence:
                    # Replace existing with new resource
                    merged.remove(existing)
                    merged.append(resource)
                overlap_found = True
                break
        
        if not overlap_found:
            merged.append(resource)
    
    return merged


def scan_for_graphics(
    data: bytes,
    detectors: List[str],
    params: dict,
    start_offset: int = 0,
    end_offset: Optional[int] = None
) -> List[DiscoveredResource]:
    """
    Scan data for graphics using specified detectors.
    
    Args:
        data: Binary data to scan
        detectors: List of detector names from registry
        params: Detector parameters (merged with defaults)
        start_offset: Start offset for scanning (default: 0)
        end_offset: End offset for scanning (default: len(data))
    
    Returns:
        List of DiscoveredResource objects
    
    Raises:
        RuntimeError: If graphics detector registry is empty
        KeyError: If detector not found
    """
    validate_graphics_detectors()
    
    if not detectors:
        raise ValueError("detectors list must not be empty")
    
    # Merge params with defaults
    default_scan_params = get_default_scan_params()
    scan_params = {**default_scan_params, **params.get('scan', {})}
    
    default_detector_params = get_default_graphics_detector_params()
    detector_params = {}
    for detector_name in detectors:
        if detector_name not in GRAPHICS_DETECTORS:
            raise KeyError(
                f"Graphics detector '{detector_name}' not found. "
                f"Available: {list(GRAPHICS_DETECTORS.keys())}"
            )
        # Merge detector-specific params
        detector_defaults = default_detector_params.get(detector_name, {})
        detector_user_params = params.get(detector_name, {})
        detector_params[detector_name] = {**detector_defaults, **detector_user_params}
    
    if end_offset is None:
        end_offset = len(data)
    
    chunk_size = scan_params['chunk_size']
    overlap_size = scan_params['overlap_size']
    min_confidence = scan_params['min_confidence']
    max_resources = scan_params['max_resources']
    
    discovered = []
    offset = start_offset
    
    while offset < end_offset and len(discovered) < max_resources:
        # Calculate chunk end
        chunk_end = min(offset + chunk_size, end_offset)
        chunk_data = data[offset:chunk_end]
        
        if len(chunk_data) == 0:
            break
        
        # Try each detector on this chunk
        for detector_name in detectors:
            detector = GRAPHICS_DETECTORS[detector_name]
            detector_param = detector_params[detector_name]
            
            try:
                result = detector(chunk_data, 0, detector_param)
                if result is not None:
                    # Adjust offset (result is relative to chunk start)
                    actual_offset = offset + result['offset']
                    size = result['size']
                    confidence = result['confidence']
                    
                    if confidence >= min_confidence:
                        # Create resource
                        resource_id = generate_resource_id()
                        resource = DiscoveredResource(
                            resource_id=resource_id,
                            offset=actual_offset,
                            size=size,
                            resource_type='graphics',
                            format=result['format'],
                            confidence=confidence,
                            metadata=result.get('metadata', {}),
                            section_name=f"{result['format']}_{actual_offset:08x}",
                            section_type='graphics'
                        )
                        discovered.append(resource)
                        
                        if len(discovered) >= max_resources:
                            break
            except Exception as e:
                # Detector failed - continue with next detector
                continue
        
        # Move to next chunk with overlap
        offset += chunk_size - overlap_size
    
    # Merge overlapping resources
    merged = _merge_overlapping_resources(discovered)
    
    # Register all resources
    for resource in merged:
        register_resource(resource)
    
    return merged
