"""
Resource Section Mapper
Map discovered resources to sections for visualization.
No hardcodes. No fallbacks. Fail fast.
"""

from typing import List
from core.resource_registry import DiscoveredResource


def resources_to_sections(
    resources: List[DiscoveredResource]
) -> List[dict]:
    """
    Convert discovered resources to section format for visualization.
    
    Args:
        resources: List of discovered resources
    
    Returns:
        List of section dicts compatible with section coloring system
    """
    sections = []
    for resource in resources:
        section_type = 'unknown'
        if resource.resource_type == 'graphics':
            if not resource.is_referenced:
                section_type = 'unused_graphics'
            else:
                section_type = 'graphics'
        elif resource.resource_type == 'debug_resource':
            section_type = 'debug_resource'
        elif resource.resource_type == 'hidden_resource':
            section_type = 'hidden_resource'
        elif resource.resource_type == 'format_structure':
            section_type = 'format_structure'
        
        # Use section_name if set, otherwise generate from format and offset
        section_name = resource.section_name
        if not section_name:
            section_name = f"{resource.format}_{resource.offset:08x}"
        
        sections.append({
            'name': section_name,
            'offset': resource.offset,
            'size': resource.size,
            'type': section_type,
            'metadata': {
                'resource_id': resource.resource_id,
                'format': resource.format,
                'confidence': resource.confidence,
                **resource.metadata
            }
        })
    return sections
