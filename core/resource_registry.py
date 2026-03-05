"""
Resource Registry
Registry for discovered resources with metadata.
No hardcodes. No fallbacks. Fail fast.
"""

from dataclasses import dataclass, field
from typing import Dict, List
import uuid


@dataclass
class DiscoveredResource:
    """Discovered resource with metadata."""
    resource_id: str              # Unique ID
    offset: int                   # Byte offset
    size: int                     # Size in bytes
    resource_type: str            # Type: 'graphics', 'debug_resource', 'hidden_resource', 'format_structure'
    format: str                   # Format: 'png', 'jpeg', 'sprite', 'tiles', etc.
    confidence: float             # Detection confidence (0.0-1.0)
    metadata: dict                # Format-specific metadata
    references: List[int] = field(default_factory=list)  # List of offsets that reference this resource
    is_referenced: bool = False   # Whether resource is referenced by code/data
    section_name: str = ""        # Section name for visualization
    section_type: str = ""        # Section type for coloring
    
    def __post_init__(self):
        """Validate resource data."""
        if not self.resource_id:
            raise ValueError("resource_id must be non-empty")
        if self.offset < 0:
            raise ValueError(f"offset must be >= 0, got {self.offset}")
        if self.size < 0:
            raise ValueError(f"size must be >= 0, got {self.size}")
        if not self.resource_type:
            raise ValueError("resource_type must be non-empty")
        if not self.format:
            raise ValueError("format must be non-empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be 0.0-1.0, got {self.confidence}")
        if not isinstance(self.metadata, dict):
            raise TypeError(f"metadata must be dict, got {type(self.metadata)}")
        if not isinstance(self.references, list):
            raise TypeError(f"references must be list, got {type(self.references)}")


# Registry: resource_id -> DiscoveredResource
DISCOVERED_RESOURCES: Dict[str, DiscoveredResource] = {}


def register_resource(resource: DiscoveredResource) -> None:
    """Register a discovered resource."""
    if not isinstance(resource, DiscoveredResource):
        raise TypeError(f"resource must be DiscoveredResource, got {type(resource)}")
    DISCOVERED_RESOURCES[resource.resource_id] = resource


def get_resource(resource_id: str) -> DiscoveredResource:
    """Get resource by ID."""
    if resource_id not in DISCOVERED_RESOURCES:
        raise KeyError(f"Resource '{resource_id}' not found")
    return DISCOVERED_RESOURCES[resource_id]


def get_resources_by_type(resource_type: str) -> List[DiscoveredResource]:
    """Get all resources of specified type."""
    return [r for r in DISCOVERED_RESOURCES.values() if r.resource_type == resource_type]


def get_unreferenced_resources() -> List[DiscoveredResource]:
    """Get all resources that are not referenced."""
    return [r for r in DISCOVERED_RESOURCES.values() if not r.is_referenced]


def add_reference(resource_id: str, reference_offset: int) -> None:
    """Add a reference to a resource."""
    if resource_id not in DISCOVERED_RESOURCES:
        raise KeyError(f"Resource '{resource_id}' not found")
    
    resource = DISCOVERED_RESOURCES[resource_id]
    if reference_offset not in resource.references:
        resource.references.append(reference_offset)
    resource.is_referenced = True


def clear_resources() -> None:
    """Clear all registered resources."""
    DISCOVERED_RESOURCES.clear()


def generate_resource_id() -> str:
    """Generate a unique resource ID."""
    return str(uuid.uuid4())
