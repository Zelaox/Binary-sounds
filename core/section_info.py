"""
Section Information
Standardized section information from binary parsers.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class SectionInfo:
    """Standardized section information from parsers."""
    name: str              # Section name (e.g., ".text", "IHDR", "file1.txt")
    offset: int            # Byte offset in file
    size: int              # Size in bytes
    section_type: str      # Type/category (e.g., "code", "data", "header", "metadata")
    format_name: str       # Source format (e.g., "pe", "elf", "png")
    metadata: dict         # Format-specific metadata (optional)
    
    def __post_init__(self):
        """Validate section info."""
        if not self.name:
            raise ValueError("Section name must be non-empty")
        if self.offset < 0:
            raise ValueError(f"Section offset must be >= 0, got {self.offset}")
        if self.size < 0:
            raise ValueError(f"Section size must be >= 0, got {self.size}")
        if not self.section_type:
            raise ValueError("Section type must be non-empty")
        if not self.format_name:
            raise ValueError("Format name must be non-empty")
        if not isinstance(self.metadata, dict):
            raise TypeError(f"Metadata must be dict, got {type(self.metadata)}")


def section_dict_to_info(section_dict: dict, format_name: str) -> SectionInfo:
    """
    Convert parser section dict to SectionInfo.
    
    Args:
        section_dict: Dict with 'name', 'offset', 'size', 'type' (and optional 'metadata')
        format_name: Source format name
    
    Returns:
        SectionInfo instance
    """
    return SectionInfo(
        name=section_dict.get('name', ''),
        offset=section_dict.get('offset', 0),
        size=section_dict.get('size', 0),
        section_type=section_dict.get('type', 'unknown'),
        format_name=format_name,
        metadata=section_dict.get('metadata', {}),
    )
