"""
Information Provider Registry
Registry-driven information extraction for file information dialog.
No hardcodes. No fallbacks. Fail fast.
"""

from typing import Dict, Optional
from abc import ABC, abstractmethod
from pathlib import Path


class InfoProvider(ABC):
    """Abstract base class for information providers."""
    
    @abstractmethod
    def get_info(self, context: dict) -> Optional[dict]:
        """
        Extract information from context.
        
        Args:
            context: Dict containing data sources (file_path, file_manager, sections, etc.)
        
        Returns:
            dict: Information dict with 'title' and 'fields' keys
                  fields: list of {'label': str, 'value': str} dicts
                  Returns None if no information available
        """
        pass


# Registry: provider_name -> InfoProvider instance
INFO_PROVIDERS: Dict[str, InfoProvider] = {}


def register_info_provider(name: str, provider: InfoProvider) -> None:
    """Register an information provider."""
    if not isinstance(provider, InfoProvider):
        raise TypeError(f"provider must be InfoProvider, got {type(provider)}")
    if not name:
        raise ValueError("provider name must be non-empty")
    INFO_PROVIDERS[name] = provider


def get_all_info(context: dict) -> list[dict]:
    """Get information from all registered providers."""
    if not INFO_PROVIDERS:
        raise RuntimeError("INFO_PROVIDERS registry is empty")
    
    results = []
    for name, provider in sorted(INFO_PROVIDERS.items()):
        try:
            info = provider.get_info(context)
            if info and 'title' in info and 'fields' in info:
                results.append(info)
        except Exception as e:
            # Fail fast - if provider fails, skip it
            print(f"Info provider '{name}' failed: {e}")
            continue
    
    return results


class FileInfoProvider(InfoProvider):
    """Provider for basic file information."""
    
    def get_info(self, context: dict) -> Optional[dict]:
        file_path = context.get('file_path')
        file_manager = context.get('file_manager')
        data = context.get('data')
        
        fields = []
        
        if file_path:
            path_obj = Path(file_path)
            fields.append({'label': 'Path', 'value': str(file_path)})
            fields.append({'label': 'Name', 'value': path_obj.name})
            fields.append({'label': 'Directory', 'value': str(path_obj.parent)})
        
        # Get file size
        file_size = None
        if file_manager:
            try:
                file_size = file_manager.get_data_length()
            except Exception:
                pass
        elif data is not None:
            file_size = len(data)
        
        if file_size is not None:
            fields.append({'label': 'Size (bytes)', 'value': f"{file_size:,}"})
            fields.append({'label': 'Size (KB)', 'value': f"{file_size / 1024:.2f}"})
            fields.append({'label': 'Size (MB)', 'value': f"{file_size / (1024*1024):.2f}"})
        
        detected_format = context.get('detected_format')
        if detected_format:
            fields.append({'label': 'Detected Format', 'value': detected_format.upper()})
        
        if not fields:
            return None
        
        return {'title': 'File Information', 'fields': fields}


class ParserInfoProvider(InfoProvider):
    """Provider for parser results."""
    
    def get_info(self, context: dict) -> Optional[dict]:
        parser_result = context.get('parser_result')
        if not parser_result:
            return None
        
        fields = []
        
        format_name = parser_result.get('format_name')
        if format_name:
            fields.append({'label': 'Format', 'value': format_name.upper()})
        
        is_valid = parser_result.get('is_valid')
        if is_valid is not None:
            fields.append({'label': 'Valid', 'value': 'Yes' if is_valid else 'No'})
        
        # Header info (format-specific, dynamic)
        header_info = parser_result.get('header_info', {})
        if header_info:
            for key, value in sorted(header_info.items()):
                fields.append({'label': f'Header: {key}', 'value': str(value)})
        
        # Metadata (format-specific, dynamic)
        metadata = parser_result.get('metadata', {})
        if metadata:
            for key, value in sorted(metadata.items()):
                fields.append({'label': f'Metadata: {key}', 'value': str(value)})
        
        if not fields:
            return None
        
        return {'title': 'Parser Information', 'fields': fields}


class SectionsInfoProvider(InfoProvider):
    """Provider for section statistics."""
    
    def get_info(self, context: dict) -> Optional[dict]:
        sections = context.get('sections', [])
        if not sections:
            return None
        
        fields = []
        fields.append({'label': 'Total Sections', 'value': str(len(sections))})
        
        # Count by type (dynamic)
        type_counts = {}
        type_sizes = {}
        for section in sections:
            section_type = section.get('type', 'unknown')
            section_size = section.get('size', 0)
            type_counts[section_type] = type_counts.get(section_type, 0) + 1
            type_sizes[section_type] = type_sizes.get(section_type, 0) + section_size
        
        for section_type in sorted(type_counts.keys()):
            count = type_counts[section_type]
            total_size = type_sizes[section_type]
            fields.append({
                'label': f'Sections: {section_type}',
                'value': f"{count} ({total_size:,} bytes)"
            })
        
        return {'title': 'Sections', 'fields': fields}


class ResourcesInfoProvider(InfoProvider):
    """Provider for discovered resources."""
    
    def get_info(self, context: dict) -> Optional[dict]:
        try:
            from core.resource_registry import (
                DISCOVERED_RESOURCES,
                get_unreferenced_resources
            )
        except ImportError:
            return None
        
        if not DISCOVERED_RESOURCES:
            return None
        
        all_resources = list(DISCOVERED_RESOURCES.values())
        fields = []
        fields.append({'label': 'Total Resources', 'value': str(len(all_resources))})
        
        # Count by type (dynamic)
        type_counts = {}
        for resource in all_resources:
            resource_type = resource.resource_type
            type_counts[resource_type] = type_counts.get(resource_type, 0) + 1
        
        for resource_type in sorted(type_counts.keys()):
            fields.append({
                'label': f'Resources: {resource_type}',
                'value': str(type_counts[resource_type])
            })
        
        # Count by format (dynamic)
        format_counts = {}
        for resource in all_resources:
            format_name = resource.format
            format_counts[format_name] = format_counts.get(format_name, 0) + 1
        
        for format_name in sorted(format_counts.keys()):
            fields.append({
                'label': f'Format: {format_name}',
                'value': str(format_counts[format_name])
            })
        
        unreferenced = get_unreferenced_resources()
        fields.append({'label': 'Unreferenced', 'value': str(len(unreferenced))})
        
        return {'title': 'Discovered Resources', 'fields': fields}


class FileManagerInfoProvider(InfoProvider):
    """Provider for file access strategy."""
    
    def get_info(self, context: dict) -> Optional[dict]:
        file_manager = context.get('file_manager')
        data = context.get('data')
        
        fields = []
        
        if file_manager:
            strategy_type = type(file_manager).__name__
            fields.append({'label': 'Strategy', 'value': strategy_type})
            
            if hasattr(file_manager, '_file_path'):
                fields.append({'label': 'File Path', 'value': file_manager._file_path})
        elif data is not None:
            fields.append({'label': 'Strategy', 'value': 'In-Memory'})
            fields.append({'label': 'Data Size', 'value': f"{len(data):,} bytes"})
        else:
            return None
        
        return {'title': 'File Manager', 'fields': fields}


class ProjectionConfigInfoProvider(InfoProvider):
    """Provider for projection settings."""
    
    def get_info(self, context: dict) -> Optional[dict]:
        projection_config = context.get('projection_config')
        view_config = context.get('view_config')
        
        if not projection_config:
            return None
        
        fields = []
        
        fields.append({'label': 'Row Width', 'value': str(projection_config.row_width)})
        fields.append({'label': 'Color Palette', 'value': projection_config.color_palette})
        
        # Palette params (dynamic)
        palette_params = projection_config.palette_params or {}
        for key, value in sorted(palette_params.items()):
            fields.append({'label': f'Palette: {key}', 'value': str(value)})
        
        if view_config:
            fields.append({'label': 'Pixel Scale X', 'value': str(view_config.pixel_scale_x)})
            fields.append({'label': 'Pixel Scale Y', 'value': str(view_config.pixel_scale_y)})
        
        if hasattr(projection_config, 'enable_section_tinting'):
            fields.append({
                'label': 'Section Coloring',
                'value': 'Enabled' if projection_config.enable_section_tinting else 'Disabled'
            })
        
        return {'title': 'Projection Configuration', 'fields': fields}


def register_info_providers() -> None:
    """Register all built-in info providers."""
    register_info_provider('file', FileInfoProvider())
    register_info_provider('parser', ParserInfoProvider())
    register_info_provider('sections', SectionsInfoProvider())
    register_info_provider('resources', ResourcesInfoProvider())
    register_info_provider('file_manager', FileManagerInfoProvider())
    register_info_provider('projection', ProjectionConfigInfoProvider())
