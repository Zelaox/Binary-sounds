"""
File Information Dialog
Registry-driven file information display.
No hardcodes. No fallbacks. Fail fast.
"""

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QScrollArea, QWidget,
    QLabel, QGroupBox, QFormLayout, QPushButton
)
from PyQt5.QtCore import Qt
from registries.info_providers import get_all_info


class FileInfoDialog(QDialog):
    """Registry-driven file information dialog."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("File Information")
        self.setMinimumWidth(500)
        self.setMinimumHeight(600)
        
        layout = QVBoxLayout(self)
        
        # Scroll area for content
        scroll = QScrollArea()
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)
        
        # Get context from parent
        context = self._build_context(parent)
        
        # Get all information from providers
        try:
            all_info = get_all_info(context)
        except Exception as e:
            # Fail fast - show error
            error_label = QLabel(f"Error loading file information: {e}")
            error_label.setWordWrap(True)
            scroll_layout.addWidget(error_label)
            scroll.setWidget(scroll_widget)
            layout.addWidget(scroll)
            
            # Close button
            close_btn = QPushButton("Close")
            close_btn.clicked.connect(self.accept)
            layout.addWidget(close_btn)
            return
        
        # Display each info group
        for info_group in all_info:
            group = QGroupBox(info_group['title'])
            form = QFormLayout()
            
            for field in info_group['fields']:
                label = QLabel(field['label'] + ":")
                value = QLabel(field['value'])
                value.setTextInteractionFlags(Qt.TextSelectableByMouse)
                form.addRow(label, value)
            
            group.setLayout(form)
            scroll_layout.addWidget(group)
        
        scroll_layout.addStretch()
        scroll.setWidget(scroll_widget)
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll)
        
        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn)
    
    def _build_context(self, parent) -> dict:
        """Build context dict from parent MainWindow."""
        context = {}
        
        if not parent:
            return context
        
        # File info
        if hasattr(parent, '_file_path'):
            context['file_path'] = parent._file_path
        if hasattr(parent, '_file_manager'):
            context['file_manager'] = parent._file_manager
        if hasattr(parent, '_data'):
            context['data'] = parent._data
        if hasattr(parent, '_detected_format'):
            context['detected_format'] = parent._detected_format
        
        # Parser result
        if hasattr(parent, '_parser_result'):
            context['parser_result'] = parent._parser_result
        
        # Sections
        if hasattr(parent, '_sections'):
            context['sections'] = parent._sections
        
        # Projection config
        if hasattr(parent, '_projection_cfg'):
            context['projection_config'] = parent._projection_cfg
        if hasattr(parent, '_view_cfg'):
            context['view_config'] = parent._view_cfg
        
        return context
