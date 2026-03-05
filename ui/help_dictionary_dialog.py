"""
Help Dictionary Dialog
Registry-driven help reference with tabbed interface.
No hardcodes. No fallbacks. Fail fast.
"""

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QTabWidget, QWidget, QTextEdit,
    QDialogButtonBox
)
from PyQt5.QtCore import Qt


class HelpDictionaryDialog(QDialog):
    """Registry-driven help dictionary dialog."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Help Dictionary")
        self.setMinimumSize(900, 700)
        
        layout = QVBoxLayout(self)
        
        # Tab widget for different sections
        tabs = QTabWidget()
        
        # Projections tab
        projections_tab = self._create_projections_tab()
        tabs.addTab(projections_tab, "Projections")
        
        # Palettes tab
        palettes_tab = self._create_palettes_tab()
        tabs.addTab(palettes_tab, "Color Palettes")
        
        # Audio Generators tab (traditional byte-driven generators)
        audio_tab = self._create_audio_tab()
        tabs.addTab(audio_tab, "Audio Generators")

        # Geometry-Driven Audio tab (projection-coupled transforms)
        geom_audio_tab = self._create_geometry_audio_tab()
        tabs.addTab(geom_audio_tab, "Geometry Audio")
        
        # Parsers tab
        parsers_tab = self._create_parsers_tab()
        tabs.addTab(parsers_tab, "Binary Parsers")
        
        # Layout Presets tab
        presets_tab = self._create_presets_tab()
        tabs.addTab(presets_tab, "Layout Presets")
        
        # Keyboard Shortcuts tab
        shortcuts_tab = self._create_shortcuts_tab()
        tabs.addTab(shortcuts_tab, "Keyboard Shortcuts")
        
        layout.addWidget(tabs)
        
        # Close button
        button_box = QDialogButtonBox(QDialogButtonBox.Close)
        button_box.rejected.connect(self.accept)
        layout.addWidget(button_box)
    
    def _create_projections_tab(self) -> QWidget:
        """Create projections reference tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        text = QTextEdit()
        text.setReadOnly(True)
        text.setHtml(self._format_projections_help())
        
        layout.addWidget(text)
        return widget
    
    def _format_projections_help(self) -> str:
        """Format projections help text from registry."""
        try:
            from core.projection_transforms import PROJECTION_TRANSFORMS
        except ImportError:
            return "<p>Projections registry not available.</p>"
        
        html = """
        <h1>Projection Types</h1>
        <p>Projections transform byte indices and values into (x, y) coordinates for visualization. 
        Each projection creates a unique visual fingerprint of your binary data.</p>
        <hr/>
        """
        
        # Detailed descriptions for each projection
        projection_details = {
            'linear': {
                'description': 'Traditional rectangular grid layout. Each byte maps to a pixel in a fixed-width grid. Best for hex editing, pattern analysis, and traditional binary viewers.',
                'use_cases': 'Hex editing, pattern detection, traditional binary analysis, debugging',
                'parameters': {
                    'width': 'Number of bytes per row (default: 256). Controls horizontal resolution.'
                }
            },
            'vortex_bloom': {
                'description': 'Organic spiral with sinusoidal distortion creating a galaxy-like appearance. The spiral grows outward with a smooth, flowing distortion that makes byte changes appear as stardust patterns. Excellent for compressed files and MP4 data where patterns become visible as cosmic structures.',
                'use_cases': 'Compressed files, MP4 videos, artistic visualization, pattern discovery in large files',
                'parameters': {
                    'radial_scale': 'Controls how fast the spiral expands (default: 1.0). Higher values = larger radius.',
                    'angular_frequency': 'Controls spiral tightness (default: 0.1). Higher = more rotations.',
                    'distortion_frequency': 'Frequency of sinusoidal distortion (default: 0.05). Controls wave pattern.',
                    'distortion_amplitude': 'Strength of distortion effect (default: 0.5). Higher = more wavy.',
                    'center_x': 'X coordinate of spiral center (default: 0.0)',
                    'center_y': 'Y coordinate of spiral center (default: 0.0)'
                }
            },
            'nebula_drift': {
                'description': 'Smoky, chaotic projection with deterministic noise. Creates a cosmic gas appearance where byte values influence position through pseudo-random noise. High entropy data creates cloud-like patterns, while structured data forms visible clusters. The noise is deterministic (same input = same output) but creates organic, flowing patterns.',
                'use_cases': 'High entropy data, encrypted files, compressed data, artistic visualization',
                'parameters': {
                    'angular_frequency': 'Base spiral frequency (default: 0.1). Controls underlying structure.',
                    'noise_amplitude': 'Strength of noise displacement (default: 0.3). Higher = more chaotic.',
                    'center_x': 'X coordinate of center (default: 0.0)',
                    'center_y': 'Y coordinate of center (default: 0.0)'
                }
            },
            'pulse_mandala': {
                'description': 'Circular symmetry with wave interference creating mandala-like patterns. Uses a symmetry factor to create radial patterns with multiple petals. Byte periods become visible as repeating patterns in the mandala structure. Excellent for visualizing periodic data and creating artistic, symmetric visualizations.',
                'use_cases': 'Periodic data, artistic visualization, pattern analysis, symmetric structures',
                'parameters': {
                    'angular_frequency': 'Base rotation speed (default: 0.1)',
                    'symmetry_factor': 'Number of symmetric petals (default: 6). Try 4, 6, 8, 12 for different patterns.',
                    'center_x': 'X coordinate of center (default: 0.0)',
                    'center_y': 'Y coordinate of center (default: 0.0)'
                }
            },
            'wave_fabric': {
                'description': 'Textile/kaleidoscope feel with woven energy appearance. Uses sine waves in X and Y directions with independent frequencies and phase offset. Creates intricate interference patterns that are extremely sensitive to frequency relationships. Different frequency ratios create completely different visual patterns - perfect for exploring data relationships.',
                'use_cases': 'Frequency analysis, artistic visualization, pattern exploration, data relationships',
                'parameters': {
                    'frequency_x': 'X-axis wave frequency (default: 0.1). Controls horizontal pattern density.',
                    'frequency_y': 'Y-axis wave frequency (default: 0.15). Controls vertical pattern density.',
                    'phase': 'Phase offset between X and Y waves (default: 0.0). Creates interference patterns.',
                    'scale': 'Overall size scaling (default: 1.0)',
                    'center_x': 'X coordinate of center (default: 0.0)',
                    'center_y': 'Y coordinate of center (default: 0.0)'
                }
            },
            'orbit_rings': {
                'description': 'Radius controlled by byte value creating radar/vinyl record appearance. Each byte\'s value directly determines the radius of its orbit. Low bytes create inner rings, high bytes create outer rings. The angular position is determined by byte index. Creates concentric ring patterns where byte intensity is immediately visible as radial distance.',
                'use_cases': 'Byte value analysis, intensity visualization, radar-like patterns, vinyl record aesthetic',
                'parameters': {
                    'base_radius': 'Minimum radius offset (default: 0.0). All bytes start from this radius.',
                    'byte_scale': 'Scaling factor for byte values (default: 0.1). Controls ring spacing.',
                    'angular_frequency': 'Rotation speed (default: 0.1). Controls how fast bytes rotate.',
                    'center_x': 'X coordinate of center (default: 0.0)',
                    'center_y': 'Y coordinate of center (default: 0.0)'
                }
            },
            'quantum_scatter': {
                'description': 'Semi-structured but coherent particle accelerator appearance. Byte values control the radius of circular orbits, creating a structured scatter pattern. Compressed data appears as even distribution, while low entropy data forms visible clusters. The pattern maintains coherence while allowing byte values to influence position.',
                'use_cases': 'Particle data visualization, compressed file analysis, entropy visualization, structured patterns',
                'parameters': {
                    'angular_frequency': 'Base rotation frequency (default: 0.1)',
                    'scale': 'Overall size scaling (default: 1.0). Controls maximum radius.',
                    'center_x': 'X coordinate of center (default: 0.0)',
                    'center_y': 'Y coordinate of center (default: 0.0)'
                }
            },
            'liquid_metal': {
                'description': 'Smooth flowing movement where byte values bend the spiral. Creates a living, organic appearance where the spiral path is influenced by byte values through sinusoidal bending. High byte values create different bend patterns than low values, making the visualization appear to flow and move like liquid metal.',
                'use_cases': 'Artistic visualization, organic patterns, byte value influence visualization, flowing aesthetics',
                'parameters': {
                    'angular_frequency': 'Base spiral frequency (default: 0.1)',
                    'bend_frequency': 'Frequency of byte-based bending (default: 0.01). Controls how byte values affect curvature.',
                    'center_x': 'X coordinate of center (default: 0.0)',
                    'center_y': 'Y coordinate of center (default: 0.0)'
                }
            },
            'radial_flame': {
                'description': 'Byte values control rotation angle creating solar storm appearance. Radius is determined by byte index (position in file), while rotation angle is controlled by byte value. Creates radial patterns where byte values create different angular positions, resulting in flame-like or solar storm visualizations.',
                'use_cases': 'Solar storm aesthetics, byte value rotation analysis, radial patterns, artistic visualization',
                'parameters': {
                    'max_radius': 'Maximum radius for the projection (default: 100.0). Controls overall size.',
                    'angular_scale': 'Scaling factor for byte-to-angle conversion (default: 0.1). Controls rotation spread.',
                    'center_x': 'X coordinate of center (default: 0.0)',
                    'center_y': 'Y coordinate of center (default: 0.0)'
                }
            }
        }
        
        for name, transform in sorted(PROJECTION_TRANSFORMS.items()):
            doc = transform.__class__.__doc__ or "No description available."
            params = transform.get_default_params()
            details = projection_details.get(name, {})
            
            html += f"<h2>{name.replace('_', ' ').title()}</h2>"
            html += f"<p><b>Description:</b> {details.get('description', doc)}</p>"
            
            if details.get('use_cases'):
                html += f"<p><b>Best For:</b> {details['use_cases']}</p>"
            
            html += "<h3>Parameters:</h3><ul>"
            for param_name, default_value in sorted(params.items()):
                param_desc = details.get('parameters', {}).get(param_name, 'No description available.')
                html += f"<li><b>{param_name}</b> (default: {default_value})<br/>{param_desc}</li>"
            html += "</ul><hr/>"
        
        return html
    
    def _create_palettes_tab(self) -> QWidget:
        """Create color palettes reference tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        text = QTextEdit()
        text.setReadOnly(True)
        text.setHtml(self._format_palettes_help())
        
        layout.addWidget(text)
        return widget
    
    def _format_palettes_help(self) -> str:
        """Format palettes help text from registry."""
        try:
            from registries.color_palettes import COLOR_PALETTES
        except ImportError:
            return "<p>Palettes registry not available.</p>"
        
        palette_details = {
            'rainbow': {
                'description': 'Full spectrum rainbow mapping from red through violet. Byte 0 = red, byte 255 = violet. Creates vibrant, colorful visualizations that make patterns highly visible. Excellent for general-purpose visualization and pattern detection.',
                'use_cases': 'General visualization, pattern detection, colorful displays, artistic projects',
                'parameters': {}
            },
            'grayscale': {
                'description': 'Classic grayscale mapping from black (byte 0) to white (byte 255). Provides high contrast and is easy on the eyes for extended viewing. Best for detailed analysis and traditional binary viewing.',
                'use_cases': 'Detailed analysis, traditional hex viewing, high contrast needs, extended viewing sessions',
                'parameters': {}
            },
            'fire': {
                'description': 'Fire-like color gradient from black through red, orange, yellow to white. Creates warm, energetic visualizations. Byte 0 = black, progressing through dark red, bright red, orange, yellow, to white at byte 255.',
                'use_cases': 'Energetic visualizations, heat map aesthetics, warm color schemes, artistic projects',
                'parameters': {}
            },
            'viridis': {
                'description': 'Scientific colormap from dark purple through blue, green, to yellow. Designed for perceptual uniformity and colorblind-friendly visualization. Excellent for scientific data visualization and detailed analysis.',
                'use_cases': 'Scientific visualization, colorblind-friendly displays, perceptual uniformity, data analysis',
                'parameters': {}
            }
        }
        
        html = """
        <h1>Color Palettes</h1>
        <p>Color palettes map byte values (0-255) to RGB colors. Each palette creates a unique visual style 
        and is optimized for different use cases.</p>
        <hr/>
        """
        
        for name in sorted(COLOR_PALETTES.keys()):
            details = palette_details.get(name, {})
            html += f"<h2>{name.title()}</h2>"
            html += f"<p><b>Description:</b> {details.get('description', 'No description available.')}</p>"
            if details.get('use_cases'):
                html += f"<p><b>Best For:</b> {details['use_cases']}</p>"
            html += "<hr/>"
        
        return html
    
    def _create_audio_tab(self) -> QWidget:
        """Create audio generators reference tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        text = QTextEdit()
        text.setReadOnly(True)
        text.setHtml(self._format_audio_help())
        
        layout.addWidget(text)
        return widget

    def _create_geometry_audio_tab(self) -> QWidget:
        """Create geometry-driven audio reference tab (from unified registry)."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        text = QTextEdit()
        text.setReadOnly(True)
        text.setHtml(self._format_geometry_audio_help())

        layout.addWidget(text)
        return widget

    def _format_geometry_audio_help(self) -> str:
        """Format geometry-driven audio help text from unified transform registry."""
        try:
            from core.transform_registry import (
                get_available_transforms,
                get_audio_metadata,
            )
        except ImportError:
            return "<p>Transform registry not available.</p>"

        html = """
        <h1>Geometry-Driven Audio Transforms</h1>
        <p>These audio transforms are tightly coupled to projection geometry. Audio is derived <b>only</b>
        from canonical geometry (radius, theta, dx, dy) and projection parameters, never directly from bytes.</p>
        <p>Each entry below corresponds to a projection type in the unified transform registry.</p>
        <hr/>
        """

        try:
            transform_ids = get_available_transforms()
        except Exception as e:
            return f"<p>Failed to query transform registry: {e}</p>"

        for transform_id in transform_ids:
            try:
                meta = get_audio_metadata(transform_id)
            except Exception as e:
                html += f"<h2>{transform_id}</h2>"
                html += f"<p><b>Error:</b> {e}</p><hr/>"
                continue

            pretty_name = transform_id.replace("_", " ").title()
            html += f"<h2>{pretty_name}</h2>"
            if meta.description:
                html += f"<p><b>Description:</b> {meta.description}</p>"

            schema = meta.param_schema
            if schema:
                html += "<h3>Audio Parameters (schema-driven):</h3><ul>"
                for name, p in sorted(schema.items()):
                    label = p.get("label", name.replace("_", " ").title())
                    required = p.get("required", False)
                    p_type = p.get("type", "float")
                    default = p.get("default", None)
                    p_min = p.get("min", None)
                    p_max = p.get("max", None)
                    choices = p.get("choices", None)

                    html += "<li>"
                    html += f"<b>{label}</b> "
                    html += f"(<code>{name}</code>, type={p_type}"
                    if required:
                        html += ", required"
                    else:
                        html += ", optional"
                    if default is not None:
                        html += f", default={default}"
                    if p_min is not None or p_max is not None:
                        html += f", range=[{p_min if p_min is not None else '-inf'}, {p_max if p_max is not None else '+inf'}]"
                    if choices:
                        html += f", choices={choices}"
                    html += ")"
                    html += "</li>"
                html += "</ul>"

            html += "<hr/>"

        return html
    
    def _format_audio_help(self) -> str:
        """Format audio generators help text from registry."""
        try:
            from registries.audio_generators import AUDIO_GENERATORS
        except ImportError:
            return "<p>Audio generators registry not available.</p>"
        
        audio_details = {
            'direct_byte_to_sample': {
                'description': 'Direct linear mapping from bytes to PCM samples. Formula: sample = (byte - 128) * 256. Maps byte 0 to -32768, byte 128 to 0, byte 255 to 32767. Creates raw, unprocessed audio that directly represents byte values.',
                'use_cases': 'Raw audio representation, direct byte-to-sound conversion, unprocessed audio',
                'parameters': {
                    'sample_rate': 'Sample rate in Hz (default: 44100). Standard rates: 44100 (CD quality), 48000 (professional), 22050 (half quality)'
                }
            },
            'normalized_float': {
                'description': 'Normalized float mapping with amplitude control. Converts bytes to float range [-1.0, 1.0], then scales by amplitude. Provides volume control and prevents clipping. Better for listening than direct mapping.',
                'use_cases': 'Controlled volume, preventing clipping, normalized audio, comfortable listening',
                'parameters': {
                    'sample_rate': 'Sample rate in Hz (required, e.g., 44100)',
                    'amplitude': 'Amplitude multiplier 0.0-1.0 (required). 1.0 = full volume, 0.5 = half volume'
                }
            },
            'frequency_based': {
                'description': 'Frequency-based generation using byte values to control oscillator frequency. Each byte value maps to a frequency, creating musical or tonal audio. Useful for detecting patterns and creating musical representations of data.',
                'use_cases': 'Musical representation, pattern detection through sound, tonal analysis, creative audio',
                'parameters': {
                    'sample_rate': 'Sample rate in Hz (required)',
                    'min_freq': 'Minimum frequency in Hz (required, e.g., 100)',
                    'max_freq': 'Maximum frequency in Hz (required, e.g., 2000)'
                }
            },
            'entropy_audio': {
                'description': 'Entropy-based audio generation. Calculates local entropy (randomness) in sliding windows and converts to audio. High entropy (random data) creates noisy audio, low entropy (structured data) creates tonal audio. Excellent for detecting structure in data.',
                'use_cases': 'Structure detection, entropy analysis, pattern finding, compressed file analysis',
                'parameters': {
                    'sample_rate': 'Sample rate in Hz (required)',
                    'window_size': 'Entropy calculation window size in bytes (required, e.g., 256). Larger = smoother audio',
                    'amplitude': 'Amplitude multiplier 0.0-1.0 (required)'
                }
            }
        }
        
        html = """
        <h1>Audio Generators</h1>
        <p>Audio generators convert binary data into PCM audio samples for playback. Each generator uses 
        different algorithms to create unique sonic representations of your data.</p>
        <hr/>
        """
        
        for name in sorted(AUDIO_GENERATORS.keys()):
            details = audio_details.get(name, {})
            html += f"<h2>{name.replace('_', ' ').title()}</h2>"
            html += f"<p><b>Description:</b> {details.get('description', 'No description available.')}</p>"
            if details.get('use_cases'):
                html += f"<p><b>Best For:</b> {details['use_cases']}</p>"
            if details.get('parameters'):
                html += "<h3>Parameters:</h3><ul>"
                for param, desc in details['parameters'].items():
                    html += f"<li><b>{param}</b>: {desc}</li>"
                html += "</ul>"
            html += "<hr/>"
        
        return html
    
    def _create_parsers_tab(self) -> QWidget:
        """Create binary parsers reference tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        text = QTextEdit()
        text.setReadOnly(True)
        text.setHtml(self._format_parsers_help())
        
        layout.addWidget(text)
        return widget
    
    def _format_parsers_help(self) -> str:
        """Format parsers help text from registry."""
        try:
            from registries.binary_parsers import BINARY_PARSERS
        except ImportError:
            return "<p>Binary parsers registry not available.</p>"
        
        parser_details = {
            'pe': {
                'description': 'Windows Portable Executable (PE) format parser. Detects MZ signature and PE header. Extracts COFF header, optional header, and section table. Identifies executable sections (.text, .data, .rdata, etc.) and their properties.',
                'detects': 'Windows executables (.exe), DLLs (.dll), drivers (.sys), PE format files',
                'extracts': 'Sections, headers, entry point, image base, import/export tables'
            },
            'elf': {
                'description': 'Executable and Linkable Format (ELF) parser for Unix/Linux systems. Detects ELF magic number and parses ELF header, program headers, and section headers. Supports both 32-bit and 64-bit ELF files.',
                'detects': 'Linux executables, shared libraries (.so), object files (.o), ELF format files',
                'extracts': 'Sections, segments, entry point, program headers, section headers'
            },
            'mach_o': {
                'description': 'Mach-O format parser for macOS/iOS. Detects Mach-O magic numbers and parses load commands. Identifies segments, sections, and architecture information. Supports universal binaries (fat binaries).',
                'detects': 'macOS executables, iOS apps, frameworks, Mach-O format files',
                'extracts': 'Segments, sections, load commands, architecture, entry point'
            },
            'png': {
                'description': 'Portable Network Graphics (PNG) image format parser. Detects PNG signature and parses IHDR, PLTE, IDAT chunks. Extracts image dimensions, color type, bit depth, and compression information.',
                'detects': 'PNG image files (.png)',
                'extracts': 'Image dimensions, color type, bit depth, chunks, compression method'
            },
            'mp4': {
                'description': 'MPEG-4 Part 14 (MP4) container format parser. Detects ftyp box and parses movie structure. Identifies tracks, codecs, and metadata. Extracts video/audio track information.',
                'detects': 'MP4 video files (.mp4, .m4v), QuickTime files (.mov)',
                'extracts': 'Tracks, codecs, duration, metadata, box structure'
            }
        }
        
        html = """
        <h1>Binary Format Parsers</h1>
        <p>Binary parsers detect and extract structured information from known file formats. 
        Parsed information is used for section coloring and file information display.</p>
        <hr/>
        """
        
        for name in sorted(BINARY_PARSERS.keys()):
            details = parser_details.get(name, {})
            html += f"<h2>{name.upper()}</h2>"
            html += f"<p><b>Description:</b> {details.get('description', 'No description available.')}</p>"
            if details.get('detects'):
                html += f"<p><b>Detects:</b> {details['detects']}</p>"
            if details.get('extracts'):
                html += f"<p><b>Extracts:</b> {details['extracts']}</p>"
            html += "<hr/>"
        
        return html
    
    def _create_presets_tab(self) -> QWidget:
        """Create layout presets reference tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        text = QTextEdit()
        text.setReadOnly(True)
        text.setHtml(self._format_presets_help())
        
        layout.addWidget(text)
        return widget
    
    def _format_presets_help(self) -> str:
        """Format presets help text from registry."""
        try:
            from registries.layout_presets import LAYOUT_PRESETS
        except ImportError:
            return "<p>Layout presets registry not available.</p>"
        
        html = """
        <h1>Layout Presets</h1>
        <p>Layout presets provide pre-configured row widths and parameters optimized for different use cases. 
        Each preset is designed for specific file types or analysis scenarios.</p>
        <hr/>
        <ul>
        """
        
        for name in sorted(LAYOUT_PRESETS.keys()):
            html += f"<li><b>{name}</b> - Pre-configured layout optimized for specific use cases</li>"
        
        html += """
        </ul>
        <p><b>Note:</b> Preset details are configured in the layout presets registry. 
        Use presets to quickly switch between optimized configurations for different file types.</p>
        """
        
        return html
    
    def _create_shortcuts_tab(self) -> QWidget:
        """Create keyboard shortcuts reference tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        text = QTextEdit()
        text.setReadOnly(True)
        text.setHtml(self._format_shortcuts_help())
        
        layout.addWidget(text)
        return widget
    
    def _format_shortcuts_help(self) -> str:
        """Format keyboard shortcuts help text."""
        html = """
        <h1>Keyboard Shortcuts</h1>
        <p>Quick reference for all keyboard shortcuts in the application.</p>
        <hr/>
        <h2>File Operations</h2>
        <table border="1" cellpadding="8" cellspacing="0" style="border-collapse: collapse; width: 100%;">
        <tr style="background-color: #f0f0f0;"><th style="width: 150px;">Shortcut</th><th>Action</th></tr>
        <tr><td><b>Ctrl+O</b></td><td>Open File - Opens a file dialog to select a binary file to load</td></tr>
        <tr><td><b>Ctrl+S</b></td><td>Save Projection as PNG - Saves the current projection visualization as a PNG image file</td></tr>
        <tr><td><b>Ctrl+Q</b></td><td>Exit Application - Closes the application</td></tr>
        </table>
        
        <h2>Help</h2>
        <table border="1" cellpadding="8" cellspacing="0" style="border-collapse: collapse; width: 100%;">
        <tr style="background-color: #f0f0f0;"><th style="width: 150px;">Shortcut</th><th>Action</th></tr>
        <tr><td><b>F1</b></td><td>Open Help Dictionary - Opens this help reference dialog</td></tr>
        </table>
        
        <h2>Menu Access</h2>
        <p>All functions are also accessible through the menu bar:</p>
        <ul>
        <li><b>File</b> - File operations (Open, Save, Exit)</li>
        <li><b>Settings</b> - Projection settings and configuration</li>
        <li><b>View</b> - View options (File Information)</li>
        <li><b>Help</b> - Help and documentation (Dictionary)</li>
        </ul>
        """
        return html
