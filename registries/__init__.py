"""
Registry initialization - register all modes at startup
"""

from registries import x_modes, y_modes, intensity_modes

# Register all modes
x_modes.register_x_modes()
y_modes.register_y_modes()
intensity_modes.register_intensity_modes()
