"""
Color palette registry for Binary Image Projection Viewer.

All palettes are registry-driven. No implicit defaults – required params
must be provided by the caller; otherwise we fail fast.
"""

from typing import Dict, Callable

import numpy as np

from core.binary_image_projection_engine import COLOR_PALETTES


def _require_params(params: dict, required_keys: list[str], palette_name: str) -> None:
    """Ensure required parameters are present, otherwise fail fast."""
    missing = [k for k in required_keys if k not in params]
    if missing:
        raise ValueError(
            f"Palette '{palette_name}' requires params {required_keys}, "
            f"missing {missing}"
        )


def _hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Vectorized HSV (0-1) to RGB (0-1) conversion.

    h, s, v shapes: (N,)
    Returns: (N, 3)
    """
    h = h * 6.0  # [0, 6)
    i = np.floor(h).astype(int)
    f = h - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))

    r = np.empty_like(h)
    g = np.empty_like(h)
    b = np.empty_like(h)

    i_mod = i % 6

    mask = i_mod == 0
    r[mask], g[mask], b[mask] = v[mask], t[mask], p[mask]

    mask = i_mod == 1
    r[mask], g[mask], b[mask] = q[mask], v[mask], p[mask]

    mask = i_mod == 2
    r[mask], g[mask], b[mask] = p[mask], v[mask], t[mask]

    mask = i_mod == 3
    r[mask], g[mask], b[mask] = p[mask], q[mask], v[mask]

    mask = i_mod == 4
    r[mask], g[mask], b[mask] = t[mask], p[mask], v[mask]

    mask = i_mod == 5
    r[mask], g[mask], b[mask] = v[mask], p[mask], q[mask]

    return np.stack([r, g, b], axis=1)


def rainbow(params: dict) -> np.ndarray:
    """
    Rainbow palette: byte value -> hue on [0, 1), constant saturation/value.

    Required params:
        saturation: float in [0, 1]
        value: float in [0, 1]
    """
    _require_params(params, ["saturation", "value"], "rainbow")

    sat = float(params["saturation"])
    val = float(params["value"])

    if not (0.0 <= sat <= 1.0):
        raise ValueError(f"saturation must be in [0, 1], got {sat}")
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"value must be in [0, 1], got {val}")

    values = np.linspace(0.0, 1.0, 256, endpoint=True, dtype=np.float32)
    h = values  # hue
    s = np.full_like(h, sat)
    v = np.full_like(h, val)

    rgb = _hsv_to_rgb(h, s, v)
    return (rgb * 255.0).astype(np.uint8)


def grayscale(params: dict) -> np.ndarray:
    """
    Grayscale palette: byte value -> (v, v, v).

    Params:
        (none required, params may be empty)
    """
    values = np.arange(256, dtype=np.uint8)
    lut = np.stack([values, values, values], axis=1)
    return lut.astype(np.uint8)


def fire(params: dict) -> np.ndarray:
    """
    Fire/heat palette: dark -> red -> yellow -> white.

    Required params:
        intensity_scale: float >= 0
    """
    _require_params(params, ["intensity_scale"], "fire")
    scale = float(params["intensity_scale"])
    if scale < 0.0:
        raise ValueError(f"intensity_scale must be >= 0, got {scale}")

    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    x = np.clip(x * scale, 0.0, 1.0)

    # Piecewise linear gradient:
    # 0.0 -> black, 0.3 -> dark red, 0.6 -> bright red,
    # 0.8 -> yellow, 1.0 -> white
    r = np.clip((x - 0.1) / 0.2, 0.0, 1.0)  # ramp up red
    g = np.clip((x - 0.5) / 0.3, 0.0, 1.0)  # add green later
    b = np.clip((x - 0.8) / 0.2, 0.0, 1.0)  # add blue at top

    rgb = np.stack([r, g, b], axis=1)
    return (rgb * 255.0).astype(np.uint8)


def viridis(params: dict) -> np.ndarray:
    """
    Approximate Viridis-like palette.

    Params:
        (none required)
    """
    # Control points approximating Viridis
    control_points = np.array(
        [
            [0.267, 0.005, 0.329],
            [0.283, 0.141, 0.458],
            [0.254, 0.265, 0.530],
            [0.207, 0.372, 0.553],
            [0.164, 0.471, 0.558],
            [0.128, 0.567, 0.551],
            [0.135, 0.659, 0.518],
            [0.266, 0.748, 0.440],
            [0.477, 0.821, 0.318],
            [0.741, 0.873, 0.150],
        ],
        dtype=np.float32,
    )

    n_ctrl = control_points.shape[0]
    x_ctrl = np.linspace(0.0, 1.0, n_ctrl, dtype=np.float32)
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)

    # Linear interpolation per channel
    r = np.interp(x, x_ctrl, control_points[:, 0])
    g = np.interp(x, x_ctrl, control_points[:, 1])
    b = np.interp(x, x_ctrl, control_points[:, 2])

    rgb = np.stack([r, g, b], axis=1)
    return (rgb * 255.0).astype(np.uint8)


def register_color_palettes() -> None:
    """Register all color palettes in the global COLOR_PALETTES registry."""
    COLOR_PALETTES["rainbow"] = rainbow
    COLOR_PALETTES["grayscale"] = grayscale
    COLOR_PALETTES["fire"] = fire
    COLOR_PALETTES["viridis"] = viridis

