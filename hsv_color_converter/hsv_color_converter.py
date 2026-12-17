"""RGB <-> HSV colour-space conversion, from scratch (numpy only).

Images are float arrays of shape ``(H, W, 3)``.  RGB channels lie in
``[0, 1]``.  In HSV, hue is in degrees ``[0, 360]`` and saturation and
value lie in ``[0, 1]``.  Achromatic pixels (greys, black, white) get
hue 0 and saturation 0 by convention.
"""

import numpy as np


def _validate_image(image, name):
    """Return ``image`` as a float64 (H, W, 3) array or raise ValueError."""
    try:
        arr = np.asarray(image, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array of shape (H, W, 3)") from exc
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"{name} must have shape (H, W, 3), got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _validate_rgb(image, name="image"):
    arr = _validate_image(image, name)
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(f"{name} RGB values must lie in [0, 1]")
    return arr


def _validate_hsv(hsv, name="hsv"):
    arr = _validate_image(hsv, name)
    if np.any(arr[..., 0] < 0.0) or np.any(arr[..., 0] > 360.0):
        raise ValueError(f"{name} hue values must lie in [0, 360] degrees")
    if np.any(arr[..., 1:] < 0.0) or np.any(arr[..., 1:] > 1.0):
        raise ValueError(f"{name} saturation and value must lie in [0, 1]")
    return arr


def rgb_to_hsv(image):
    """Convert an RGB image in [0, 1] to HSV (H degrees, S/V in [0, 1])."""
    rgb = _validate_rgb(image)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    vmax = rgb.max(axis=2)
    vmin = rgb.min(axis=2)
    chroma = vmax - vmin

    hue = np.zeros_like(vmax)
    nonzero = chroma > 0.0
    # Which channel is the maximum decides the 60-degree sector.
    r_max = nonzero & (vmax == r)
    g_max = nonzero & (vmax == g) & ~r_max
    b_max = nonzero & ~r_max & ~g_max
    hue[r_max] = (60.0 * ((g[r_max] - b[r_max]) / chroma[r_max])) % 360.0
    hue[g_max] = 60.0 * ((b[g_max] - r[g_max]) / chroma[g_max]) + 120.0
    hue[b_max] = 60.0 * ((r[b_max] - g[b_max]) / chroma[b_max]) + 240.0

    saturation = np.zeros_like(vmax)
    lit = vmax > 0.0
    saturation[lit] = chroma[lit] / vmax[lit]

    return np.stack([hue, saturation, vmax], axis=2)


def hsv_to_rgb(hsv):
    """Convert an HSV image (H degrees, S/V in [0, 1]) back to RGB in [0, 1]."""
    arr = _validate_hsv(hsv)
    h = np.mod(arr[..., 0], 360.0) / 60.0  # sector in [0, 6)
    s, v = arr[..., 1], arr[..., 2]

    c = v * s
    x = c * (1.0 - np.abs(np.mod(h, 2.0) - 1.0))
    m = v - c
    zeros = np.zeros_like(c)

    # Per-sector (R', G', B') before adding m.
    sector = np.floor(h).astype(int) % 6
    table_r = np.stack([c, x, zeros, zeros, x, c])
    table_g = np.stack([x, c, c, x, zeros, zeros])
    table_b = np.stack([zeros, zeros, x, c, c, x])
    idx = (sector, np.arange(h.shape[0])[:, None], np.arange(h.shape[1])[None, :])
    rgb = np.stack([table_r[idx], table_g[idx], table_b[idx]], axis=2) + m[..., None]
    return np.clip(rgb, 0.0, 1.0)


def shift_hue(image, degrees):
    """Return the RGB image with every hue rotated by ``degrees`` (wrapping)."""
    rgb = _validate_rgb(image)
    try:
        shift = float(degrees)
    except (TypeError, ValueError) as exc:
        raise ValueError("degrees must be a finite number") from exc
    if not np.isfinite(shift):
        raise ValueError("degrees must be a finite number")
    hsv = rgb_to_hsv(rgb)
    hsv[..., 0] = np.mod(hsv[..., 0] + shift, 360.0)
    return hsv_to_rgb(hsv)
