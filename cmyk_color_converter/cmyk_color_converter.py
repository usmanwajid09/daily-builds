"""RGB <-> CMYK conversion (subtractive print model), from scratch.

RGB images are float arrays of shape ``(H, W, 3)`` in ``[0, 1]``; CMYK
images are float arrays of shape ``(H, W, 4)`` in ``[0, 1]`` (cyan,
magenta, yellow, key/black ink coverage).

Conversion extracts the key plate first: ``K = 1 - max(R, G, B)``, then
``C = (1 - R - K) / (1 - K)`` (likewise M, Y), with pure black mapping
to ``(0, 0, 0, 1)`` to avoid dividing by zero.  This is the naive
device CMYK transform -- no ICC profile or ink-limiting -- which is
exactly invertible.
"""

import numpy as np


def _validate(image, name, channels):
    try:
        arr = np.asarray(image, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a numeric array of shape (H, W, {channels})"
        ) from exc
    if arr.ndim != 3 or arr.shape[2] != channels:
        raise ValueError(
            f"{name} must have shape (H, W, {channels}), got shape {arr.shape}"
        )
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(f"{name} values must lie in [0, 1]")
    return arr


def rgb_to_cmyk(image):
    """Convert an RGB image (H, W, 3) in [0, 1] to CMYK (H, W, 4) in [0, 1]."""
    rgb = _validate(image, "image", 3)
    key = 1.0 - rgb.max(axis=2)
    denom = 1.0 - key
    cmy = np.zeros_like(rgb)
    not_black = denom > 0.0
    cmy[not_black] = (1.0 - rgb[not_black] - key[not_black, None]) / denom[not_black, None]
    return np.clip(np.concatenate([cmy, key[..., None]], axis=2), 0.0, 1.0)


def cmyk_to_rgb(cmyk):
    """Convert a CMYK image (H, W, 4) in [0, 1] back to RGB (H, W, 3) in [0, 1]."""
    arr = _validate(cmyk, "cmyk", 4)
    cmy, key = arr[..., :3], arr[..., 3:4]
    return np.clip((1.0 - cmy) * (1.0 - key), 0.0, 1.0)


def total_ink_coverage(cmyk):
    """Mean total ink per pixel of a CMYK image, in [0, 4] (4 = 400% ink).

    Printers typically limit total area coverage to ~2.4-3.0, so this is
    the quick check for an over-inked separation.
    """
    arr = _validate(cmyk, "cmyk", 4)
    return float(arr.sum(axis=2).mean())
