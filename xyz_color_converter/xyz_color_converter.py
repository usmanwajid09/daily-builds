"""sRGB <-> CIE XYZ conversion (D65 white point), from scratch.

Images are float arrays of shape ``(H, W, 3)``.  sRGB channels lie in
``[0, 1]``.  XYZ values are on the usual scale where the D65 white
point is approximately ``(0.95047, 1.0, 1.08883)``.

The conversion linearises sRGB with the sRGB electro-optical transfer
function (gamma expansion), then applies the sRGB/D65 RGB->XYZ matrix;
the inverse applies the inverse matrix and gamma-compresses, clipping
out-of-gamut results back into ``[0, 1]``.
"""

import numpy as np

D65_WHITE = np.array([0.95047, 1.00000, 1.08883])

_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
_XYZ_TO_RGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ]
)


def _validate_image(image, name):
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


def _validate_unit(image, name):
    arr = _validate_image(image, name)
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(f"{name} values must lie in [0, 1]")
    return arr


def srgb_to_linear(image):
    """Gamma-expand sRGB in [0, 1] to linear-light RGB in [0, 1]."""
    srgb = _validate_unit(image, "image")
    return np.where(
        srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4
    )


def _linear_to_srgb_unclipped(linear):
    # Sign-preserving so out-of-gamut negatives survive until clipping.
    return np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.sign(linear) * np.abs(linear) ** (1.0 / 2.4) - 0.055,
    )


def linear_to_srgb(image):
    """Gamma-compress linear-light RGB in [0, 1] to sRGB in [0, 1]."""
    linear = _validate_unit(image, "image")
    return np.clip(_linear_to_srgb_unclipped(linear), 0.0, 1.0)


def srgb_to_xyz(image):
    """Convert an sRGB image in [0, 1] to CIE XYZ (D65, Y of white = 1)."""
    linear = srgb_to_linear(image)
    return linear @ _RGB_TO_XYZ.T


def xyz_to_srgb(xyz):
    """Convert CIE XYZ (D65) back to sRGB in [0, 1], clipping out-of-gamut."""
    arr = _validate_image(xyz, "xyz")
    if np.any(arr < 0.0):
        raise ValueError("xyz values must be non-negative")
    if np.any(arr > 2.0):
        raise ValueError("xyz values must not exceed 2.0 (D65 white is ~1.09 max)")
    linear = arr @ _XYZ_TO_RGB.T
    return np.clip(_linear_to_srgb_unclipped(linear), 0.0, 1.0)
