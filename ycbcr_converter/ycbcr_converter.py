"""RGB <-> YCbCr conversion (BT.601, full range / JPEG), from scratch.

Images are float arrays of shape ``(H, W, 3)`` with every channel in
``[0, 1]``.  Y is luma (brightness); Cb and Cr are blue-difference and
red-difference chroma centred on 0.5, so a grey pixel has
``Cb = Cr = 0.5``.  This is the full-range ("JPEG") variant, not the
limited-range studio-swing variant used in broadcast video.
"""

import numpy as np

_RGB_TO_YCBCR = np.array(
    [
        [0.299000, 0.587000, 0.114000],
        [-0.168736, -0.331264, 0.500000],
        [0.500000, -0.418688, -0.081312],
    ]
)
_OFFSET = np.array([0.0, 0.5, 0.5])


def _validate_unit(image, name):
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
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(f"{name} values must lie in [0, 1] (full-range BT.601)")
    return arr


def rgb_to_ycbcr(image):
    """Convert an RGB image in [0, 1] to full-range BT.601 YCbCr in [0, 1]."""
    rgb = _validate_unit(image, "image")
    return np.clip(rgb @ _RGB_TO_YCBCR.T + _OFFSET, 0.0, 1.0)


def ycbcr_to_rgb(ycbcr):
    """Convert full-range BT.601 YCbCr in [0, 1] back to RGB in [0, 1]."""
    arr = _validate_unit(ycbcr, "ycbcr")
    y = arr[..., 0]
    cb = arr[..., 1] - 0.5
    cr = arr[..., 2] - 0.5
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.clip(np.stack([r, g, b], axis=2), 0.0, 1.0)


def luma(image):
    """Return the (H, W) BT.601 luma (brightness) channel of an RGB image."""
    return rgb_to_ycbcr(image)[..., 0]
