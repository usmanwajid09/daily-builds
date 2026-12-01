"""Intensity transforms for grayscale images (numpy only).

Implements the classic point operations from digital image
processing, all on 8-bit grayscale images:

- logarithmic transform: brightens dark regions, compresses the
  bright end (``s = c * log(1 + r)``);
- power-law (gamma) transform: ``s = c * (r / 255) ** gamma * 255``;
- piecewise-linear contrast stretch: maps a chosen input range
  ``[r1, r2]`` onto a chosen output range ``[s1, s2]``;
- bit-plane slicing: extracts a single bit plane (0-7) of the image.

Only numpy is used; there is no OpenCV dependency.
"""

import numpy as np

__all__ = [
    "log_transform",
    "gamma_transform",
    "contrast_stretch",
    "bit_plane",
    "bit_planes",
    "to_uint8",
]


def _as_float_image(image):
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"image must be a 2-D array, got shape {image.shape}")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if not np.isfinite(image).all():
        raise ValueError("image must contain only finite values")
    return image


def to_uint8(image):
    """Clip a float image to [0, 255] and convert to uint8."""
    image = _as_float_image(image)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def log_transform(image, c=None):
    """Log transform ``s = c * log(1 + r)``.

    With the default ``c = 255 / log(256)`` the output spans the full
    [0, 255] range.  Dark values are stretched apart, bright values
    are compressed together.
    """
    image = _as_float_image(image)
    if (image < 0).any() or (image > 255).any():
        raise ValueError("log_transform expects pixel values in [0, 255]")
    if c is None:
        c = 255.0 / np.log(256.0)
    if c <= 0:
        raise ValueError(f"c must be positive, got {c}")
    return c * np.log1p(image)


def gamma_transform(image, gamma, c=1.0):
    """Power-law (gamma) transform ``s = c * 255 * (r / 255) ** gamma``.

    ``gamma < 1`` brightens the image, ``gamma > 1`` darkens it,
    ``gamma == 1`` is the identity.
    """
    image = _as_float_image(image)
    if (image < 0).any() or (image > 255).any():
        raise ValueError("gamma_transform expects pixel values in [0, 255]")
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    if c <= 0:
        raise ValueError(f"c must be positive, got {c}")
    return c * 255.0 * np.power(image / 255.0, gamma)


def contrast_stretch(image, r1, r2, s1=0.0, s2=255.0):
    """Piecewise-linear contrast stretch.

    Input values in ``[0, r1]`` map linearly onto ``[0, s1]``,
    ``[r1, r2]`` onto ``[s1, s2]`` and ``[r2, 255]`` onto
    ``[s2, 255]``.  Requires ``0 <= r1 < r2 <= 255`` and
    ``0 <= s1 < s2 <= 255``.
    """
    image = _as_float_image(image)
    if (image < 0).any() or (image > 255).any():
        raise ValueError(
            "contrast_stretch expects pixel values in [0, 255]")
    if not (0 <= r1 < r2 <= 255):
        raise ValueError(
            f"require 0 <= r1 < r2 <= 255, got r1={r1}, r2={r2}")
    if not (0 <= s1 < s2 <= 255):
        raise ValueError(
            f"require 0 <= s1 < s2 <= 255, got s1={s1}, s2={s2}")
    out = np.empty_like(image)
    low = image <= r1
    mid = (image > r1) & (image <= r2)
    high = image > r2
    out[low] = (s1 / r1) * image[low] if r1 > 0 else 0.0
    out[mid] = s1 + (s2 - s1) * (image[mid] - r1) / (r2 - r1)
    out[high] = s2 + (255.0 - s2) * (image[high] - r2) / (255.0 - r2) \
        if r2 < 255 else s2
    return out


def bit_plane(image, k):
    """Extract bit plane ``k`` (0 = least significant) as a 0/255 image.

    Returns a uint8 image that is 255 wherever bit ``k`` of the input
    pixel is set, 0 elsewhere.
    """
    if not isinstance(k, (int, np.integer)):
        raise ValueError(f"bit index k must be an integer, got {k!r}")
    if k < 0 or k > 7:
        raise ValueError(f"bit index k must be in 0..7, got {k}")
    pixels = to_uint8(image)
    return np.where((pixels >> k) & 1, 255, 0).astype(np.uint8)


def bit_planes(image):
    """Return all eight bit planes as a list, plane 0 first."""
    return [bit_plane(image, k) for k in range(8)]
