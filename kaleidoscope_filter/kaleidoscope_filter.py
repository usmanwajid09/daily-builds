"""Kaleidoscope (mirror-sector) image filter, numpy only.

Every output pixel is mapped to polar coordinates around the image
centre, its angle is folded into one mirror sector of
``360 / segments`` degrees (reflecting alternate sectors, like the
mirrors in a real kaleidoscope), and the source pixel at that folded
angle and the same radius is copied over (nearest neighbour).  The
result has ``segments``-fold rotational symmetry built from a single
wedge of the original image.

Input is HxW grayscale or HxWx3 RGB, float in [0, 1] or uint8 in
[0, 255].  Shape and kind are preserved: grayscale stays grayscale,
uint8 in gives uint8 out, float in gives float out.
"""

import math

import numpy as np

__all__ = ["apply_kaleidoscope", "fold_angles", "make_test_image"]

MAX_SEGMENTS = 64


def _validate_image(image):
    """Return ``(float array in [0, 1], was_uint8)`` or raise ValueError."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        pass
    elif arr.ndim == 3 and arr.shape[2] == 3:
        pass
    else:
        raise ValueError(
            f"expected an HxW grayscale or HxWx3 RGB image, "
            f"got shape {arr.shape}")
    if arr.size == 0 or min(arr.shape[:2]) < 2:
        raise ValueError(f"image must be at least 2x2, got shape {arr.shape}")
    if arr.dtype == np.uint8:
        return arr.astype(np.float64) / 255.0, True
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(
            f"image dtype must be uint8 or float, got {arr.dtype}")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("image contains NaN or infinite values")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(
            f"float image values must lie in [0, 1], "
            f"got range [{arr.min()}, {arr.max()}]")
    return arr, False


def fold_angles(theta, segments):
    """Fold angles (radians, any range) into one mirror sector.

    The returned angles lie in ``[0, 2*pi/segments]``; angles in odd
    sectors are reflected so neighbouring sectors mirror each other.
    """
    if isinstance(segments, bool) or not isinstance(segments, int):
        raise ValueError(f"segments must be an int, got {segments!r}")
    if not 2 <= segments <= MAX_SEGMENTS:
        raise ValueError(
            f"segments must be between 2 and {MAX_SEGMENTS}, got {segments}")
    sector = 2.0 * math.pi / segments
    folded = np.mod(np.asarray(theta, dtype=np.float64), 2.0 * sector)
    return np.where(folded > sector, 2.0 * sector - folded, folded)


def apply_kaleidoscope(image, segments=8, rotation_degrees=0.0, center=None):
    """Return the kaleidoscope version of ``image``.

    ``segments`` is the number of mirror sectors (2-64).
    ``rotation_degrees`` rotates which wedge of the source is sampled.
    ``center`` is an optional ``(row, col)`` centre in pixel coordinates;
    it defaults to the image centre and must lie inside the image.
    """
    arr, was_uint8 = _validate_image(image)
    if isinstance(rotation_degrees, bool) or not isinstance(
            rotation_degrees, (int, float)) \
            or not math.isfinite(rotation_degrees):
        raise ValueError(
            f"rotation_degrees must be a finite number, "
            f"got {rotation_degrees!r}")
    height, width = arr.shape[:2]
    if center is None:
        cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    else:
        if not isinstance(center, (list, tuple)) or len(center) != 2:
            raise ValueError(f"center must be a (row, col) pair, got {center!r}")
        cy, cx = center
        for name, value, limit in (("row", cy, height), ("col", cx, width)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or not 0 <= value < limit:
                raise ValueError(
                    f"center {name} must lie in [0, {limit}), got {value!r}")
        cy, cx = float(cy), float(cx)

    rows, cols = np.mgrid[0:height, 0:width]
    dy = rows - cy
    dx = cols - cx
    radius = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx) - math.radians(rotation_degrees)
    folded = fold_angles(theta, segments)  # also validates segments

    src_row = np.clip(np.rint(cy + radius * np.sin(folded)).astype(int),
                      0, height - 1)
    src_col = np.clip(np.rint(cx + radius * np.cos(folded)).astype(int),
                      0, width - 1)
    out = arr[src_row, src_col]
    if was_uint8:
        return np.rint(out * 255.0).astype(np.uint8)
    return out


def make_test_image(size=65):
    """Colourful asymmetric test pattern (float RGB in [0, 1])."""
    if isinstance(size, bool) or not isinstance(size, int) or size < 8:
        raise ValueError(f"size must be an int >= 8, got {size!r}")
    rows, cols = np.mgrid[0:size, 0:size].astype(np.float64)
    img = np.stack([cols / (size - 1), rows / (size - 1),
                    ((rows + cols) % 16) / 15.0], axis=2)
    img[size // 8:size // 4, size // 8:size // 4] = (1.0, 0.0, 0.0)
    return img
