"""Surface blur: edge-preserving smoothing (numpy only).

Images are float arrays in ``[0, 1]``: grayscale ``(H, W)`` or RGB
``(H, W, 3)``.

Surface blur (as in Photoshop) averages each pixel with its neighbours
inside a ``radius``, but a neighbour only contributes in proportion to
how *similar* its value is: the range weight falls linearly from 1 at
zero difference to 0 at ``threshold``.  Neighbours across a strong edge
(difference >= ``threshold``) contribute nothing, so flat "surfaces"
are smoothed while edges stay put -- skin retouching without the
plastic look of a plain blur.

Weights are the product of a spatial Gaussian (sigma = radius / 2) and
the linear range weight; for RGB the value difference is the RMS
difference across channels.
"""

import numpy as np


def _validate_image(image, name="image"):
    """Return ``image`` as a float64 array, or raise ``ValueError``."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"{name} must be 2-D grayscale (H, W) or 3-D RGB (H, W, 3), "
            f"got shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] != 3:
        raise ValueError(
            f"{name} with 3 dimensions must have 3 channels, "
            f"got shape {arr.shape}")
    if arr.size == 0 or 0 in arr.shape:
        raise ValueError(f"{name} must not be empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(
            f"{name} values must lie in [0, 1], got range "
            f"[{arr.min():.4g}, {arr.max():.4g}]")
    return arr


def _validate_radius(radius):
    if isinstance(radius, bool) or not isinstance(radius, (int, np.integer)):
        raise ValueError(f"radius must be an integer, got {radius!r}")
    if radius < 1:
        raise ValueError(f"radius must be at least 1, got {radius}")
    return int(radius)


def _validate_threshold(threshold):
    if isinstance(threshold, bool) or not np.isscalar(threshold):
        raise ValueError(f"threshold must be a number, got {threshold!r}")
    threshold = float(threshold)
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError(
            f"threshold must be positive and finite, got {threshold}")
    if threshold > 1.0:
        raise ValueError(
            f"threshold is in [0, 1] image units and must be at most 1, "
            f"got {threshold}")
    return threshold


def range_weight(difference, threshold=0.1):
    """Linear range weight: 1 at difference 0, 0 at/above ``threshold``."""
    threshold = _validate_threshold(threshold)
    diff = np.asarray(difference, dtype=np.float64)
    if not np.all(np.isfinite(diff)):
        raise ValueError("difference must contain only finite values")
    return np.maximum(0.0, 1.0 - np.abs(diff) / threshold)


def spatial_kernel(radius):
    """``(2*radius+1)`` square Gaussian spatial weights (sigma=radius/2)."""
    radius = _validate_radius(radius)
    sigma = radius / 2.0
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return np.exp(-(x ** 2 + y ** 2) / (2.0 * sigma ** 2))


def surface_blur(image, radius=3, threshold=0.1):
    """Apply surface blur to a ``[0, 1]`` grayscale/RGB image.

    ``radius`` is the neighbourhood half-width in pixels and
    ``threshold`` (in ``[0, 1]`` value units) is the difference at which
    a neighbour stops contributing entirely.  A small threshold preserves
    even faint edges but smooths less; a large threshold approaches a
    plain Gaussian blur.  Returns a new float64 array of the same shape
    in ``[0, 1]``; the input is not modified.  Borders use edge
    replication.
    """
    arr = _validate_image(image)
    radius = _validate_radius(radius)
    threshold = _validate_threshold(threshold)
    grayscale = arr.ndim == 2
    work = arr[:, :, None] if grayscale else arr
    height, width, _ = work.shape
    padded = np.pad(work, ((radius, radius), (radius, radius), (0, 0)),
                    mode="edge")
    kernel = spatial_kernel(radius)
    weighted_sum = np.zeros_like(work)
    weight_total = np.zeros((height, width))
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            neighbour = padded[dy:dy + height, dx:dx + width, :]
            diff = np.sqrt(np.mean((neighbour - work) ** 2, axis=2))
            weight = kernel[dy, dx] * range_weight(diff, threshold)
            weighted_sum += weight[:, :, None] * neighbour
            weight_total += weight
    # The centre pixel always has weight 1, so weight_total >= 1.
    out = weighted_sum / weight_total[:, :, None]
    out = np.clip(out, 0.0, 1.0)
    return out[:, :, 0] if grayscale else out


def edge_contrast(image, column):
    """Mean value just right of ``column`` minus just left of it.

    A quick check of how much of a vertical step edge survived a blur.
    """
    arr = _validate_image(image)
    if isinstance(column, bool) or not isinstance(column, (int, np.integer)):
        raise ValueError(f"column must be an integer, got {column!r}")
    if not 0 <= column < arr.shape[1] - 1:
        raise ValueError(
            f"column must be in [0, {arr.shape[1] - 2}], got {column}")
    left = arr[:, column].mean()
    right = arr[:, column + 1].mean()
    return float(right - left)
