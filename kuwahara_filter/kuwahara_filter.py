"""Kuwahara edge-preserving painterly filter (numpy only).

Images are float arrays in ``[0, 1]``: grayscale ``(H, W)`` or RGB
``(H, W, 3)``.  For every pixel the ``(2 * radius + 1)`` square window
around it is split into four overlapping quadrants, each of size
``(radius + 1) x (radius + 1)`` and each containing the centre pixel.
The output is the mean of the quadrant with the *lowest variance*.

Flat regions are therefore averaged (noise disappears), while near an
edge the winning quadrant lies entirely on one side of the edge, so
edges stay sharp and the result looks like flat brush strokes -- the
classic painterly effect of the Kuwahara (1976) filter.

Quadrant sums come from integral images, so the cost is independent of
the radius.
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


def _integral_image(channel):
    """Zero-padded summed-area table of a 2-D array."""
    integral = np.zeros((channel.shape[0] + 1, channel.shape[1] + 1))
    integral[1:, 1:] = np.cumsum(np.cumsum(channel, axis=0), axis=1)
    return integral


def _box_sums(integral, top, left, size, height, width):
    """Sums of ``size x size`` boxes starting at (top + i, left + j)."""
    return (integral[top + size:top + size + height,
                     left + size:left + size + width]
            - integral[top:top + height, left + size:left + size + width]
            - integral[top + size:top + size + height, left:left + width]
            + integral[top:top + height, left:left + width])


def quadrant_means_and_variances(image, radius=2):
    """Mean and variance of the four quadrants around every pixel.

    Returns ``(means, variances)`` where ``variances`` has shape
    ``(4, H, W)`` (summed over channels for RGB) and ``means`` has
    shape ``(4, H, W)`` for grayscale or ``(4, H, W, 3)`` for RGB.
    Quadrant order: top-left, top-right, bottom-left, bottom-right.
    Borders use edge replication.
    """
    arr = _validate_image(image)
    radius = _validate_radius(radius)
    grayscale = arr.ndim == 2
    work = arr[:, :, None] if grayscale else arr
    height, width, channels = work.shape
    size = radius + 1
    padded = np.pad(work, ((radius, radius), (radius, radius), (0, 0)),
                    mode="edge")
    offsets = [(0, 0), (0, radius), (radius, 0), (radius, radius)]
    means = np.empty((4, height, width, channels))
    variances = np.zeros((4, height, width))
    for c in range(channels):
        integral = _integral_image(padded[:, :, c])
        integral_sq = _integral_image(padded[:, :, c] ** 2)
        for q, (top, left) in enumerate(offsets):
            total = _box_sums(integral, top, left, size, height, width)
            total_sq = _box_sums(integral_sq, top, left, size, height, width)
            mean = total / (size * size)
            means[q, :, :, c] = mean
            var = total_sq / (size * size) - mean ** 2
            variances[q] += np.maximum(var, 0.0)
    if grayscale:
        return means[:, :, :, 0], variances
    return means, variances


def kuwahara_filter(image, radius=2):
    """Apply the Kuwahara filter to a ``[0, 1]`` grayscale/RGB image.

    ``radius`` is the half-width of the window: the window is
    ``(2 * radius + 1)`` pixels across and each quadrant is
    ``(radius + 1)`` pixels across.  Larger radii give broader, flatter
    brush strokes.  Returns a new float64 array of the same shape with
    values in ``[0, 1]``; the input is not modified.
    """
    arr = _validate_image(image)
    radius = _validate_radius(radius)
    means, variances = quadrant_means_and_variances(arr, radius)
    best = np.argmin(variances, axis=0)  # (H, W) quadrant index
    height, width = arr.shape[:2]
    rows, cols = np.indices((height, width))
    if arr.ndim == 2:
        out = means[best, rows, cols]
    else:
        out = means[best, rows, cols, :]
    return np.clip(out, 0.0, 1.0)


def flat_region_std(image, mask):
    """Standard deviation of ``image`` over a boolean ``mask``.

    A small helper for measuring how much noise a filter removed from a
    nominally flat region.  ``mask`` must match the image height/width.
    """
    arr = _validate_image(image)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != arr.shape[:2]:
        raise ValueError(
            f"mask shape {mask.shape} must match image height/width "
            f"{arr.shape[:2]}")
    if not mask.any():
        raise ValueError("mask must select at least one pixel")
    return float(arr[mask].std())
