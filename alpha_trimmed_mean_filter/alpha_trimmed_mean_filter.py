"""Alpha-trimmed mean filter for mixed Gaussian + impulse noise.

Convention used by all the mean/median filters in this batch: the input
is a 2-D grayscale image as floats in ``[0, 255]``. The output is a new
float64 array of the same shape; the input is never modified. Borders
use replicate (edge) padding.

For each ``kernel_size`` x ``kernel_size`` window the ``d / 2`` lowest
and ``d / 2`` highest values are discarded and the remaining values are
averaged. Trimming throws away salt/pepper extremes while averaging
what is left still suppresses Gaussian noise, so the filter suits
images corrupted by both at once -- a plain mean smears impulses and a
plain median leaves Gaussian noise comparatively untouched.

Special cases: ``d = 0`` is the arithmetic mean filter. As ``d``
approaches ``kernel_size**2 - 1`` the result approaches the median
(``d`` must be even here so both tails trim equally, so the closest
reachable case in a 3x3 window is ``d = 8``, averaging the middle value
alone -- exactly the median).
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _validate_image(image):
    """Return ``image`` as a float64 array, or raise ``ValueError``."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"image must be a 2-D grayscale array, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError("image must contain only finite values")
    if arr.min() < 0.0 or arr.max() > 255.0:
        raise ValueError(
            "image values must lie in [0, 255], got range "
            f"[{arr.min():.3g}, {arr.max():.3g}]")
    return arr


def _validate_kernel_size(kernel_size):
    if isinstance(kernel_size, bool) or not isinstance(
            kernel_size, (int, np.integer)):
        raise ValueError(
            f"kernel_size must be an odd integer >= 3, got {kernel_size!r}")
    kernel_size = int(kernel_size)
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(
            f"kernel_size must be an odd integer >= 3, got {kernel_size}")
    return kernel_size


def alpha_trimmed_mean_filter(image, kernel_size=3, d=2):
    """Filter ``image`` with an alpha-trimmed mean filter.

    Parameters
    ----------
    image : array_like, shape (H, W)
        Grayscale image, float values in [0, 255].
    kernel_size : int
        Odd window size, >= 3.
    d : int
        Total number of values trimmed per window (``d / 2`` from each
        tail). Must be even and satisfy ``0 <= d < kernel_size**2``.

    Returns
    -------
    numpy.ndarray
        Filtered float64 image, same shape as the input.
    """
    arr = _validate_image(image)
    kernel_size = _validate_kernel_size(kernel_size)
    if isinstance(d, bool) or not isinstance(d, (int, np.integer)):
        raise ValueError(f"d must be an even integer, got {d!r}")
    d = int(d)
    window_area = kernel_size * kernel_size
    if d < 0 or d % 2 != 0:
        raise ValueError(
            f"d must be a non-negative even integer (d/2 values are "
            f"trimmed from each tail), got {d}")
    if d >= window_area:
        raise ValueError(
            f"d ({d}) must be smaller than the window area "
            f"({window_area}) so at least one value remains to average")

    radius = kernel_size // 2
    padded = np.pad(arr, radius, mode="edge")
    windows = sliding_window_view(padded, (kernel_size, kernel_size))
    height, width = arr.shape
    flat = windows.reshape(height, width, window_area)
    ordered = np.sort(flat, axis=2)
    trim = d // 2
    kept = ordered[:, :, trim:window_area - trim] if trim else ordered
    return kept.mean(axis=2)
