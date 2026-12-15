"""Harmonic mean filter (salt-noise specialist).

Convention used by all the mean/median filters in this batch: the input
is a 2-D grayscale image as floats in ``[0, 255]``. The output is a new
float64 array of the same shape; the input is never modified. Borders
use replicate (edge) padding.

Each output pixel is the harmonic mean of its window::

    g_hat = kernel_size**2 / sum(1 / window values)

Because reciprocals shrink large values, a bright salt impulse (255)
barely moves the result -- the harmonic mean removes salt noise well.
The flip side is zeros: a single pepper pixel (0) makes the true
harmonic mean 0, so windows containing a zero return exactly 0.0
(handled with a mask -- ``1 / 0`` is never evaluated) and pepper noise
blacks out every window it touches. For pepper, use the contraharmonic
filter with a positive order instead.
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


def harmonic_mean_filter(image, kernel_size=3):
    """Filter ``image`` with a harmonic mean filter.

    Parameters
    ----------
    image : array_like, shape (H, W)
        Grayscale image, float values in [0, 255].
    kernel_size : int
        Odd window size, >= 3.

    Returns
    -------
    numpy.ndarray
        Filtered float64 image, same shape as the input. Any window
        containing a 0 produces exactly 0.0.
    """
    arr = _validate_image(image)
    kernel_size = _validate_kernel_size(kernel_size)

    radius = kernel_size // 2
    padded = np.pad(arr, radius, mode="edge")
    windows = sliding_window_view(padded, (kernel_size, kernel_size))
    # Reciprocals only where positive; zero windows forced to 0 below.
    reciprocals = np.divide(1.0, windows, where=windows > 0,
                            out=np.zeros_like(windows))
    denom = reciprocals.sum(axis=(2, 3))
    out = np.divide(float(kernel_size * kernel_size), denom,
                    where=denom > 0, out=np.zeros_like(denom))
    out[(windows == 0).any(axis=(2, 3))] = 0.0
    return out
