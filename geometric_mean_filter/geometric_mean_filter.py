"""Geometric mean filter, computed in the log domain.

Convention used by all the mean/median filters in this batch: the input
is a 2-D grayscale image as floats in ``[0, 255]``. The output is a new
float64 array of the same shape; the input is never modified. Borders
use replicate (edge) padding.

Each output pixel is the geometric mean of its window::

    g_hat = (product of window values) ** (1 / (kernel_size**2))

computed as ``exp(mean(log(window)))`` so large windows never overflow.
The geometric mean smooths Gaussian noise about as well as the
arithmetic mean but loses noticeably less detail, because it responds
to ratios rather than absolute differences.

Zeros: a single 0 in a window makes the true geometric mean 0, so
windows containing a zero return exactly 0.0 (handled with a mask --
``log(0)`` is never evaluated). That is also the filter's weakness:
pepper noise (black impulses) blacks out every window it touches, so
use a median-type filter for impulse noise instead.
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


def geometric_mean_filter(image, kernel_size=3):
    """Filter ``image`` with a geometric mean filter.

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
    # log only where positive; zero windows are forced to 0 below.
    logs = np.log(windows, where=windows > 0,
                  out=np.zeros_like(windows))
    out = np.exp(logs.mean(axis=(2, 3)))
    out[(windows == 0).any(axis=(2, 3))] = 0.0
    return out
