"""Contraharmonic mean filter with order Q (salt *or* pepper).

Convention used by all the mean/median filters in this batch: the input
is a 2-D grayscale image as floats in ``[0, 255]``. The output is a new
float64 array of the same shape; the input is never modified. Borders
use replicate (edge) padding.

Each output pixel is::

    g_hat = sum(window ** (Q + 1)) / sum(window ** Q)

The order ``Q`` chooses which impulse polarity to fight:

* ``Q > 0`` weights bright values more, so black pepper impulses are
  effectively ignored -- removes pepper noise.
* ``Q < 0`` weights dark values more, so white salt impulses are
  effectively ignored -- removes salt noise.
* ``Q = 0`` is exactly the arithmetic mean filter; ``Q = -1`` is
  exactly the harmonic mean filter.

Picking the wrong sign makes things worse (it amplifies the polarity
you meant to remove), and no single Q removes salt *and* pepper at
once -- that is what median-type filters are for.

Zeros: with ``Q > 0`` a zero contributes nothing to either sum, which
is precisely why pepper disappears. With ``Q < 0`` a zero would need
``0 ** Q`` (infinite); the limiting value of the whole expression is
0, so windows containing a zero return exactly 0.0. An all-zero window
returns 0.0 for every Q. Internally values are scaled to [0, 1] before
raising to powers so large |Q| cannot overflow, then scaled back.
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


def contraharmonic_mean_filter(image, kernel_size=3, q=1.5):
    """Filter ``image`` with a contraharmonic mean filter of order ``q``.

    Parameters
    ----------
    image : array_like, shape (H, W)
        Grayscale image, float values in [0, 255].
    kernel_size : int
        Odd window size, >= 3.
    q : float
        Filter order. Positive removes pepper, negative removes salt,
        0 is the arithmetic mean, -1 is the harmonic mean.

    Returns
    -------
    numpy.ndarray
        Filtered float64 image, same shape as the input.
    """
    arr = _validate_image(image)
    kernel_size = _validate_kernel_size(kernel_size)
    if isinstance(q, bool) or not isinstance(q, (int, float, np.number)):
        raise ValueError(f"q must be a finite number, got {q!r}")
    q = float(q)
    if not np.isfinite(q):
        raise ValueError(f"q must be a finite number, got {q}")

    radius = kernel_size // 2
    padded = np.pad(arr / 255.0, radius, mode="edge")
    windows = sliding_window_view(padded, (kernel_size, kernel_size))
    positive = windows > 0
    # Powers only where positive; zero windows are fixed up below.
    numerator = np.power(windows, q + 1.0, where=positive,
                         out=np.zeros_like(windows)).sum(axis=(2, 3))
    denominator = np.power(windows, q, where=positive,
                           out=np.zeros_like(windows)).sum(axis=(2, 3))
    out = np.divide(numerator, denominator, where=denominator > 0,
                    out=np.zeros_like(numerator))
    if q < 0:
        # A zero in the window drives the true value to 0 (see module
        # docstring); for q >= 0 zeros are simply ignored above, and
        # an all-zero window already yields 0 via the divide guard.
        out[(windows == 0).any(axis=(2, 3))] = 0.0
    return out * 255.0
