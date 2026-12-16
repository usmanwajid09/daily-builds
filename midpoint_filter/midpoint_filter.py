"""Midpoint filter: (max + min) / 2 order-statistic filter.

Convention: input is a 2-D grayscale image or an HxWx3 colour image,
float values in ``[0, 255]``. The output is a new float64 array of the
same shape; the input is never modified. Colour images are filtered
channel by channel.

Each output pixel is the midpoint of the extremes in its window::

    g_hat = (max(window) + min(window)) / 2

This is the classic order-statistic filter for randomly distributed
noise such as Gaussian or uniform noise: averaging the two extremes
cancels symmetric noise. It is a poor choice for impulse noise, since
a single salt or pepper pixel becomes one of the extremes and drags
the result halfway toward 0 or 255 -- use a median filter there.

Borders are handled by ``padding``: ``"edge"`` (replicate, default),
``"reflect"`` (mirror without repeating the edge pixel), ``"wrap"``
(tile the image), or ``"constant"`` (pad with zeros).
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

PADDING_MODES = ("edge", "reflect", "wrap", "constant")


def _validate_image(image):
    """Return ``image`` as a float64 array, or raise ``ValueError``."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[2] != 3:
        raise ValueError(
            "colour image must have 3 channels, got shape "
            f"{arr.shape}")
    if arr.ndim not in (2, 3):
        raise ValueError(
            "image must be a 2-D grayscale or HxWx3 colour array, "
            f"got shape {arr.shape}")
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


def _validate_padding(padding):
    if padding not in PADDING_MODES:
        raise ValueError(
            f"padding must be one of {PADDING_MODES}, got {padding!r}")
    return padding


def _midpoint_channel(channel, kernel_size, padding):
    radius = kernel_size // 2
    if padding == "constant":
        padded = np.pad(channel, radius, mode="constant",
                        constant_values=0.0)
    else:
        padded = np.pad(channel, radius, mode=padding)
    windows = sliding_window_view(padded, (kernel_size, kernel_size))
    return (windows.max(axis=(2, 3)) + windows.min(axis=(2, 3))) / 2.0


def midpoint_filter(image, kernel_size=3, padding="edge"):
    """Filter ``image`` with a midpoint (max+min)/2 filter.

    Parameters
    ----------
    image : array_like, shape (H, W) or (H, W, 3)
        Grayscale or colour image, float values in [0, 255].
    kernel_size : int
        Odd window size, >= 3.
    padding : str
        Border mode: "edge" (default), "reflect", "wrap" or
        "constant" (zero padding).

    Returns
    -------
    numpy.ndarray
        Filtered float64 image, same shape as the input.
    """
    arr = _validate_image(image)
    kernel_size = _validate_kernel_size(kernel_size)
    padding = _validate_padding(padding)

    if arr.ndim == 2:
        return _midpoint_channel(arr, kernel_size, padding)
    return np.stack(
        [_midpoint_channel(arr[:, :, c], kernel_size, padding)
         for c in range(3)], axis=2)
