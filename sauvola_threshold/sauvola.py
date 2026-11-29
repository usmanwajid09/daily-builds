"""Sauvola local adaptive thresholding.

Sauvola's method binarizes document images under uneven illumination by
computing a threshold per pixel from the mean and standard deviation in
a local window::

    T(x, y) = m(x, y) * (1 + k * (s(x, y) / R - 1))

Dark pixels (below the threshold) are foreground (ink); the rest is
background (paper).  Local mean and variance are computed in O(1) per
pixel with integral images, so the cost does not grow with window size.

Only NumPy and the standard library are used.
"""

import numpy as np


def _validate_image(image):
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2:
        raise ValueError(f"image must be 2D grayscale, got shape {image.shape}")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if not np.all(np.isfinite(image)):
        raise ValueError("image must contain only finite values")
    return image


def _validate_window(window_size):
    if not isinstance(window_size, (int, np.integer)) or window_size < 3:
        raise ValueError(
            f"window_size must be an odd integer >= 3, got {window_size}"
        )
    if window_size % 2 == 0:
        raise ValueError(
            f"window_size must be an odd integer >= 3, got {window_size}"
        )


def _integral_image(image):
    """Integral image with a zero row/column prepended for easy box sums."""
    padded = np.pad(image, ((1, 0), (1, 0)), mode="constant")
    return np.cumsum(np.cumsum(padded, axis=0), axis=1)


def _box_sum(integral, r0, r1, c0, c1):
    """Sum over rows [r0, r1) and cols [c0, c1) using an integral image."""
    return (
        integral[r1, c1]
        - integral[r0, c1]
        - integral[r1, c0]
        + integral[r0, c0]
    )


def local_mean_std(image, window_size=15):
    """Local mean and standard deviation in a ``window_size`` window.

    Windows are clipped at the image border.  Returns ``(mean, std)``
    arrays of the same shape as ``image``.
    """
    image = _validate_image(image)
    _validate_window(window_size)
    radius = window_size // 2
    rows, cols = image.shape
    int_img = _integral_image(image)
    int_sq = _integral_image(image * image)
    mean = np.empty_like(image)
    var = np.empty_like(image)
    for r in range(rows):
        r0, r1 = max(0, r - radius), min(rows, r + radius + 1)
        for c in range(cols):
            c0, c1 = max(0, c - radius), min(cols, c + radius + 1)
            n = (r1 - r0) * (c1 - c0)
            total = _box_sum(int_img, r0, r1, c0, c1)
            total_sq = _box_sum(int_sq, r0, r1, c0, c1)
            m = total / n
            mean[r, c] = m
            var[r, c] = max(0.0, total_sq / n - m * m)
    return mean, np.sqrt(var)


def sauvola_threshold(image, window_size=15, k=0.5, R=128.0):
    """Return ``(binary, threshold)`` for a grayscale image.

    ``binary`` is True for foreground (dark) pixels, ``threshold`` is
    the per-pixel Sauvola threshold map.  ``k`` controls how strongly
    local contrast lowers the threshold (must be >= 0); ``R`` is the
    dynamic range of the standard deviation (must be > 0).
    """
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    if R <= 0:
        raise ValueError(f"R must be > 0, got {R}")
    image = _validate_image(image)
    _validate_window(window_size)
    mean, std = local_mean_std(image, window_size=window_size)
    threshold = mean * (1.0 + k * (std / R - 1.0))
    binary = image < threshold
    return binary, threshold


def binarize(image, window_size=15, k=0.5, R=128.0):
    """Binarize a grayscale image with Sauvola thresholding.

    Returns a boolean array: True for foreground (ink) pixels.
    """
    binary, _ = sauvola_threshold(
        image, window_size=window_size, k=k, R=R
    )
    return binary
