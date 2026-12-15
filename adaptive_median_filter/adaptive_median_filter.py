"""Adaptive median filter for impulse (salt-and-pepper) noise.

Convention used by all the mean/median filters in this batch: the input
is a 2-D grayscale image as floats in ``[0, 255]`` (0 = black pepper,
255 = white salt). The output is a new float64 array of the same shape;
the input is never modified. Borders use replicate (edge) padding.

Unlike a plain median filter with a fixed window, the adaptive version
(Gonzalez & Woods) starts with a small window and grows it only where
needed:

* Level A -- if the window median ``z_med`` is strictly between the
  window minimum and maximum, the median itself is not an impulse, so
  go to Level B. Otherwise grow the window (up to ``max_size``); if the
  window cannot grow any further, output ``z_med``.
* Level B -- if the centre pixel ``z_xy`` is strictly between the
  window minimum and maximum it is not an impulse either, so keep it
  unchanged (this is what preserves detail a fixed median would blur).
  Otherwise output ``z_med``.

Growing the window lets it remove dense impulse noise that would
overwhelm a 3x3 median, while the Level B test leaves clean pixels
untouched.
"""

import numpy as np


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


def _validate_size(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an odd integer >= 3, got {value!r}")
    value = int(value)
    if value < 3 or value % 2 == 0:
        raise ValueError(f"{name} must be an odd integer >= 3, got {value}")
    return value


def adaptive_median_filter(image, max_size=7, initial_size=3):
    """Filter ``image`` with an adaptive (growing-window) median filter.

    Parameters
    ----------
    image : array_like, shape (H, W)
        Grayscale image, float values in [0, 255].
    max_size : int
        Largest window size allowed; odd and >= 3.
    initial_size : int
        Window size to start from; odd, >= 3 and <= ``max_size``.

    Returns
    -------
    numpy.ndarray
        Filtered float64 image, same shape as the input.
    """
    arr = _validate_image(image)
    max_size = _validate_size("max_size", max_size)
    initial_size = _validate_size("initial_size", initial_size)
    if initial_size > max_size:
        raise ValueError(
            f"initial_size ({initial_size}) must not exceed "
            f"max_size ({max_size})")

    max_radius = max_size // 2
    padded = np.pad(arr, max_radius, mode="edge")
    height, width = arr.shape
    out = np.empty_like(arr)

    for y in range(height):
        for x in range(width):
            cy, cx = y + max_radius, x + max_radius
            z_xy = padded[cy, cx]
            size = initial_size
            while True:
                radius = size // 2
                window = padded[cy - radius:cy + radius + 1,
                                cx - radius:cx + radius + 1]
                z_min = window.min()
                z_max = window.max()
                z_med = np.median(window)
                # Level A: is the median itself an impulse?
                if z_min < z_med < z_max:
                    # Level B: keep the centre pixel if it is clean.
                    out[y, x] = z_xy if z_min < z_xy < z_max else z_med
                    break
                if size >= max_size:
                    out[y, x] = z_med
                    break
                size += 2
    return out
