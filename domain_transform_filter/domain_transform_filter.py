"""Domain transform edge-preserving filter (Gastal & Oliveira, 2011).

Recursive-filtering approximation of filtering in the transformed
domain, where distance between neighbouring pixels is stretched by
their intensity difference.  Strong edges therefore become "far apart"
and are barely blurred, while flat regions are smoothed strongly.

Images are 2-D grayscale float arrays.  Values may be in ``[0, 1]`` or
``[0, 255]`` (the scale is preserved), but ``sigma_r`` is expressed in
the same intensity units as the image: use e.g. ``sigma_r=0.4`` for
``[0, 1]`` images and ``sigma_r=100`` for ``[0, 255]`` images.
"""
import numpy as np


def _validate(image, sigma_s, sigma_r, iterations):
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"image must be 2-D grayscale, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    if not np.isfinite(sigma_s) or sigma_s <= 0:
        raise ValueError(f"sigma_s must be positive, got {sigma_s}")
    if not np.isfinite(sigma_r) or sigma_r <= 0:
        raise ValueError(f"sigma_r must be positive, got {sigma_r}")
    if not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError(f"iterations must be a positive integer, got {iterations}")
    return arr


def _recursive_pass(img, guide, sigma_s, sigma_r, axis):
    """One forward+backward recursive pass along ``axis``."""
    # Domain-transform distance increments between adjacent pixels.
    diff = np.abs(np.diff(guide, axis=axis))
    dist = 1.0 + (sigma_s / sigma_r) * diff
    a = np.exp(-np.sqrt(2.0) * dist / sigma_s)  # feedback coefficients
    out = img.copy()
    n = img.shape[axis]
    if n == 1:
        return out
    # Move the filtered axis to front for simple indexing.
    out = np.moveaxis(out, axis, 0)
    a = np.moveaxis(a, axis, 0)
    for i in range(1, n):  # left-to-right / top-to-bottom
        out[i] = out[i] + a[i - 1] * (out[i - 1] - out[i])
    for i in range(n - 2, -1, -1):  # reverse sweep
        out[i] = out[i] + a[i] * (out[i + 1] - out[i])
    return np.moveaxis(out, 0, axis)


def domain_transform_filter(image, sigma_s=30.0, sigma_r=0.4, iterations=3):
    """Smooth ``image`` while preserving strong edges.

    Parameters
    ----------
    image : (H, W) array_like
        Grayscale image, float in ``[0, 1]`` or ``[0, 255]``.
    sigma_s : float
        Spatial standard deviation (pixels); larger = more smoothing.
    sigma_r : float
        Range standard deviation, in image intensity units; smaller =
        edges of lower contrast are preserved.
    iterations : int
        Number of horizontal+vertical recursive passes.  The per-pass
        spatial sigma follows the schedule of Gastal & Oliveira so the
        cascade approximates one filter of width ``sigma_s``.

    Returns
    -------
    numpy.ndarray
        Filtered image, float64, same shape and scale as the input.
    """
    img = _validate(image, sigma_s, sigma_r, iterations)
    guide = img.copy()  # distances always measured on the input image
    out = img.copy()
    for i in range(iterations):
        # Sigma schedule making the cascade equivalent to sigma_s.
        sigma_i = sigma_s * np.sqrt(3.0) * 2.0 ** (iterations - i - 1) \
            / np.sqrt(4.0 ** iterations - 1.0)
        out = _recursive_pass(out, guide, sigma_i, sigma_r, axis=1)
        out = _recursive_pass(out, guide, sigma_i, sigma_r, axis=0)
    return out
