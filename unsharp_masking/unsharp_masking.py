"""Unsharp masking: sharpen an image by boosting its detail layer.

The classic darkroom trick, in numpy: blur the image, subtract the
blur from the original to isolate fine detail (edges, texture), then
add a scaled copy of that detail back::

    sharpened = image + amount * (image - gaussian_blur(image))

``radius``/``sigma`` control the blur (how wide an edge's halo is),
``amount`` how strong the boost is, and ``threshold`` ignores detail
smaller than a cutoff so flat, noisy areas (skin, sky) are left alone.
Images are float arrays in [0, 1], shape (H, W) or (H, W, C).  The
Gaussian blur is implemented here as two separable 1-D convolutions
with edge-replication padding — no scipy/OpenCV needed.
"""

import math

import numpy as np


def _check_image(image):
    try:
        arr = np.asarray(image, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("image must be a numeric array") from exc
    if arr.ndim not in (2, 3):
        raise ValueError(f"image must be 2-D (H, W) or 3-D (H, W, C), "
                         f"got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("image must be non-empty")
    if arr.ndim == 3 and not 1 <= arr.shape[2] <= 4:
        raise ValueError(f"image must have 1-4 channels, "
                         f"got {arr.shape[2]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(f"image values must be in [0, 1], got range "
                         f"[{arr.min():g}, {arr.max():g}] "
                         f"(divide 8-bit images by 255 first)")
    return arr


def _check_radius(radius):
    if isinstance(radius, bool) \
            or not isinstance(radius, (int, np.integer)) \
            or not 1 <= int(radius) <= 50:
        raise ValueError(f"radius must be an integer in [1, 50], "
                         f"got {radius!r}")
    return int(radius)


def _check_positive(value, name, hi=None):
    if isinstance(value, bool) \
            or not isinstance(value, (int, float, np.floating)) \
            or not math.isfinite(float(value)) or float(value) <= 0 \
            or (hi is not None and float(value) > hi):
        bound = f" in (0, {hi:g}]" if hi is not None else " and finite"
        raise ValueError(f"{name} must be positive{bound}, got {value!r}")
    return float(value)


def gaussian_kernel(radius, sigma=None):
    """Normalised 1-D Gaussian kernel of length ``2*radius + 1``.

    ``sigma`` defaults to ``radius / 2`` so the kernel tails are small
    at the truncation point.
    """
    radius = _check_radius(radius)
    if sigma is None:
        sigma = radius / 2.0
    sigma = _check_positive(sigma, "sigma")
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def _convolve_axis(arr, kernel, axis):
    radius = len(kernel) // 2
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(arr, pad_width, mode="edge")
    out = np.zeros_like(arr)
    # Sum shifted copies: exact, vectorised, fine for small kernels.
    slices_base = [slice(None)] * arr.ndim
    for i, weight in enumerate(kernel):
        slices = list(slices_base)
        slices[axis] = slice(i, i + arr.shape[axis])
        out += weight * padded[tuple(slices)]
    return out


def gaussian_blur(image, radius=2, sigma=None):
    """Separable Gaussian blur of an (H, W) or (H, W, C) image in [0, 1]."""
    arr = _check_image(image)
    kernel = gaussian_kernel(radius, sigma)
    blurred = _convolve_axis(arr, kernel, axis=1)   # horizontal
    blurred = _convolve_axis(blurred, kernel, axis=0)  # vertical
    return np.clip(blurred, 0.0, 1.0)


def unsharp_mask(image, radius=2, amount=1.0, threshold=0.0, sigma=None):
    """Sharpen ``image``: ``image + amount * detail`` where the detail
    layer is ``image - gaussian_blur(image)``.

    Detail with ``|detail| <= threshold`` is left unboosted (per
    channel), which avoids amplifying noise in flat areas.  The result
    is clipped to [0, 1]; the input is not modified.
    """
    arr = _check_image(image)
    radius = _check_radius(radius)
    if isinstance(amount, bool) \
            or not isinstance(amount, (int, float, np.floating)) \
            or not math.isfinite(float(amount)) or float(amount) < 0:
        raise ValueError(f"amount must be a non-negative finite number, "
                         f"got {amount!r}")
    amount = float(amount)
    if isinstance(threshold, bool) \
            or not isinstance(threshold, (int, float, np.floating)) \
            or not math.isfinite(float(threshold)) \
            or not 0.0 <= float(threshold) <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")
    threshold = float(threshold)
    if amount == 0.0:
        return arr.copy()
    detail = arr - gaussian_blur(arr, radius=radius, sigma=sigma)
    if threshold > 0.0:
        detail = np.where(np.abs(detail) > threshold, detail, 0.0)
    return np.clip(arr + amount * detail, 0.0, 1.0)
