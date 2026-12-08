"""Single-scale Retinex (SSR) illumination correction, numpy only.

Retinex models an image as reflectance x illumination. The illumination
is estimated by a wide Gaussian surround; subtracting it in the log
domain, ``log(I + 1) - log(G * I + 1)``, removes slow lighting gradients
and shadows while keeping local detail. The result is mapped back with
``gain * value + offset`` and clipped to [0, 255]. RGB images are
processed per channel, which also reduces colour casts.
"""

import numpy as np


def _validate_image(image):
    if isinstance(image, (bool, str)) or image is None:
        raise ValueError("image must be a numeric numpy array")
    try:
        arr = np.asarray(image, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("image must be a numeric numpy array") from None
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] != 3):
        raise ValueError(f"image must be 2D grayscale or (H, W, 3) RGB, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    if arr.min() < 0:
        raise ValueError("image values must be >= 0")
    return arr


def _check_number(name, value, lo=None, hi=None, lo_inclusive=True):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    v = float(value)
    if not np.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if lo is not None and (v < lo or (not lo_inclusive and v == lo)):
        raise ValueError(f"{name} must be {'>=' if lo_inclusive else '>'} {lo}, got {value!r}")
    if hi is not None and v > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value!r}")
    return v


def gaussian_kernel_1d(sigma):
    """Normalised 1D Gaussian kernel covering +/- 3 sigma."""
    sigma = _check_number("sigma", sigma, lo=0.0, lo_inclusive=False)
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def gaussian_blur(image, sigma):
    """Separable Gaussian blur of a 2D or (H, W, 3) image (edge padding)."""
    arr = _validate_image(image)
    kernel = gaussian_kernel_1d(sigma)
    r = len(kernel) // 2

    def blur_axis(a, axis):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r, r)
        p = np.pad(a, pad, mode="edge")
        out = np.zeros_like(a)
        for i, w in enumerate(kernel):
            sl = [slice(None)] * a.ndim
            sl[axis] = slice(i, i + a.shape[axis])
            out += w * p[tuple(sl)]
        return out

    return blur_axis(blur_axis(arr, 1), 0)


def retinex_ssr(image, sigma=15.0, gain=80.0, offset=128.0):
    """Single-scale Retinex; returns float array clipped to [0, 255].

    ``sigma`` is the Gaussian surround width (larger = wider illumination
    estimate), ``gain``/``offset`` map the log-domain result to display
    range. A constant image maps (nearly) to ``offset`` everywhere.
    """
    sigma = _check_number("sigma", sigma, lo=0.0, lo_inclusive=False)
    gain = _check_number("gain", gain, lo=0.0, lo_inclusive=False)
    offset = _check_number("offset", offset)
    arr = _validate_image(image)
    surround = gaussian_blur(arr, sigma)
    result = gain * (np.log1p(arr) - np.log1p(surround)) + offset
    return np.clip(result, 0.0, 255.0)
