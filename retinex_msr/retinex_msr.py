"""Multi-scale Retinex with colour restoration (MSRCR), from scratch.

Retinex models an image as reflectance x illumination.  Single-scale
Retinex estimates illumination with a Gaussian blur and subtracts it in
the log domain: ``log(I) - log(blur(I))``.  One scale forces a trade-off
(small sigma: good local contrast, washed-out colour; large sigma: good
colour, halo artefacts), so multi-scale Retinex (MSR) averages several
scales, and MSRCR additionally multiplies by a colour-restoration factor
``beta * (log(alpha * I_i) - log(sum_j I_j))`` that puts back the colour
saturation MSR tends to lose (Jobson, Rahman & Woodell).

Unlike a plain single-scale version, this module provides the weighted
multi-scale average, the colour-restoration factor, and the final
gain/offset + normalisation to a displayable 0-255 image.  Numpy only;
images are HxW (MSR) or HxWx3 (MSRCR), non-negative floats.
"""

import numpy as np

DEFAULT_SIGMAS = (15.0, 80.0, 250.0)


def _validate_image(image, colour=False):
    arr = np.asarray(image)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"image must be numeric, got dtype {arr.dtype}")
    if colour:
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"image must be HxWx3, got shape {arr.shape}")
    elif arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] != 3):
        raise ValueError(f"image must be HxW or HxWx3, got shape {arr.shape}")
    if arr.size == 0 or min(arr.shape[:2]) < 3:
        raise ValueError(f"image is too small, got shape {arr.shape}")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("image must contain only finite values")
    if (arr < 0).any():
        raise ValueError("image must be non-negative")
    return arr


def _validate_sigmas_weights(sigmas, weights):
    sigmas = tuple(sigmas) if np.ndim(sigmas) else (sigmas,)
    if len(sigmas) == 0:
        raise ValueError("sigmas must not be empty")
    for sigma in sigmas:
        if isinstance(sigma, bool) or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError(f"each sigma must be positive, got {sigma!r}")
    if weights is None:
        weights = tuple(1.0 / len(sigmas) for _ in sigmas)
    else:
        weights = tuple(weights)
        if len(weights) != len(sigmas):
            raise ValueError(
                f"weights must match sigmas in length, got {len(weights)} "
                f"and {len(sigmas)}")
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError(f"weights must be non-negative with positive "
                             f"sum, got {weights}")
        total = sum(weights)
        weights = tuple(w / total for w in weights)
    return tuple(float(s) for s in sigmas), weights


def gaussian_blur(image, sigma):
    """Separable Gaussian blur of an HxW or HxWx3 image (edge padding)."""
    arr = _validate_image(image)
    if isinstance(sigma, bool) or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma!r}")
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()

    def blur_axis(a, axis):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (radius, radius)
        padded = np.pad(a, pad, mode="edge")
        return np.apply_along_axis(
            lambda line: np.convolve(line, kernel, mode="valid"), axis, padded)

    return blur_axis(blur_axis(arr, 1), 0)


def single_scale_retinex(image, sigma):
    """log(I+1) - log(blur(I)+1): reflectance estimate at one scale."""
    arr = _validate_image(image)
    return np.log1p(arr) - np.log1p(gaussian_blur(arr, sigma))


def multi_scale_retinex(image, sigmas=DEFAULT_SIGMAS, weights=None):
    """Weighted average of single-scale Retinex over ``sigmas``."""
    arr = _validate_image(image)
    sigmas, weights = _validate_sigmas_weights(sigmas, weights)
    result = np.zeros_like(arr)
    for sigma, weight in zip(sigmas, weights):
        result += weight * single_scale_retinex(arr, sigma)
    return result


def colour_restoration_factor(image, alpha=125.0, beta=46.0):
    """C_i = beta * (log(alpha * I_i + 1) - log(sum_j I_j + 1)) per channel."""
    arr = _validate_image(image, colour=True)
    for name, value in (("alpha", alpha), ("beta", beta)):
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive, got {value!r}")
    total = arr.sum(axis=2, keepdims=True)
    return beta * (np.log(alpha * arr + 1.0) - np.log(total + 1.0))


def normalize_to_uint8_range(image, low_percentile=1.0, high_percentile=99.0):
    """Stretch an image to 0-255, clipping at the given percentiles."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("image must be non-empty and finite")
    for name, value in (("low_percentile", low_percentile),
                        ("high_percentile", high_percentile)):
        if not (0.0 <= value <= 100.0):
            raise ValueError(f"{name} must be in [0, 100], got {value}")
    if low_percentile >= high_percentile:
        raise ValueError("low_percentile must be < high_percentile")
    low, high = np.percentile(arr, [low_percentile, high_percentile])
    if high <= low:  # constant image: neutral mid-gray
        return np.full(arr.shape, 127.5)
    return np.clip((arr - low) / (high - low), 0.0, 1.0) * 255.0


def msrcr(image, sigmas=DEFAULT_SIGMAS, weights=None, alpha=125.0,
          beta=46.0, gain=1.0, offset=0.0):
    """Full MSRCR: colour-restored multi-scale Retinex, output in 0-255."""
    arr = _validate_image(image, colour=True)
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError(f"gain must be positive, got {gain!r}")
    if not np.isfinite(offset):
        raise ValueError(f"offset must be finite, got {offset!r}")
    msr = multi_scale_retinex(arr, sigmas=sigmas, weights=weights)
    restored = colour_restoration_factor(arr, alpha=alpha, beta=beta) * msr
    return normalize_to_uint8_range(gain * restored + offset)
