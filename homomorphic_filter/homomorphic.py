"""Homomorphic filtering for illumination correction, numpy only.

Image = illumination (slow, low frequency) x reflectance (detail, high
frequency). Taking log turns the product into a sum, so an FFT high-pass
style filter can attenuate illumination (``gamma_l`` < 1) while boosting
detail (``gamma_h`` > 1):

    H(u,v) = (gamma_h - gamma_l) * (1 - exp(-c * D^2 / D0^2)) + gamma_l

where D is distance from the frequency centre and ``cutoff`` is D0.
The result is exponentiated back and clipped to [0, 255]. RGB images
are filtered per channel.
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
    if arr.size == 0 or min(arr.shape[:2]) < 2:
        raise ValueError(f"image must be at least 2x2, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    if arr.min() < 0:
        raise ValueError("image values must be >= 0")
    return arr


def _check_number(name, value, lo=None, lo_inclusive=True):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    v = float(value)
    if not np.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if lo is not None and (v < lo or (not lo_inclusive and v == lo)):
        raise ValueError(f"{name} must be {'>=' if lo_inclusive else '>'} {lo}, got {value!r}")
    return v


def homomorphic_kernel(shape, gamma_l=0.5, gamma_h=2.0, cutoff=30.0, sharpness=1.0):
    """Frequency-domain filter H for an image of ``shape`` (H, W).

    H is ``gamma_l`` at DC and approaches ``gamma_h`` far from centre.
    """
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2
            or any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) or s < 1 for s in shape)):
        raise ValueError(f"shape must be a (height, width) pair of positive ints, got {shape!r}")
    gamma_l = _check_number("gamma_l", gamma_l, lo=0.0)
    gamma_h = _check_number("gamma_h", gamma_h, lo=0.0)
    cutoff = _check_number("cutoff", cutoff, lo=0.0, lo_inclusive=False)
    sharpness = _check_number("sharpness", sharpness, lo=0.0, lo_inclusive=False)
    h, w = int(shape[0]), int(shape[1])
    rows = np.fft.fftfreq(h) * h
    cols = np.fft.fftfreq(w) * w
    d2 = rows[:, None] ** 2 + cols[None, :] ** 2
    return (gamma_h - gamma_l) * (1.0 - np.exp(-sharpness * d2 / cutoff ** 2)) + gamma_l


def _filter_channel(channel, kernel):
    spectrum = np.fft.fft2(np.log1p(channel))
    filtered = np.fft.ifft2(spectrum * kernel).real
    return np.expm1(filtered)


def homomorphic_filter(image, gamma_l=0.5, gamma_h=2.0, cutoff=30.0, sharpness=1.0):
    """Homomorphic-filter an image; returns floats clipped to [0, 255].

    With ``gamma_l == gamma_h == 1`` this is (numerically) the identity.
    """
    arr = _validate_image(image)
    kernel = homomorphic_kernel(arr.shape[:2], gamma_l, gamma_h, cutoff, sharpness)
    if arr.ndim == 2:
        out = _filter_channel(arr, kernel)
    else:
        out = np.stack([_filter_channel(arr[:, :, c], kernel) for c in range(3)], axis=2)
    return np.clip(out, 0.0, 255.0)
