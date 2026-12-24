"""Tilt-shift miniature effect with numpy.

A real tilt-shift lens (or the fake miniature effect popularised by
photo apps) keeps one horizontal band of the scene sharp and blurs
everything above and below it, increasingly with distance from the
band.  The brain reads that shallow depth of field as "tiny model",
so a city street ends up looking like a toy diorama.

Here the blur is a separable Gaussian implemented directly in numpy
(edge-replicated padding, one 1-D pass per axis).  ``tilt_shift``
pre-computes a small stack of increasingly blurred copies and, for
each row, interpolates between the two stack levels matching that
row's blur amount, so blur grows smoothly away from the focus band
instead of jumping in steps.  An optional saturation boost completes
the miniature look.

Images are float arrays in ``[0, 1]``, either ``H x W`` (greyscale)
or ``H x W x C`` with ``C`` in {1, 3, 4}.  The input is never
modified and the output has the same shape, clipped to ``[0, 1]``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["gaussian_blur", "box_blur", "blur_mask", "tilt_shift"]

_MAX_SIGMA = 50.0
_LEVELS = 6  # blurred copies in the stack (including sigma=0 original)


def _validate_image(image):
    if isinstance(image, np.ndarray) and image.dtype == object:
        raise ValueError("image must be a numeric array, got dtype object")
    try:
        arr = np.asarray(image, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"image must be a numeric array: {exc}") from exc
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"image must be HxW or HxWxC, got shape {arr.shape}")
    if arr.size == 0 or 0 in arr.shape:
        raise ValueError(f"image must be non-empty, got shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] not in (1, 3, 4):
        raise ValueError(
            f"image must have 1, 3 or 4 channels, got {arr.shape[2]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(
            f"image values must lie in [0, 1], got range "
            f"[{arr.min():.4g}, {arr.max():.4g}]")
    return arr


def _validate_number(value, name, low, high, *, low_open=False):
    if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if low_open:
        if not low < value <= high:
            raise ValueError(f"{name} must be in ({low}, {high}], got {value}")
    elif not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}], got {value}")
    return value


def _convolve_axis(arr, kernel, axis):
    radius = len(kernel) // 2
    if radius == 0:
        return arr.copy()
    pad = [(0, 0)] * arr.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(arr, pad, mode="edge")
    out = np.zeros_like(arr)
    for i, weight in enumerate(kernel):
        window = [slice(None)] * arr.ndim
        window[axis] = slice(i, i + arr.shape[axis])
        out += weight * padded[tuple(window)]
    return out


def gaussian_blur(image, sigma):
    """Separable Gaussian blur; ``sigma=0`` returns a copy unchanged."""
    arr = _validate_image(image)
    sigma = _validate_number(sigma, "sigma", 0.0, _MAX_SIGMA)
    if sigma == 0.0:
        return arr.copy()
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    blurred = _convolve_axis(arr, kernel, axis=1)
    blurred = _convolve_axis(blurred, kernel, axis=0)
    return np.clip(blurred, 0.0, 1.0)


def box_blur(image, radius):
    """Box blur of the given integer radius (0 returns a copy)."""
    arr = _validate_image(image)
    if isinstance(radius, bool) or not isinstance(
            radius, (int, np.integer)):
        raise ValueError(f"radius must be an integer, got {radius!r}")
    if radius < 0:
        raise ValueError(f"radius must be non-negative, got {radius}")
    if radius == 0:
        return arr.copy()
    kernel = np.full(2 * int(radius) + 1, 1.0 / (2 * int(radius) + 1))
    blurred = _convolve_axis(arr, kernel, axis=1)
    blurred = _convolve_axis(blurred, kernel, axis=0)
    return np.clip(blurred, 0.0, 1.0)


def blur_mask(height, focus_center=0.5, focus_width=0.25, feather=0.25):
    """Per-row blur amount in ``[0, 1]``: 0 in the focus band, 1 far away.

    ``focus_center`` and ``focus_width`` are fractions of the image
    height; the sharp band spans ``focus_width`` around the centre.
    Outside the band the amount rises with a smoothstep over a further
    ``feather`` fraction of the height, then stays at 1.
    """
    if isinstance(height, bool) or not isinstance(height, (int, np.integer)):
        raise ValueError(f"height must be an integer, got {height!r}")
    if height < 1:
        raise ValueError(f"height must be at least 1, got {height}")
    focus_center = _validate_number(focus_center, "focus_center", 0.0, 1.0)
    focus_width = _validate_number(focus_width, "focus_width", 0.0, 1.0)
    feather = _validate_number(feather, "feather", 0.0, 1.0, low_open=True)
    if height == 1:
        rows = np.array([0.5])
    else:
        rows = np.linspace(0.0, 1.0, int(height))
    distance = np.abs(rows - focus_center) - focus_width / 2.0
    t = np.clip(distance / feather, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)  # smoothstep


def _boost_saturation(arr, saturation):
    if saturation == 1.0 or arr.ndim != 3 or arr.shape[2] < 3:
        return arr
    rgb = arr[..., :3]
    grey = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1]
            + 0.0722 * rgb[..., 2])[..., None]
    out = arr.copy()
    out[..., :3] = grey + saturation * (rgb - grey)
    return out


def tilt_shift(image, focus_center=0.5, focus_width=0.25, feather=0.25,
               max_sigma=4.0, saturation=1.0):
    """Apply the miniature effect and return a new array in ``[0, 1]``.

    Rows inside the focus band are left pixel-for-pixel sharp; blur
    sigma grows smoothly from 0 at the band edge to ``max_sigma`` for
    rows at least ``feather`` (fraction of height) beyond the band.
    ``saturation`` > 1 boosts colour over the whole frame (miniatures
    look vivid); it has no effect on greyscale images.
    """
    arr = _validate_image(image)
    max_sigma = _validate_number(max_sigma, "max_sigma", 0.0, _MAX_SIGMA)
    saturation = _validate_number(saturation, "saturation", 0.0, 3.0)
    mask = blur_mask(arr.shape[0], focus_center, focus_width, feather)
    if max_sigma == 0.0:
        return np.clip(_boost_saturation(arr.copy(), saturation), 0.0, 1.0)

    # Stack of blurred copies at sigma = max_sigma * i / (_LEVELS - 1).
    stack = [arr]
    for i in range(1, _LEVELS):
        stack.append(gaussian_blur(arr, max_sigma * i / (_LEVELS - 1)))
    stack = np.stack(stack)  # (levels, H, W[, C])

    position = mask * (_LEVELS - 1)              # per-row stack position
    lower = np.minimum(np.floor(position).astype(int), _LEVELS - 2)
    frac = position - lower
    rows = np.arange(arr.shape[0])
    shape = (arr.shape[0],) + (1,) * (arr.ndim - 1)
    frac = frac.reshape(shape)
    out = (stack[lower, rows] * (1.0 - frac)
           + stack[lower + 1, rows] * frac)
    # Rows with zero mask must be exactly the original pixels.
    sharp = mask == 0.0
    if sharp.any():
        out[sharp] = arr[sharp]
    out = _boost_saturation(out, saturation)
    return np.clip(out, 0.0, 1.0)
