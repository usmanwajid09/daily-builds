"""Pencil-sketch filter for images (numpy only).

The classic dodge-blend sketch recipe:

1. Convert to grayscale ``g``.
2. Invert and blur it: ``b = box_blur(1 - g)``.
3. Colour-dodge the grayscale with the blurred negative:
   ``out = g / (1 - b)``, clipped to [0, 1].

Since ``1 - box_blur(1 - g) == box_blur(g)``, this is ``g`` divided
by a blurred copy of itself.  Flat areas give ``g / g = 1`` (blank
paper, whatever the original tone), while near an edge the darker
side falls below 1 and draws a pencil line.  Larger ``radius``
makes broader, softer lines; ``strength`` blends the result toward
blank paper (0 = all white, 1 = full sketch).

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1].  Output is always HxW grayscale, mirroring the input kind
(uint8 in, uint8 out; float in, float64 in [0, 1] out).
"""
import numpy as np

_LUMINANCE_WEIGHTS = np.array([0.299, 0.587, 0.114])
_EPS = 1e-9


def _validate_image(image):
    """Return ``(gray_float_in_[0,1], was_uint8)`` or raise ValueError."""
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 3:
        rgb = True
    elif arr.ndim == 2:
        rgb = False
    else:
        raise ValueError(
            f"expected an HxW grayscale or HxWx3 RGB image, "
            f"got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float64) / 255.0
        was_uint8 = True
    elif np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
        was_uint8 = False
        if not np.all(np.isfinite(arr)):
            raise ValueError("image contains non-finite values (NaN or inf)")
        if arr.min() < 0.0 or arr.max() > 1.0:
            raise ValueError(
                f"float image values must lie in [0, 1], got range "
                f"[{arr.min():.4g}, {arr.max():.4g}]")
    else:
        raise ValueError(
            f"image dtype {arr.dtype} is not supported; "
            "use uint8 in [0, 255] or float in [0, 1]")
    if rgb:
        arr = arr @ _LUMINANCE_WEIGHTS
    return np.clip(arr, 0.0, 1.0), was_uint8


def _validate_radius(radius):
    if not isinstance(radius, (int, np.integer)) \
            or isinstance(radius, bool) or not 1 <= radius <= 15:
        raise ValueError(
            f"radius must be an integer in [1, 15], got {radius!r}")
    return int(radius)


def _validate_strength(strength):
    if not isinstance(strength, (int, float, np.floating)) \
            or isinstance(strength, bool) or not np.isfinite(strength) \
            or not 0.0 <= strength <= 1.0:
        raise ValueError(
            f"strength must lie in [0, 1], got {strength!r}")
    return float(strength)


def make_test_image(height=64, width=64):
    """Deterministic synthetic RGB image: colour gradients + a disc."""
    for name, value in (("height", height), ("width", width)):
        if not isinstance(value, (int, np.integer)) \
                or isinstance(value, bool) or value < 8:
            raise ValueError(f"{name} must be an integer >= 8, got {value!r}")
    xs = np.linspace(0.0, 1.0, width)
    ys = np.linspace(0.0, 1.0, height)
    red = np.tile(xs, (height, 1))
    green = np.tile(ys[:, None], (1, width))
    blue = 0.5 * (red + green)
    image = np.stack([red, green, blue], axis=2)
    yy, xx = np.mgrid[0:height, 0:width]
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= (min(height, width) / 4.0) ** 2
    image[disc] = (0.25, 0.3, 0.35)
    return image


def to_grayscale(image):
    """HxW float grayscale in [0, 1] (Rec. 601 for RGB input)."""
    gray, _ = _validate_image(image)
    return gray


def box_blur(gray, radius=5):
    """Separable box blur of an HxW float image in [0, 1].

    Edge replication at the borders; a constant image is unchanged.
    Implemented with cumulative sums, so cost is independent of radius.
    """
    arr = np.asarray(gray)
    if arr.ndim != 2:
        raise ValueError(f"expected an HxW grayscale image, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(
            f"gray dtype {arr.dtype} is not supported; use float in [0, 1]")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)) or arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError("gray values must be finite and lie in [0, 1]")
    radius = _validate_radius(radius)
    size = 2 * radius + 1
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        padded = np.pad(arr, pad, mode="edge")
        cumulative = np.cumsum(padded, axis=axis)
        zero_pad = [(0, 0), (0, 0)]
        zero_pad[axis] = (1, 0)
        cumulative = np.pad(cumulative, zero_pad, mode="constant")
        upper = [slice(None), slice(None)]
        lower = [slice(None), slice(None)]
        upper[axis] = slice(size, None)
        lower[axis] = slice(None, -size)
        arr = (cumulative[tuple(upper)] - cumulative[tuple(lower)]) / size
    return arr


def apply_sketch(image, radius=5, strength=1.0):
    """Pencil sketch of ``image`` as an HxW grayscale array."""
    gray, was_uint8 = _validate_image(image)
    radius = _validate_radius(radius)
    strength = _validate_strength(strength)
    blurred = box_blur(gray, radius=radius)
    dodge = np.clip(gray / np.maximum(blurred, _EPS), 0.0, 1.0)
    out = 1.0 - strength * (1.0 - dodge)
    out = np.clip(out, 0.0, 1.0)
    if was_uint8:
        return np.rint(out * 255.0).astype(np.uint8)
    return out


def dark_pixel_fraction(sketch, threshold=0.5):
    """Fraction of sketch pixels darker than ``threshold`` (the ink)."""
    arr = np.asarray(sketch)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(
            f"expected a non-empty HxW sketch, got shape {arr.shape}")
    if not isinstance(threshold, (int, float, np.floating)) \
            or isinstance(threshold, bool) or not np.isfinite(threshold) \
            or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must lie in [0, 1], got {threshold!r}")
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float64) / 255.0
    elif np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
        if not np.all(np.isfinite(arr)) or arr.min() < 0.0 or arr.max() > 1.0:
            raise ValueError("sketch values must be finite and lie in [0, 1]")
    else:
        raise ValueError(f"sketch dtype {arr.dtype} is not supported")
    return float(np.mean(arr < threshold))
