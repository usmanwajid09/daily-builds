"""Posterize filter for RGB images (numpy only).

Posterization quantizes each channel to a small number of equally
spaced levels, turning smooth gradients into flat bands of colour
like a screen-printed poster::

    out = round(v * (levels - 1)) / (levels - 1)

With ``levels=2`` every channel becomes 0 or 1 (at most 8 colours);
with ``levels=4`` there are at most 64 colours.  Endpoints 0 and 1
are always preserved, and larger ``levels`` approach the identity.

Images are HxWx3 arrays: either uint8 in [0, 255] or float in [0, 1].
The output mirrors the input kind (uint8 in, uint8 out; float in,
float64 in [0, 1] out).
"""
import numpy as np


def _validate_image(image):
    """Return ``(float_image_in_[0,1], was_uint8)`` or raise ValueError."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"expected an HxWx3 RGB image, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if arr.dtype == np.uint8:
        return arr.astype(np.float64) / 255.0, True
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(
            f"image dtype {arr.dtype} is not supported; "
            "use uint8 in [0, 255] or float in [0, 1]")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("image contains non-finite values (NaN or inf)")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(
            f"float image values must lie in [0, 1], got range "
            f"[{arr.min():.4g}, {arr.max():.4g}]")
    return arr, False


def _restore(image, was_uint8):
    image = np.clip(image, 0.0, 1.0)
    if was_uint8:
        return np.rint(image * 255.0).astype(np.uint8)
    return image


def _validate_levels(levels):
    if not isinstance(levels, (int, np.integer)) \
            or isinstance(levels, bool) or not 2 <= levels <= 256:
        raise ValueError(
            f"levels must be an integer in [2, 256], got {levels!r}")
    return int(levels)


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
    image[disc] = (0.9, 0.35, 0.2)
    return image


def posterize_curve(values, levels=4):
    """Quantize values in [0, 1] to ``levels`` equally spaced steps."""
    levels = _validate_levels(levels)
    arr = np.asarray(values)
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"values dtype {arr.dtype} is not numeric")
    arr = arr.astype(np.float64)
    if arr.size and (not np.all(np.isfinite(arr))
                     or arr.min() < 0.0 or arr.max() > 1.0):
        raise ValueError("values must be finite and lie in [0, 1]")
    steps = levels - 1
    return np.rint(arr * steps) / steps


def apply_posterize(image, levels=4):
    """Posterize ``image`` to ``levels`` steps per channel."""
    image, was_uint8 = _validate_image(image)
    return _restore(posterize_curve(image, levels=levels), was_uint8)


def unique_colour_count(image):
    """Number of distinct RGB colours present in ``image``."""
    image, _ = _validate_image(image)
    pixels = np.rint(image * 255.0).astype(np.int64).reshape(-1, 3)
    packed = pixels[:, 0] * 65536 + pixels[:, 1] * 256 + pixels[:, 2]
    return int(np.unique(packed).size)
