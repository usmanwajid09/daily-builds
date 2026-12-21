"""Crosshatch filter for images (numpy only).

Tone is rendered the way an engraver renders it: with hatch lines.
Four line families are layered in as the image gets darker:

1. darkness > 0.2  ->  diagonal lines (top-left to bottom-right)
2. darkness > 0.4  ->  the opposite diagonal (crossing the first)
3. darkness > 0.6  ->  horizontal lines
4. darkness > 0.8  ->  vertical lines

So highlights stay blank paper, mid-tones get one or two diagonal
directions, and shadows become a dense four-way mesh.  ``spacing``
is the distance between neighbouring lines in a family and
``line_width`` their thickness, both in pixels.

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1].  Output is always HxW grayscale (ink on paper), mirroring
the input kind (uint8 in, uint8 out; float in, float64 in [0, 1]).
"""
import numpy as np

_LUMINANCE_WEIGHTS = np.array([0.299, 0.587, 0.114])
DEFAULT_THRESHOLDS = (0.2, 0.4, 0.6, 0.8)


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


def _validate_int(name, value, low, high):
    if not isinstance(value, (int, np.integer)) \
            or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(
            f"{name} must be an integer in [{low}, {high}], got {value!r}")
    return int(value)


def _validate_unit(name, value):
    if not isinstance(value, (int, float, np.floating)) \
            or isinstance(value, bool) or not np.isfinite(value) \
            or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {value!r}")
    return float(value)


def _validate_thresholds(thresholds):
    try:
        values = tuple(thresholds)
    except TypeError:
        raise ValueError(
            f"thresholds must be a sequence of 4 numbers, got {thresholds!r}")
    if len(values) != 4:
        raise ValueError(
            f"thresholds must have exactly 4 entries (one per hatch "
            f"direction), got {len(values)}")
    values = tuple(_validate_unit("each threshold", v) for v in values)
    if any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError(
            f"thresholds must be strictly increasing, got {values}")
    return values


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
    image[disc] = (0.15, 0.15, 0.2)
    return image


def to_grayscale(image):
    """HxW float grayscale in [0, 1] (Rec. 601 for RGB input)."""
    gray, _ = _validate_image(image)
    return gray


def hatch_masks(shape, spacing=6, line_width=1):
    """Boolean masks for the four hatch families, in layering order.

    Returns a tuple of four HxW bool arrays: diagonal, anti-diagonal,
    horizontal, vertical.  Each family covers roughly
    ``line_width / spacing`` of the pixels.
    """
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(f"shape must be a positive (height, width), got {shape!r}")
    spacing = _validate_int("spacing", spacing, 2, 64)
    line_width = _validate_int("line_width", line_width, 1, spacing - 1)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return (
        (xx + yy) % spacing < line_width,   # diagonal
        (xx - yy) % spacing < line_width,   # anti-diagonal
        yy % spacing < line_width,          # horizontal
        xx % spacing < line_width,          # vertical
    )


def apply_crosshatch(image, spacing=6, line_width=1,
                     thresholds=DEFAULT_THRESHOLDS, ink=0.0, paper=1.0):
    """Crosshatched HxW grayscale rendering of ``image``.

    A hatch family is drawn wherever the pixel darkness ``1 - gray``
    exceeds that family's threshold, so darker areas accumulate more
    line directions.  Flat white (darkness 0) stays blank paper.
    """
    gray, was_uint8 = _validate_image(image)
    thresholds = _validate_thresholds(thresholds)
    ink = _validate_unit("ink", ink)
    paper = _validate_unit("paper", paper)
    if ink >= paper:
        raise ValueError(f"ink must be darker than paper, got ink={ink}, paper={paper}")
    darkness = 1.0 - gray
    out = np.full(gray.shape, paper, dtype=np.float64)
    for mask, threshold in zip(hatch_masks(gray.shape, spacing, line_width),
                               thresholds):
        out[mask & (darkness > threshold)] = ink
    out = np.clip(out, 0.0, 1.0)
    if was_uint8:
        return np.rint(out * 255.0).astype(np.uint8)
    return out


def ink_coverage(hatched, threshold=0.5):
    """Fraction of pixels darker than ``threshold`` (the inked share)."""
    arr = np.asarray(hatched)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(
            f"expected a non-empty HxW image, got shape {arr.shape}")
    threshold = _validate_unit("threshold", threshold)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float64) / 255.0
    elif np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
        if not np.all(np.isfinite(arr)) or arr.min() < 0.0 or arr.max() > 1.0:
            raise ValueError("image values must be finite and lie in [0, 1]")
    else:
        raise ValueError(f"image dtype {arr.dtype} is not supported")
    return float(np.mean(arr < threshold))
