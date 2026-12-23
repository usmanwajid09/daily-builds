"""Blueprint filter for images (numpy only).

The image is redrawn as a cyanotype blueprint: white linework on a
deep blueprint-blue ground.  Luminance is inverted — dark strokes in
the original become bright lines, light paper becomes the blue
background — and a Sobel edge overlay brightens outlines further, so
shapes read as drafted contours even where the original tones are
close together.  ``edge_strength`` scales that overlay (0 turns it
off); ``blue_tone`` sets the background blue.

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1].  Output is always HxWx3 RGB, mirroring the input kind
(uint8 in, uint8 out).
"""
import numpy as np

_LUMINANCE_WEIGHTS = np.array([0.299, 0.587, 0.114])

DEFAULT_BLUE = (0.05, 0.25, 0.65)
_LINE_BRIGHTNESS = 0.85  # how far inverted black travels toward white


def _validate_image(image):
    """Return ``(rgb_float_in_[0,1], was_uint8)`` or raise ValueError."""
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
    if not rgb:
        arr = np.stack([arr] * 3, axis=2)
    return np.clip(arr, 0.0, 1.0), was_uint8


def _validate_blue_tone(blue_tone):
    try:
        values = tuple(float(v) for v in blue_tone)
    except (TypeError, ValueError):
        raise ValueError(
            f"blue_tone must be an (r, g, b) tuple in [0, 1], "
            f"got {blue_tone!r}") from None
    if len(values) != 3 or not all(np.isfinite(v) and 0.0 <= v <= 1.0
                                   for v in values):
        raise ValueError(
            f"blue_tone must be an (r, g, b) tuple in [0, 1], "
            f"got {blue_tone!r}")
    return np.array(values, dtype=np.float64)


def _validate_edge_strength(edge_strength):
    if not isinstance(edge_strength, (int, float, np.floating)) \
            or isinstance(edge_strength, bool) \
            or not np.isfinite(edge_strength) \
            or not 0.0 <= edge_strength <= 3.0:
        raise ValueError(
            f"edge_strength must lie in [0, 3], got {edge_strength!r}")
    return float(edge_strength)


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
    rgb, _ = _validate_image(image)
    return rgb @ _LUMINANCE_WEIGHTS


def sobel_edge_magnitude(image):
    """HxW Sobel gradient magnitude of the luminance, clipped to [0, 1].

    A full black-to-white step edge gives magnitude 1.0; flat areas
    give 0.  Borders use edge replication, so a flat image has no
    spurious frame.
    """
    rgb, _ = _validate_image(image)
    gray = rgb @ _LUMINANCE_WEIGHTS
    padded = np.pad(gray, 1, mode="edge")
    gx = (padded[:-2, 2:] + 2.0 * padded[1:-1, 2:] + padded[2:, 2:]
          - padded[:-2, :-2] - 2.0 * padded[1:-1, :-2] - padded[2:, :-2])
    gy = (padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
          - padded[:-2, :-2] - 2.0 * padded[:-2, 1:-1] - padded[:-2, 2:])
    # A 0->1 step gives |g| = 4 along the step direction.
    return np.clip(np.hypot(gx, gy) / 4.0, 0.0, 1.0)


def apply_blueprint(image, blue_tone=DEFAULT_BLUE, edge_strength=1.0):
    """HxWx3 blueprint rendering of ``image``.

    Inverted luminance is mapped from the ``blue_tone`` background
    (original white) toward white linework (original black), then
    Sobel edges are brightened toward white by ``edge_strength``.
    """
    rgb, was_uint8 = _validate_image(image)
    blue = _validate_blue_tone(blue_tone)
    edge_strength = _validate_edge_strength(edge_strength)
    luminance = rgb @ _LUMINANCE_WEIGHTS
    inverted = (1.0 - luminance) * _LINE_BRIGHTNESS
    out = blue + (1.0 - blue) * inverted[:, :, None]
    if edge_strength > 0.0:
        edges = sobel_edge_magnitude(rgb)
        lift = np.clip(edge_strength * edges, 0.0, 1.0)
        out = out + (1.0 - out) * lift[:, :, None]
    out = np.clip(out, 0.0, 1.0)
    if was_uint8:
        return np.round(out * 255.0).astype(np.uint8)
    return out


def line_coverage(rendered, blue_tone=DEFAULT_BLUE):
    """Fraction of pixels clearly brighter than the blueprint ground.

    A pixel counts as linework when its mean channel value exceeds
    the background's by more than 0.25.
    """
    rgb, _ = _validate_image(rendered)
    blue = _validate_blue_tone(blue_tone)
    return float(np.mean(rgb.mean(axis=2) > blue.mean() + 0.25))
