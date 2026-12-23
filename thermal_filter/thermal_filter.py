"""Thermal-camera false-colour filter for images (numpy only).

Luminance is treated as temperature and mapped through a false-colour
palette lookup table, the way a thermal camera paints a scene: cold
pixels black, then purple, red, orange, yellow, and white-hot.  Two
palettes are built in — ``"iron"`` (the classic ironbow ramp) and
``"rainbow"`` (blue through green and yellow to red) — and a custom
palette can be given as colour stops.  An optional ``gamma`` reshapes
the temperature response before the lookup (gamma > 1 pushes mid-tones
colder, gamma < 1 pushes them hotter).

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1].  Output is always HxWx3 RGB, mirroring the input kind
(uint8 in, uint8 out).
"""
import numpy as np

_LUMINANCE_WEIGHTS = np.array([0.299, 0.587, 0.114])

# Colour stops as (position in [0, 1], (r, g, b)), cold -> hot.
PALETTES = {
    "iron": [
        (0.00, (0.00, 0.00, 0.00)),   # black
        (0.25, (0.35, 0.00, 0.55)),   # purple
        (0.50, (0.85, 0.05, 0.05)),   # red
        (0.70, (1.00, 0.50, 0.00)),   # orange
        (0.87, (1.00, 0.90, 0.10)),   # yellow
        (1.00, (1.00, 1.00, 1.00)),   # white-hot
    ],
    "rainbow": [
        (0.00, (0.00, 0.00, 0.00)),   # black
        (0.20, (0.10, 0.10, 0.85)),   # blue
        (0.40, (0.00, 0.85, 0.85)),   # cyan
        (0.60, (0.10, 0.85, 0.20)),   # green
        (0.78, (0.95, 0.90, 0.10)),   # yellow
        (0.92, (0.95, 0.25, 0.05)),   # red
        (1.00, (1.00, 1.00, 1.00)),   # white-hot
    ],
}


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


def _validate_gamma(gamma):
    if not isinstance(gamma, (int, float, np.floating)) \
            or isinstance(gamma, bool) or not np.isfinite(gamma) \
            or not 0.1 <= gamma <= 5.0:
        raise ValueError(f"gamma must lie in [0.1, 5.0], got {gamma!r}")
    return float(gamma)


def _palette_stops(palette):
    """Validate ``palette``; return (positions, colours) stop arrays.

    A custom palette is either a sequence of (r, g, b) colours (spaced
    evenly) or a sequence of (position, (r, g, b)) stops whose
    positions increase from 0.0 to 1.0.
    """
    if isinstance(palette, str):
        if palette not in PALETTES:
            raise ValueError(
                f"unknown palette {palette!r}; choose one of "
                f"{sorted(PALETTES)} or pass colour stops")
        stops = PALETTES[palette]
        return (np.array([s[0] for s in stops], dtype=np.float64),
                np.array([s[1] for s in stops], dtype=np.float64))
    try:
        items = list(palette)
    except TypeError:
        raise ValueError(
            f"palette must be a palette name or colour stops, "
            f"got {palette!r}") from None
    if len(items) < 2:
        raise ValueError(
            f"custom palette needs at least 2 colour stops, "
            f"got {len(items)}")
    # (position, colour) stops have a scalar first element; plain
    # (r, g, b) colours do not.
    def _is_stop(item):
        try:
            return len(item) == 2 and np.isscalar(item[0])
        except TypeError:
            return False

    try:
        if all(_is_stop(item) for item in items):
            positions = np.array([float(item[0]) for item in items])
            colours = np.array([[float(c) for c in item[1]]
                                for item in items], dtype=np.float64)
        elif not any(_is_stop(item) for item in items):
            colours = np.array([[float(c) for c in item] for item in items],
                               dtype=np.float64)
            positions = np.linspace(0.0, 1.0, len(items))
        else:
            raise ValueError(
                "palette stops must be all (r, g, b) colours or all "
                "(position, (r, g, b)) pairs, not a mix")
    except (TypeError, ValueError) as exc:
        if isinstance(exc, ValueError) and "must be all" in str(exc):
            raise
        raise ValueError(
            f"palette must be a palette name or colour stops with "
            f"(r, g, b) colours in [0, 1], got {palette!r}") from None
    if colours.shape != (len(items), 3):
        raise ValueError(
            f"palette colours must be (r, g, b) triples, "
            f"got shape {colours.shape}")
    if not np.all(np.isfinite(colours)) \
            or colours.min() < 0.0 or colours.max() > 1.0:
        raise ValueError("palette colours must be finite and lie in [0, 1]")
    if positions[0] != 0.0 or positions[-1] != 1.0 \
            or np.any(np.diff(positions) <= 0.0):
        raise ValueError(
            "palette stop positions must increase from 0.0 to 1.0, "
            f"got {positions.tolist()}")
    return positions, colours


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


def palette_lut(palette="iron", size=256):
    """``size`` x 3 false-colour lookup table for ``palette``.

    Row ``i`` is the colour for temperature ``i / (size - 1)``,
    interpolated linearly between the palette's stops, so the first
    row is the coldest stop and the last row the hottest.
    """
    if not isinstance(size, (int, np.integer)) \
            or isinstance(size, bool) or not 2 <= size <= 4096:
        raise ValueError(
            f"size must be an integer in [2, 4096], got {size!r}")
    positions, colours = _palette_stops(palette)
    points = np.linspace(0.0, 1.0, int(size))
    return np.stack([np.interp(points, positions, colours[:, c])
                     for c in range(3)], axis=1)


def temperature_map(image, gamma=1.0):
    """HxW temperature in [0, 1]: luminance reshaped by ``gamma``."""
    rgb, _ = _validate_image(image)
    gamma = _validate_gamma(gamma)
    luminance = rgb @ _LUMINANCE_WEIGHTS
    return np.clip(luminance, 0.0, 1.0) ** gamma


def apply_thermal(image, palette="iron", gamma=1.0):
    """HxWx3 thermal false-colour rendering of ``image``."""
    rgb, was_uint8 = _validate_image(image)
    lut = palette_lut(palette, size=256)
    temperature = temperature_map(rgb, gamma=gamma)
    indices = np.round(temperature * (len(lut) - 1)).astype(int)
    out = lut[indices]
    if was_uint8:
        return np.round(out * 255.0).astype(np.uint8)
    return out


def mean_temperature(image, gamma=1.0):
    """Mean temperature of ``image`` in [0, 1] (0 cold, 1 white-hot)."""
    return float(temperature_map(image, gamma=gamma).mean())
