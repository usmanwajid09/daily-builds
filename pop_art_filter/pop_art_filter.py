"""Warhol-style pop-art filter for images (numpy only).

The image's luminance is posterised into ``levels`` flat bands and
each band is repainted with one colour from a bold palette, darkest
band first — the silkscreen look of Andy Warhol's Marilyns.  A 2x2
panel grid variant tiles the portrait four times, once per palette,
like the famous four-panel prints.

Palettes are named (``"warhol"``, ``"electric"``, ``"sunset"``,
``"acid"``) or a custom sequence of (r, g, b) colours in [0, 1],
ordered darkest to lightest.  When ``levels`` differs from the
palette length the palette is resampled by interpolation between its
stops, so the darkest and lightest colours are always exact.

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1].  Output is always HxWx3 RGB, mirroring the input kind
(uint8 in, uint8 out); the grid variant returns 2H x 2W.
"""
import numpy as np

_LUMINANCE_WEIGHTS = np.array([0.299, 0.587, 0.114])

# Ordered darkest -> lightest; interpolated when levels != len(palette).
PALETTES = {
    "warhol": [
        (0.16, 0.00, 0.35),   # deep purple
        (0.55, 0.05, 0.65),   # violet
        (0.90, 0.10, 0.55),   # magenta
        (1.00, 0.45, 0.10),   # orange
        (1.00, 0.85, 0.10),   # yellow
        (0.98, 0.95, 0.85),   # warm white
    ],
    "electric": [
        (0.02, 0.05, 0.30),   # navy
        (0.00, 0.35, 0.90),   # electric blue
        (0.00, 0.85, 0.85),   # cyan
        (0.20, 0.95, 0.40),   # neon green
        (0.95, 0.95, 0.20),   # lemon
        (1.00, 1.00, 1.00),   # white
    ],
    "sunset": [
        (0.20, 0.02, 0.25),   # plum
        (0.65, 0.05, 0.30),   # crimson
        (0.95, 0.30, 0.15),   # vermilion
        (1.00, 0.60, 0.15),   # tangerine
        (1.00, 0.85, 0.40),   # marigold
        (1.00, 0.97, 0.85),   # cream
    ],
    "acid": [
        (0.05, 0.15, 0.05),   # near-black green
        (0.10, 0.55, 0.15),   # green
        (0.55, 0.90, 0.10),   # chartreuse
        (0.95, 0.90, 0.05),   # acid yellow
        (0.95, 0.40, 0.70),   # bubblegum pink
        (1.00, 0.95, 1.00),   # pale lilac white
    ],
}

DEFAULT_GRID_PALETTES = ("warhol", "electric", "sunset", "acid")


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


def _validate_levels(levels):
    if not isinstance(levels, (int, np.integer)) \
            or isinstance(levels, bool) or not 2 <= levels <= 16:
        raise ValueError(
            f"levels must be an integer in [2, 16], got {levels!r}")
    return int(levels)


def _palette_stops(palette):
    """Validate ``palette`` and return its stops as an Nx3 array."""
    if isinstance(palette, str):
        if palette not in PALETTES:
            raise ValueError(
                f"unknown palette {palette!r}; choose one of "
                f"{sorted(PALETTES)} or pass a list of (r, g, b) colours")
        return np.array(PALETTES[palette], dtype=np.float64)
    try:
        stops = np.array([[float(c) for c in colour] for colour in palette],
                         dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(
            f"palette must be a palette name or a sequence of (r, g, b) "
            f"colours in [0, 1], got {palette!r}") from None
    if stops.ndim != 2 or stops.shape[1] != 3 or len(stops) < 2:
        raise ValueError(
            f"custom palette needs at least 2 (r, g, b) colours, "
            f"got shape {stops.shape}")
    if not np.all(np.isfinite(stops)) \
            or stops.min() < 0.0 or stops.max() > 1.0:
        raise ValueError("palette colours must be finite and lie in [0, 1]")
    return stops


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


def resolve_palette(palette="warhol", levels=4):
    """The ``levels`` band colours for ``palette``, darkest first.

    Returns a ``levels`` x 3 float array in [0, 1].  The palette stops
    are interpolated evenly, so the first and last colours are always
    the palette's own darkest and lightest stops.
    """
    levels = _validate_levels(levels)
    stops = _palette_stops(palette)
    positions = np.linspace(0.0, 1.0, levels)
    stop_positions = np.linspace(0.0, 1.0, len(stops))
    return np.stack([np.interp(positions, stop_positions, stops[:, c])
                     for c in range(3)], axis=1)


def luminance_bands(image, levels=4):
    """HxW integer band index in [0, levels) for each pixel's luminance."""
    rgb, _ = _validate_image(image)
    levels = _validate_levels(levels)
    luminance = rgb @ _LUMINANCE_WEIGHTS
    # Epsilon keeps exact band boundaries (e.g. 0.25 at levels=4) in
    # the upper band despite floating-point rounding of the weights.
    return np.minimum((luminance * levels + 1e-9).astype(int), levels - 1)


def apply_pop_art(image, levels=4, palette="warhol"):
    """HxWx3 pop-art rendering: luminance bands repainted by ``palette``."""
    rgb, was_uint8 = _validate_image(image)
    colours = resolve_palette(palette, levels)
    bands = luminance_bands(rgb, levels=levels)
    out = colours[bands]
    if was_uint8:
        return np.round(out * 255.0).astype(np.uint8)
    return out


def pop_art_grid(image, levels=4, palettes=None):
    """2H x 2W Warhol panel grid: the image in four different palettes.

    ``palettes`` is a sequence of exactly four palette names or custom
    palettes (default: warhol, electric, sunset, acid), laid out
    row-major.
    """
    if palettes is None:
        palettes = DEFAULT_GRID_PALETTES
    if isinstance(palettes, str):
        raise ValueError(
            "palettes must be a sequence of four palettes, not a "
            f"single palette name, got {palettes!r}")
    try:
        palettes = list(palettes)
    except TypeError:
        raise ValueError(
            f"palettes must be a sequence of four palettes, "
            f"got {palettes!r}") from None
    if len(palettes) != 4:
        raise ValueError(
            f"pop_art_grid needs exactly 4 palettes, got {len(palettes)}")
    rgb, was_uint8 = _validate_image(image)
    panels = [apply_pop_art(rgb, levels=levels, palette=p)
              for p in palettes]
    top = np.concatenate([panels[0], panels[1]], axis=1)
    bottom = np.concatenate([panels[2], panels[3]], axis=1)
    out = np.concatenate([top, bottom], axis=0)
    if was_uint8:
        return np.round(out * 255.0).astype(np.uint8)
    return out


def unique_colours(rendered):
    """Number of distinct RGB colours in a rendered pop-art image."""
    rgb, _ = _validate_image(rendered)
    return len(np.unique(rgb.reshape(-1, 3), axis=0))
