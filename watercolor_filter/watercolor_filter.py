"""Watercolor filter for images (numpy only).

Three ingredients turn a photo-like image into a loose watercolor:

1. **Edge-preserving smoothing** — a few bilateral-style iterations:
   each pixel is averaged with its four neighbours, but neighbours
   whose colour differs a lot get almost no weight, so washes flatten
   while edges stay put (``sigma_color`` sets "a lot").
2. **Edge darkening** — pigment pools along edges in real watercolor,
   so pixels near a strong luminance gradient are darkened by up to
   ``edge_strength``.
3. **Colour quantisation + paper texture** — every channel is
   snapped to ``levels`` evenly spaced values (flat pigment washes,
   far fewer unique colours), then a whisper of discrete seeded
   grain is added for the paper feel.

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1].  Output has the same shape as the input, mirroring its kind
(uint8 in, uint8 out; float in, float64 in [0, 1] out).  The paper
texture is seeded, so results are deterministic.
"""
import numpy as np

_LUMINANCE_WEIGHTS = np.array([0.299, 0.587, 0.114])


def _validate_image(image):
    """Return ``(float_array_in_[0,1], was_uint8)`` or raise ValueError."""
    arr = np.asarray(image)
    if not ((arr.ndim == 3 and arr.shape[2] == 3) or arr.ndim == 2):
        raise ValueError(
            f"expected an HxW grayscale or HxWx3 RGB image, "
            f"got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if arr.dtype == np.uint8:
        return arr.astype(np.float64) / 255.0, True
    if np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("image contains non-finite values (NaN or inf)")
        if arr.min() < 0.0 or arr.max() > 1.0:
            raise ValueError(
                f"float image values must lie in [0, 1], got range "
                f"[{arr.min():.4g}, {arr.max():.4g}]")
        return arr, False
    raise ValueError(
        f"image dtype {arr.dtype} is not supported; "
        "use uint8 in [0, 255] or float in [0, 1]")


def _validate_int(name, value, low, high):
    if not isinstance(value, (int, np.integer)) \
            or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(
            f"{name} must be an integer in [{low}, {high}], got {value!r}")
    return int(value)


def _validate_float(name, value, low, high, low_open=False):
    if not isinstance(value, (int, float, np.floating)) \
            or isinstance(value, bool) or not np.isfinite(value) \
            or value > high or (value <= low if low_open else value < low):
        bracket = "(" if low_open else "["
        raise ValueError(
            f"{name} must lie in {bracket}{low}, {high}], got {value!r}")
    return float(value)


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


def quantize_colors(image, levels=7):
    """Snap every channel to ``levels`` evenly spaced values in [0, 1]."""
    arr, _ = _validate_image(image)
    levels = _validate_int("levels", levels, 2, 256)
    return np.rint(arr * (levels - 1)) / (levels - 1)


def unique_colour_count(image):
    """Number of distinct colours (distinct grey values if HxW)."""
    arr, _ = _validate_image(image)
    if arr.ndim == 2:
        return int(len(np.unique(arr)))
    return int(len(np.unique(arr.reshape(-1, 3), axis=0)))


def _bilateral_smooth(arr, iterations, sigma_color):
    """Bilateral-style smoothing with 4-neighbour range weights."""
    work = arr[:, :, None] if arr.ndim == 2 else arr
    for _ in range(iterations):
        padded = np.pad(work, ((1, 1), (1, 1), (0, 0)), mode="edge")
        centre = padded[1:-1, 1:-1]
        total = centre.copy()          # centre weight 1
        weight_sum = np.ones(centre.shape[:2])
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbour = padded[1 + dy:1 + dy + centre.shape[0],
                               1 + dx:1 + dx + centre.shape[1]]
            diff2 = np.sum((neighbour - centre) ** 2, axis=2)
            weight = np.exp(-diff2 / (2.0 * sigma_color ** 2))
            total += weight[:, :, None] * neighbour
            weight_sum += weight
        work = total / weight_sum[:, :, None]
    return work[:, :, 0] if arr.ndim == 2 else work


def _edge_darkening_factor(arr, edge_strength):
    """Per-pixel multiplier in [1 - edge_strength, 1] from gradients."""
    gray = arr @ _LUMINANCE_WEIGHTS if arr.ndim == 3 else arr
    gy, gx = np.gradient(gray)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    # A gradient of ~0.25 per pixel counts as a full-strength edge.
    strength = np.clip(magnitude / 0.25, 0.0, 1.0)
    return 1.0 - edge_strength * strength


def apply_watercolor(image, iterations=4, levels=7, sigma_color=0.15,
                     edge_strength=0.35, texture=0.02, seed=0):
    """Watercolor version of ``image``, same shape as the input.

    Edge-preserving smoothing flattens washes, pigment darkens along
    edges by up to ``edge_strength``, quantisation to ``levels``
    values per channel cuts the palette, and seeded paper texture
    (amplitude ``texture``) adds grain.
    """
    arr, was_uint8 = _validate_image(image)
    iterations = _validate_int("iterations", iterations, 0, 50)
    levels = _validate_int("levels", levels, 2, 256)
    sigma_color = _validate_float("sigma_color", sigma_color, 0.0, 2.0,
                                  low_open=True)
    edge_strength = _validate_float("edge_strength", edge_strength, 0.0, 1.0)
    texture = _validate_float("texture", texture, 0.0, 0.25)
    if not isinstance(seed, (int, np.integer)) \
            or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

    smoothed = _bilateral_smooth(arr, iterations, sigma_color)
    if edge_strength > 0.0:
        factor = _edge_darkening_factor(smoothed, edge_strength)
        smoothed = smoothed * (factor[:, :, None] if arr.ndim == 3 else factor)
    out = quantize_colors(np.clip(smoothed, 0.0, 1.0), levels=levels)
    if texture > 0.0:
        # Discrete paper grain ({-texture, 0, +texture}) added after
        # quantisation, so it speckles the washes without exploding
        # the colour count the way continuous noise would.
        rng = np.random.default_rng(int(seed))
        grain = rng.choice((-1.0, 0.0, 1.0), size=smoothed.shape[:2]) * texture
        out = out + (grain[:, :, None] if arr.ndim == 3 else grain)
    out = np.clip(out, 0.0, 1.0)
    if was_uint8:
        return np.rint(out * 255.0).astype(np.uint8)
    return out
