"""Pointillism filter for images (numpy only).

The image is re-rendered the way Seurat painted: as a field of small,
separate coloured dots on a paper background, letting the eye blend
them back into tones.  Dot centres sit on a regular grid
(``dot_spacing`` pixels apart) displaced by a seeded random jitter, so
the layout is organic but reproducible.  Each dot takes the mean
colour of its grid cell, and its radius grows with the cell's darkness
(light cells get small dots with more paper showing through, which
lightens them further; dark cells get fat dots that nearly merge).

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1].  Output is always HxWx3 RGB (dots are coloured even for a
grayscale input), mirroring the input kind (uint8 in, uint8 out).
"""
import numpy as np

_LUMINANCE_WEIGHTS = np.array([0.299, 0.587, 0.114])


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


def _validate_dot_spacing(dot_spacing):
    if not isinstance(dot_spacing, (int, np.integer)) \
            or isinstance(dot_spacing, bool) \
            or not 2 <= dot_spacing <= 64:
        raise ValueError(
            f"dot_spacing must be an integer in [2, 64], "
            f"got {dot_spacing!r}")
    return int(dot_spacing)


def _validate_radius(radius, dot_spacing):
    if radius is None:
        return 0.45 * dot_spacing
    if not isinstance(radius, (int, float, np.floating)) \
            or isinstance(radius, bool) or not np.isfinite(radius) \
            or not 0.5 <= radius <= 64.0:
        raise ValueError(
            f"radius must lie in [0.5, 64] (or be None for the "
            f"default), got {radius!r}")
    return float(radius)


def _validate_jitter(jitter):
    if not isinstance(jitter, (int, float, np.floating)) \
            or isinstance(jitter, bool) or not np.isfinite(jitter) \
            or not 0.0 <= jitter <= 1.0:
        raise ValueError(
            f"jitter must lie in [0, 1] (fraction of dot_spacing), "
            f"got {jitter!r}")
    return float(jitter)


def _validate_seed(seed):
    if not isinstance(seed, (int, np.integer)) \
            or isinstance(seed, bool) or seed < 0:
        raise ValueError(
            f"seed must be a non-negative integer, got {seed!r}")
    return int(seed)


def _validate_paper(paper):
    if isinstance(paper, (int, float, np.floating)) \
            and not isinstance(paper, bool):
        paper = (paper, paper, paper)
    try:
        values = tuple(float(v) for v in paper)
    except (TypeError, ValueError):
        raise ValueError(
            f"paper must be a gray level or an (r, g, b) tuple in "
            f"[0, 1], got {paper!r}") from None
    if len(values) != 3 or not all(np.isfinite(v) and 0.0 <= v <= 1.0
                                   for v in values):
        raise ValueError(
            f"paper must be a gray level or an (r, g, b) tuple in "
            f"[0, 1], got {paper!r}")
    return np.array(values, dtype=np.float64)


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


def sample_dots(image, dot_spacing=6, radius=None, jitter=0.5, seed=0):
    """Sample the pointillist dots for ``image`` without painting them.

    Returns ``(centers, colours, radii)``: an Nx2 array of (y, x) dot
    centres on a jittered grid, an Nx3 array of each dot's colour (the
    mean colour of its grid cell) and an N array of dot radii, scaled
    by cell darkness between 55% and 100% of ``radius`` (default
    ``0.45 * dot_spacing``).
    """
    rgb, _ = _validate_image(image)
    dot_spacing = _validate_dot_spacing(dot_spacing)
    radius = _validate_radius(radius, dot_spacing)
    jitter = _validate_jitter(jitter)
    seed = _validate_seed(seed)
    height, width = rgb.shape[:2]
    rows = (height + dot_spacing - 1) // dot_spacing
    cols = (width + dot_spacing - 1) // dot_spacing
    rng = np.random.default_rng(seed)
    centers = np.empty((rows * cols, 2), dtype=np.float64)
    colours = np.empty((rows * cols, 3), dtype=np.float64)
    radii = np.empty(rows * cols, dtype=np.float64)
    k = 0
    for i in range(rows):
        for j in range(cols):
            y0, y1 = i * dot_spacing, min((i + 1) * dot_spacing, height)
            x0, x1 = j * dot_spacing, min((j + 1) * dot_spacing, width)
            block = rgb[y0:y1, x0:x1]
            colour = block.mean(axis=(0, 1))
            darkness = 1.0 - float(colour @ _LUMINANCE_WEIGHTS)
            cy = (y0 + y1 - 1) / 2.0
            cx = (x0 + x1 - 1) / 2.0
            if jitter > 0.0:
                offset = rng.uniform(-0.5, 0.5, size=2) * jitter \
                    * dot_spacing
                cy = float(np.clip(cy + offset[0], 0.0, height - 1.0))
                cx = float(np.clip(cx + offset[1], 0.0, width - 1.0))
            centers[k] = (cy, cx)
            colours[k] = colour
            radii[k] = radius * (0.55 + 0.45 * darkness)
            k += 1
    return centers, colours, radii


def apply_pointillism(image, dot_spacing=6, radius=None, jitter=0.5,
                      seed=0, paper=(1.0, 1.0, 1.0)):
    """HxWx3 pointillist rendering of ``image`` on a ``paper`` ground.

    Dots are painted in grid order, so a later dot may overlap an
    earlier one where jitter has pushed them together.
    """
    rgb, was_uint8 = _validate_image(image)
    paper_rgb = _validate_paper(paper)
    centers, colours, radii = sample_dots(
        rgb, dot_spacing=dot_spacing, radius=radius, jitter=jitter,
        seed=seed)
    height, width = rgb.shape[:2]
    out = np.tile(paper_rgb, (height, width, 1))
    for (cy, cx), colour, r in zip(centers, colours, radii):
        y0 = max(0, int(np.floor(cy - r)))
        y1 = min(height, int(np.ceil(cy + r)) + 1)
        x0 = max(0, int(np.floor(cx - r)))
        x1 = min(width, int(np.ceil(cx + r)) + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        out[y0:y1, x0:x1][disc] = colour
    out = np.clip(out, 0.0, 1.0)
    if was_uint8:
        return np.round(out * 255.0).astype(np.uint8)
    return out


def paper_coverage(rendered, paper=(1.0, 1.0, 1.0)):
    """Fraction of pixels still showing the bare ``paper`` colour."""
    rgb, was_uint8 = _validate_image(rendered)
    paper_rgb = _validate_paper(paper)
    if was_uint8:
        paper_rgb = np.round(paper_rgb * 255.0) / 255.0
    return float(np.mean(np.all(np.isclose(rgb, paper_rgb), axis=2)))
