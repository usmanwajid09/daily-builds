"""Stained-glass filter for images (numpy only).

The image is partitioned into Voronoi cells around ``n_cells``
seeded random points: every pixel belongs to its nearest seed point.
Each cell is filled with the mean colour of the original pixels it
covers — one flat pane of coloured glass — and pixels on a cell
border are painted dark, like the lead came that holds real stained
glass together (``lead_width`` controls how thick the leading is,
``lead_value`` its grey level).

The same ``seed`` always gives the same cells, so the effect is
fully deterministic.  With ``n_cells=1`` the whole image becomes its
mean colour with no lead lines.

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1].  Output has the same shape as the input, mirroring its kind
(uint8 in, uint8 out; float in, float64 in [0, 1] out).
"""
import numpy as np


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


def _validate_seed(seed):
    if not isinstance(seed, (int, np.integer)) \
            or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    return int(seed)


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
    image[disc] = (0.2, 0.25, 0.7)
    return image


def voronoi_labels(shape, n_cells=60, seed=0):
    """HxW label image: each pixel's nearest seeded point (0..n_cells-1).

    Seed points are drawn uniformly over the image with a seeded RNG,
    so the same ``seed`` reproduces the same partition.
    """
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(
            f"shape must be a positive (height, width), got {shape!r}")
    height, width = shape
    n_cells = _validate_int("n_cells", n_cells, 1, height * width)
    seed = _validate_seed(seed)
    rng = np.random.default_rng(seed)
    points_y = rng.uniform(0.0, height - 1, size=n_cells)
    points_x = rng.uniform(0.0, width - 1, size=n_cells)
    yy, xx = np.mgrid[0:height, 0:width]
    labels = np.empty((height, width), dtype=np.int64)
    # Row by row keeps the distance array at width x n_cells.
    for row in range(height):
        dist2 = (yy[row][:, None] - points_y[None, :]) ** 2 \
            + (xx[row][:, None] - points_x[None, :]) ** 2
        labels[row] = np.argmin(dist2, axis=1)
    return labels


def lead_mask(labels, lead_width=1):
    """Boolean mask of cell-border pixels (the lead lines).

    A pixel is on a border when a neighbour belongs to a different
    cell; ``lead_width`` thickens the lines by that many pixels
    (0 = no lead lines at all).
    """
    arr = np.asarray(labels)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(
            f"expected a non-empty HxW label image, got shape {arr.shape}")
    lead_width = _validate_int("lead_width", lead_width, 0, 8)
    # One pixel wide: mark only the left/top pixel of each border
    # crossing, not both sides, so the leading stays a thin line.
    border = np.zeros(arr.shape, dtype=bool)
    border[:, :-1] |= arr[:, :-1] != arr[:, 1:]
    border[:-1, :] |= arr[:-1, :] != arr[1:, :]
    mask = border.copy()
    for _ in range(lead_width - 1):
        grown = mask.copy()
        grown[:, :-1] |= mask[:, 1:]
        grown[:, 1:] |= mask[:, :-1]
        grown[:-1, :] |= mask[1:, :]
        grown[1:, :] |= mask[:-1, :]
        mask = grown
    return mask if lead_width > 0 else np.zeros(arr.shape, dtype=bool)


def unique_colour_count(image):
    """Number of distinct colours (distinct grey values if HxW)."""
    arr, _ = _validate_image(image)
    if arr.ndim == 2:
        return int(len(np.unique(arr)))
    return int(len(np.unique(arr.reshape(-1, 3), axis=0)))


def apply_stained_glass(image, n_cells=60, seed=0, lead_width=1,
                        lead_value=0.05):
    """Stained-glass version of ``image``, same shape as the input.

    Each Voronoi cell is filled with its mean colour and cell
    borders are painted ``lead_value`` grey (dark leading).
    """
    arr, was_uint8 = _validate_image(image)
    lead_width = _validate_int("lead_width", lead_width, 0, 8)
    if not isinstance(lead_value, (int, float, np.floating)) \
            or isinstance(lead_value, bool) or not np.isfinite(lead_value) \
            or not 0.0 <= lead_value <= 1.0:
        raise ValueError(f"lead_value must lie in [0, 1], got {lead_value!r}")
    height, width = arr.shape[:2]
    labels = voronoi_labels((height, width), n_cells=n_cells, seed=seed)
    flat_labels = labels.ravel()
    counts = np.bincount(flat_labels, minlength=int(labels.max()) + 1)
    counts = np.maximum(counts, 1)  # a seed may win no pixels
    if arr.ndim == 3:
        means = np.stack([
            np.bincount(flat_labels, weights=arr[:, :, c].ravel(),
                        minlength=len(counts)) / counts
            for c in range(3)], axis=1)
        out = means[labels]
    else:
        means = np.bincount(flat_labels, weights=arr.ravel(),
                            minlength=len(counts)) / counts
        out = means[labels]
    # Round away floating-point dust so equal pane means (e.g. from a
    # flat image) are exactly equal colours, not near-duplicates.
    out = np.round(out, 10)
    mask = lead_mask(labels, lead_width=lead_width)
    if mask.any():
        out[mask] = float(lead_value)
    out = np.clip(out, 0.0, 1.0)
    if was_uint8:
        return np.rint(out * 255.0).astype(np.uint8)
    return out
