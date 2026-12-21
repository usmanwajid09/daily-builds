"""Halftone dot-screen filter for images (numpy only).

Classic newspaper halftoning: the image is divided into a grid of
square cells (``cell_size`` pixels across).  Each cell gets one
circular ink dot at its centre whose *area* matches the cell's mean
darkness::

    pi * r**2 / cell_size**2 = darkness
    r = cell_size * sqrt(darkness / pi)

Pixels inside the dot become black, the rest white, so the output is
purely binary yet its local mean tracks the original tone — light
areas get pin-prick dots, shadows get fat dots that nearly merge.

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1].  Output is always HxW grayscale, binary, mirroring the input
kind (uint8 in, uint8 out with values 0/255; float in, 0.0/1.0 out).
"""
import numpy as np

_LUMINANCE_WEIGHTS = np.array([0.299, 0.587, 0.114])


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


def _validate_cell_size(cell_size):
    if not isinstance(cell_size, (int, np.integer)) \
            or isinstance(cell_size, bool) or not 2 <= cell_size <= 64:
        raise ValueError(
            f"cell_size must be an integer in [2, 64], got {cell_size!r}")
    return int(cell_size)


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


def dot_radius(darkness, cell_size=6):
    """Radius of the ink dot for a cell of mean ``darkness`` in [0, 1].

    Chosen so the dot's area fraction equals the darkness:
    ``pi * r**2 / cell_size**2 == darkness``.
    """
    cell_size = _validate_cell_size(cell_size)
    if not isinstance(darkness, (int, float, np.floating)) \
            or isinstance(darkness, bool) or not np.isfinite(darkness) \
            or not 0.0 <= darkness <= 1.0:
        raise ValueError(f"darkness must lie in [0, 1], got {darkness!r}")
    return float(cell_size * np.sqrt(float(darkness) / np.pi))


def cell_darkness(gray, cell_size=6):
    """Mean darkness of each halftone cell, as a 2D array.

    Edge cells may be smaller than ``cell_size`` when the image size
    is not a multiple of it; their mean is over the pixels present.
    """
    arr, _ = _validate_image(gray)
    cell_size = _validate_cell_size(cell_size)
    height, width = arr.shape
    rows = (height + cell_size - 1) // cell_size
    cols = (width + cell_size - 1) // cell_size
    darkness = np.empty((rows, cols), dtype=np.float64)
    for i in range(rows):
        for j in range(cols):
            block = arr[i * cell_size:(i + 1) * cell_size,
                        j * cell_size:(j + 1) * cell_size]
            darkness[i, j] = 1.0 - block.mean()
    return darkness


def apply_halftone(image, cell_size=6):
    """Binary HxW halftone rendering of ``image``.

    Each ``cell_size`` square gets a centred ink dot whose area
    fraction equals the cell's mean darkness, so the output mean
    approximately preserves the input mean.
    """
    gray, was_uint8 = _validate_image(image)
    cell_size = _validate_cell_size(cell_size)
    height, width = gray.shape
    darkness = cell_darkness(gray, cell_size=cell_size)
    yy, xx = np.mgrid[0:height, 0:width]
    cell_row = np.minimum(yy // cell_size, darkness.shape[0] - 1)
    cell_col = np.minimum(xx // cell_size, darkness.shape[1] - 1)
    # Centre of each pixel's own cell (edge cells use their real extent).
    row_start = cell_row * cell_size
    row_end = np.minimum(row_start + cell_size, height)
    col_start = cell_col * cell_size
    col_end = np.minimum(col_start + cell_size, width)
    centre_y = (row_start + row_end - 1) / 2.0
    centre_x = (col_start + col_end - 1) / 2.0
    radius = cell_size * np.sqrt(darkness[cell_row, cell_col] / np.pi)
    dist2 = (yy - centre_y) ** 2 + (xx - centre_x) ** 2
    out = np.where(dist2 <= radius ** 2, 0.0, 1.0)
    if was_uint8:
        return (out * 255.0).astype(np.uint8)
    return out


def ink_coverage(halftone):
    """Fraction of black (ink) pixels in a binary halftone image."""
    arr = np.asarray(halftone)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(
            f"expected a non-empty HxW image, got shape {arr.shape}")
    if arr.dtype == np.uint8:
        return float(np.mean(arr < 128))
    if np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
        if not np.all(np.isfinite(arr)) or arr.min() < 0.0 or arr.max() > 1.0:
            raise ValueError("image values must be finite and lie in [0, 1]")
        return float(np.mean(arr < 0.5))
    raise ValueError(f"image dtype {arr.dtype} is not supported")
