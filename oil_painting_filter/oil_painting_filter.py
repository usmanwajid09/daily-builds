"""Oil-painting filter for RGB images (numpy only).

The classic oil-painting effect replaces each pixel with the average
colour of the most common intensity level in its neighbourhood:

1. Quantize every pixel's luminance into ``levels`` intensity bins.
2. In the ``(2*radius+1)`` square window around a pixel, find the
   bin with the most pixels (ties go to the darkest bin).
3. Output the mean colour of just the window pixels in that bin.

Flat regions become flat brush strokes, noise is swallowed by the
majority bin, yet strong edges survive because pixels from the other
side fall in a different bin and are excluded from the average --
unlike a plain blur, which mixes across the edge.

Images are HxWx3 arrays: either uint8 in [0, 255] or float in [0, 1].
The output mirrors the input kind.  Borders use edge replication.
"""
import numpy as np

_LUMINANCE_WEIGHTS = np.array([0.299, 0.587, 0.114])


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


def _validate_radius(radius):
    if not isinstance(radius, (int, np.integer)) \
            or isinstance(radius, bool) or not 1 <= radius <= 5:
        raise ValueError(
            f"radius must be an integer in [1, 5], got {radius!r}")
    return int(radius)


def _validate_levels(levels):
    if not isinstance(levels, (int, np.integer)) \
            or isinstance(levels, bool) or not 2 <= levels <= 32:
        raise ValueError(
            f"levels must be an integer in [2, 32], got {levels!r}")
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


def intensity_bins(image, levels=10):
    """HxW bin index in ``[0, levels)`` for each pixel's luminance."""
    image, _ = _validate_image(image)
    levels = _validate_levels(levels)
    luminance = np.clip(image @ _LUMINANCE_WEIGHTS, 0.0, 1.0)
    return np.minimum((luminance * levels).astype(np.int64), levels - 1)


def mean_gradient_magnitude(image):
    """Mean absolute neighbour difference (a roughness measure)."""
    image, _ = _validate_image(image)
    terms = []
    if image.shape[0] > 1:
        terms.append(np.abs(np.diff(image, axis=0)).mean())
    if image.shape[1] > 1:
        terms.append(np.abs(np.diff(image, axis=1)).mean())
    return float(np.mean(terms)) if terms else 0.0


def apply_oil_painting(image, radius=2, levels=10):
    """Oil-painting effect: majority-bin average in each window."""
    image, was_uint8 = _validate_image(image)
    radius = _validate_radius(radius)
    levels = _validate_levels(levels)
    bins = intensity_bins(image, levels=levels)
    padded_image = np.pad(image, ((radius, radius), (radius, radius), (0, 0)),
                          mode="edge")
    padded_bins = np.pad(bins, radius, mode="edge")
    height, width = bins.shape
    size = 2 * radius + 1
    out = np.empty_like(image)
    for y in range(height):
        for x in range(width):
            window_bins = padded_bins[y:y + size, x:x + size].ravel()
            dominant = int(np.argmax(np.bincount(window_bins,
                                                 minlength=levels)))
            window = padded_image[y:y + size, x:x + size].reshape(-1, 3)
            out[y, x] = window[window_bins == dominant].mean(axis=0)
    return _restore(out, was_uint8)
