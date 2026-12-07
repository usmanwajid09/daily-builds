"""Document dewarping for a column-wise curl model (numpy only).

A page curling away from a scanner displaces each column vertically
by an amount ``d(x)`` that varies smoothly across the page.  This
module models exactly that: warping samples
``warped[y, x] = flat[y - d(x), x]`` (content shifted down by
``d(x)``), and dewarping applies the inverse mapping
``dewarped[y, x] = warped[y + d(x), x]`` with bilinear (here purely
vertical) interpolation.  Given the true displacement profile the
flat page is recovered up to interpolation error; in a real system
``d(x)`` would be estimated from detected text lines.
"""

import numpy as np


def _validate_image(image):
    arr = np.asarray(image)
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] != 3):
        raise ValueError(f"image must be (H, W) or (H, W, 3), got shape {arr.shape}")
    if arr.size == 0 or 0 in arr.shape:
        raise ValueError("image must be non-empty")
    img = arr.astype(np.float64)
    if not np.all(np.isfinite(img)):
        raise ValueError("image must contain only finite values")
    return arr, img


def displacement_profile(width, amplitude=18.0, kind="sine"):
    """Vertical displacement ``d(x)`` for each of ``width`` columns.

    ``sine``: ``amplitude * sin(pi * x / (width-1))`` -- zero at both
    edges, maximum in the middle (page bulging towards the scanner).
    ``quadratic``: ``amplitude * ((2x/(width-1)) - 1)**2`` -- edges
    displaced, centre flat (page curling up at both sides).
    """
    if not isinstance(width, (int, np.integer)) or width < 2:
        raise ValueError("width must be an integer >= 2")
    if not np.isfinite(amplitude):
        raise ValueError("amplitude must be finite")
    if kind not in ("sine", "quadratic"):
        raise ValueError(f"kind must be 'sine' or 'quadratic', got {kind!r}")
    t = np.linspace(0.0, 1.0, width)
    if kind == "sine":
        return amplitude * np.sin(np.pi * t)
    return amplitude * (2.0 * t - 1.0) ** 2


def _validate_displacement(displacement, width):
    d = np.asarray(displacement, dtype=np.float64)
    if d.shape != (width,):
        raise ValueError(f"displacement must have shape ({width},), got {d.shape}")
    if not np.all(np.isfinite(d)):
        raise ValueError("displacement must contain only finite values")
    return d


def _shift_columns(img, displacement, sign, fill):
    h, w = img.shape[:2]
    yy = np.arange(h, dtype=np.float64)[:, None]
    src_y = yy + sign * displacement[None, :]
    y0 = np.floor(src_y).astype(np.int64)
    fy = src_y - y0
    if img.ndim == 3:
        fy = fy[:, :, None]
    out = np.full(img.shape, float(fill), dtype=np.float64)
    for offset, weight in ((0, 1.0 - fy), (1, fy)):
        ys = y0 + offset
        inside = (ys >= 0) & (ys < h)
        sampled = img[np.clip(ys, 0, h - 1), np.arange(w)[None, :]]
        if img.ndim == 3:
            inside = inside[:, :, None]
        out += weight * (np.where(inside, sampled, fill) - fill)
    return out


def _finish(original, result):
    if original.dtype == np.uint8:
        return np.clip(np.round(result), 0, 255).astype(np.uint8)
    return result


def warp_document(image, displacement, fill=255.0):
    """Curl a flat document: ``warped[y, x] = image[y - d(x), x]``."""
    arr, img = _validate_image(image)
    if not np.isfinite(fill):
        raise ValueError("fill must be finite")
    d = _validate_displacement(displacement, img.shape[1])
    return _finish(arr, _shift_columns(img, d, sign=-1.0, fill=fill))


def dewarp_document(image, displacement, fill=255.0):
    """Undo :func:`warp_document`: ``dewarped[y, x] = image[y + d(x), x]``."""
    arr, img = _validate_image(image)
    if not np.isfinite(fill):
        raise ValueError("fill must be finite")
    d = _validate_displacement(displacement, img.shape[1])
    return _finish(arr, _shift_columns(img, d, sign=+1.0, fill=fill))


def make_document(height=160, width=200):
    """Synthetic flat document (uint8): title bar and text-like lines
    of word segments on white paper."""
    if not isinstance(height, (int, np.integer)) or height < 32:
        raise ValueError("height must be an integer >= 32")
    if not isinstance(width, (int, np.integer)) or width < 32:
        raise ValueError("width must be an integer >= 32")
    img = np.full((height, width), 255, dtype=np.uint8)
    img[10:18, width // 4: 3 * width // 4] = 30  # title
    rng = np.random.default_rng(0)
    y = 30
    while y + 5 < height - 8:
        x = 16
        while x < width - 30:
            word = int(rng.integers(14, 34))
            img[y: y + 5, x: min(x + word, width - 16)] = 40
            x += word + 8
        y += 14
    return img


def mean_absolute_error(image_a, image_b):
    """Mean absolute per-pixel difference between two equal-shape images."""
    a, b = np.asarray(image_a, dtype=np.float64), np.asarray(image_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"images must have equal non-empty shapes, got {a.shape} and {b.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("images must contain only finite values")
    return float(np.mean(np.abs(a - b)))
