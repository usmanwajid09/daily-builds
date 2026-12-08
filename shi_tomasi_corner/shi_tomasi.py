"""Shi-Tomasi corner detection (good features to track), numpy only.

For each pixel the structure tensor M = [[Sxx, Sxy], [Sxy, Syy]] is built
from Sobel gradients summed over a block. The corner score is the smaller
eigenvalue of M: it is large only when intensity changes strongly in *both*
directions (a corner), small on an edge, and ~0 in a flat region. Corners
are pixels whose score exceeds ``quality_level * max_score``, thinned by
greedy non-maximum suppression enforcing ``min_distance``.
"""

import numpy as np


def _validate_image(image):
    if isinstance(image, (bool, str)) or image is None:
        raise ValueError("image must be a numeric numpy array")
    arr = np.asarray(image, dtype=np.float64) if not isinstance(image, np.ndarray) or image.dtype != object else None
    if arr is None or arr.dtype == object:
        raise ValueError("image must be a numeric numpy array")
    if arr.ndim == 3:
        if arr.shape[2] != 3:
            raise ValueError(f"RGB image must have 3 channels, got shape {arr.shape}")
        arr = arr @ np.array([0.299, 0.587, 0.114])
    elif arr.ndim != 2:
        raise ValueError(f"image must be 2D grayscale or (H, W, 3) RGB, got shape {arr.shape}")
    if arr.size == 0 or min(arr.shape) < 3:
        raise ValueError(f"image must be at least 3x3, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    return arr


def _check_number(name, value, lo, hi, lo_inclusive=True):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    v = float(value)
    if not np.isfinite(v) or v < lo or v > hi or (not lo_inclusive and v == lo):
        raise ValueError(f"{name} must be in {'[' if lo_inclusive else '('}{lo}, {hi}], got {value!r}")
    return v


def _check_int(name, value, lo):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if int(value) < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value!r}")
    return int(value)


def sobel_gradients(image):
    """Return (gx, gy) Sobel gradients of a grayscale/RGB image."""
    img = _validate_image(image)
    p = np.pad(img, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]
          - p[:-2, :-2] - 2 * p[1:-1, :-2] - p[2:, :-2]) / 8.0
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]
          - p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:]) / 8.0
    return gx, gy


def _box_sum(arr, block_size):
    """Sum over a block_size x block_size window centred on each pixel."""
    r = block_size // 2
    p = np.pad(arr, r, mode="edge")
    # Integral image for O(1) window sums.
    integral = np.zeros((p.shape[0] + 1, p.shape[1] + 1))
    integral[1:, 1:] = np.cumsum(np.cumsum(p, axis=0), axis=1)
    h, w = arr.shape
    b = block_size
    return (integral[b:b + h, b:b + w] - integral[:h, b:b + w]
            - integral[b:b + h, :w] + integral[:h, :w])


def corner_response(image, block_size=3):
    """Minimum-eigenvalue Shi-Tomasi response map, same shape as image."""
    block_size = _check_int("block_size", block_size, 1)
    if block_size % 2 == 0:
        raise ValueError(f"block_size must be odd, got {block_size}")
    gx, gy = sobel_gradients(image)
    sxx = _box_sum(gx * gx, block_size)
    syy = _box_sum(gy * gy, block_size)
    sxy = _box_sum(gx * gy, block_size)
    half_trace = 0.5 * (sxx + syy)
    disc = np.sqrt(np.maximum(0.0, 0.25 * (sxx - syy) ** 2 + sxy ** 2))
    return half_trace - disc  # smaller eigenvalue


def detect_corners(image, max_corners=100, quality_level=0.01,
                   min_distance=5.0, block_size=3):
    """Detect corners; return (N, 3) float array of (row, col, score).

    Sorted by descending score. ``quality_level`` is relative to the
    strongest response; ``min_distance`` is enforced greedily (NMS).
    A flat image returns an empty (0, 3) array.
    """
    max_corners = _check_int("max_corners", max_corners, 1)
    quality_level = _check_number("quality_level", quality_level, 0.0, 1.0, lo_inclusive=False)
    min_distance = _check_number("min_distance", min_distance, 0.0, float("inf") if False else 1e9)
    response = corner_response(image, block_size=block_size)
    peak = response.max()
    if peak <= 0:
        return np.empty((0, 3), dtype=np.float64)
    rows, cols = np.nonzero(response >= quality_level * peak)
    scores = response[rows, cols]
    order = np.argsort(-scores, kind="stable")
    kept = []
    for idx in order:
        r, c, s = float(rows[idx]), float(cols[idx]), float(scores[idx])
        if all((r - kr) ** 2 + (c - kc) ** 2 >= min_distance ** 2 for kr, kc, _ in kept):
            kept.append((r, c, s))
            if len(kept) >= max_corners:
                break
    return np.array(kept, dtype=np.float64).reshape(-1, 3)
