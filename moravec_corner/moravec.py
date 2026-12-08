"""Moravec corner detector, numpy only.

For each pixel, a small window is shifted in 8 directions (4 if
``directions=4``) and the sum of squared differences (SSD) between the
window and its shifted copy is computed. The Moravec response is the
*minimum* SSD over all shifts: large only at a corner (every shift looks
different), small on an edge (shifting along the edge changes nothing)
and zero in a flat region. Corners pass a relative threshold and greedy
non-maximum suppression enforcing ``min_distance``.
"""

import numpy as np

_SHIFTS_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
_SHIFTS_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def _validate_image(image):
    if isinstance(image, (bool, str)) or image is None:
        raise ValueError("image must be a numeric numpy array")
    try:
        arr = np.asarray(image, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("image must be a numeric numpy array") from None
    if arr.ndim == 3:
        if arr.shape[2] != 3:
            raise ValueError(f"RGB image must have 3 channels, got shape {arr.shape}")
        arr = arr @ np.array([0.299, 0.587, 0.114])
    elif arr.ndim != 2:
        raise ValueError(f"image must be 2D grayscale or (H, W, 3) RGB, got shape {arr.shape}")
    if arr.size == 0 or min(arr.shape) < 5:
        raise ValueError(f"image must be at least 5x5, got shape {arr.shape}")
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


def _box_sum(arr, size):
    r = size // 2
    p = np.pad(arr, r, mode="edge")
    integral = np.zeros((p.shape[0] + 1, p.shape[1] + 1))
    integral[1:, 1:] = np.cumsum(np.cumsum(p, axis=0), axis=1)
    h, w = arr.shape
    return (integral[size:size + h, size:size + w] - integral[:h, size:size + w]
            - integral[size:size + h, :w] + integral[:h, :w])


def moravec_response(image, window_size=3, directions=8):
    """Minimum-SSD Moravec response map, same shape as the image."""
    window_size = _check_int("window_size", window_size, 1)
    if window_size % 2 == 0:
        raise ValueError(f"window_size must be odd, got {window_size}")
    if directions not in (4, 8):
        raise ValueError(f"directions must be 4 or 8, got {directions!r}")
    img = _validate_image(image)
    shifts = _SHIFTS_8 if directions == 8 else _SHIFTS_4
    response = None
    for dr, dc in shifts:
        shifted = np.roll(np.roll(img, dr, axis=0), dc, axis=1)
        # Fix wrapped borders by replicating the nearest valid row/col.
        if dr == 1:
            shifted[0, :] = img[0, :]
        elif dr == -1:
            shifted[-1, :] = img[-1, :]
        if dc == 1:
            shifted[:, 0] = img[:, 0]
        elif dc == -1:
            shifted[:, -1] = img[:, -1]
        ssd = _box_sum((img - shifted) ** 2, window_size)
        response = ssd if response is None else np.minimum(response, ssd)
    return response


def detect_corners(image, max_corners=100, quality_level=0.01,
                   min_distance=5.0, window_size=3, directions=8):
    """Detect corners; return (N, 3) float array of (row, col, score).

    Sorted by descending score, greedily thinned to ``min_distance``.
    A flat image returns an empty (0, 3) array.
    """
    max_corners = _check_int("max_corners", max_corners, 1)
    quality_level = _check_number("quality_level", quality_level, 0.0, 1.0, lo_inclusive=False)
    min_distance = _check_number("min_distance", min_distance, 0.0, 1e9)
    response = moravec_response(image, window_size=window_size, directions=directions)
    peak = response.max()
    if peak <= 0:
        return np.empty((0, 3), dtype=np.float64)
    rows, cols = np.nonzero(response >= quality_level * peak)
    scores = response[rows, cols]
    kept = []
    for idx in np.argsort(-scores, kind="stable"):
        r, c, s = float(rows[idx]), float(cols[idx]), float(scores[idx])
        if all((r - kr) ** 2 + (c - kc) ** 2 >= min_distance ** 2 for kr, kc, _ in kept):
            kept.append((r, c, s))
            if len(kept) >= max_corners:
                break
    return np.array(kept, dtype=np.float64).reshape(-1, 3)
