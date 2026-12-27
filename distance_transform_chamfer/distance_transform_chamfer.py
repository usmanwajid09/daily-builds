"""Chamfer distance transform of a binary image (numpy only).

Input is a 2-D binary image: any non-zero value is foreground, zero is
background. The transform gives, for every foreground pixel, an
approximation of the Euclidean distance to the nearest background pixel,
computed with the classic forward/backward two-pass chamfer algorithm.
Background pixels get distance 0.
"""
import numpy as np

def _as_binary(binary):
    a = np.asarray(binary)
    if a.ndim != 2 or a.size == 0:
        raise ValueError("binary image must be a non-empty 2-D array")
    return a != 0

def chamfer_distance_transform(binary, orthogonal=1.0, diagonal=None):
    """Two-pass chamfer distance to the nearest background pixel.

    ``orthogonal``/``diagonal`` are the step costs (default 1 and sqrt(2)).
    Raises ValueError if there is no background pixel to measure to.
    """
    fg = _as_binary(binary)
    if orthogonal <= 0:
        raise ValueError("orthogonal weight must be positive")
    if diagonal is None:
        diagonal = orthogonal * np.sqrt(2.0)
    if diagonal <= 0:
        raise ValueError("diagonal weight must be positive")
    if fg.all():
        raise ValueError("binary image has no background pixel")
    inf = float(fg.shape[0] + fg.shape[1]) * max(orthogonal, diagonal) + 1.0
    d = np.where(fg, inf, 0.0)
    h, w = d.shape
    # forward pass: neighbours already visited (top row + left)
    for i in range(h):
        for j in range(w):
            if d[i, j] == 0:
                continue
            best = d[i, j]
            if i > 0:
                best = min(best, d[i - 1, j] + orthogonal)
                if j > 0:
                    best = min(best, d[i - 1, j - 1] + diagonal)
                if j < w - 1:
                    best = min(best, d[i - 1, j + 1] + diagonal)
            if j > 0:
                best = min(best, d[i, j - 1] + orthogonal)
            d[i, j] = best
    # backward pass: remaining neighbours (bottom row + right)
    for i in range(h - 1, -1, -1):
        for j in range(w - 1, -1, -1):
            if d[i, j] == 0:
                continue
            best = d[i, j]
            if i < h - 1:
                best = min(best, d[i + 1, j] + orthogonal)
                if j > 0:
                    best = min(best, d[i + 1, j - 1] + diagonal)
                if j < w - 1:
                    best = min(best, d[i + 1, j + 1] + diagonal)
            if j < w - 1:
                best = min(best, d[i, j + 1] + orthogonal)
            d[i, j] = best
    return d

distance_transform = chamfer_distance_transform

def distance_stats(binary, distances=None):
    """Summary stats of foreground distances to the nearest background."""
    fg = _as_binary(binary)
    d = chamfer_distance_transform(fg) if distances is None else np.asarray(distances, float)
    if d.shape != fg.shape:
        raise ValueError("distances shape must match binary image shape")
    vals = d[fg]
    if vals.size == 0:
        return {"foreground_pixels": 0, "max_distance": 0.0, "mean_distance": 0.0,
                "median_distance": 0.0, "max_location": None}
    idx = np.unravel_index(np.argmax(np.where(fg, d, -1)), d.shape)
    return {"foreground_pixels": int(vals.size),
            "max_distance": float(vals.max()),
            "mean_distance": float(vals.mean()),
            "median_distance": float(np.median(vals)),
            "max_location": (int(idx[0]), int(idx[1]))}

def thickest_point(binary):
    """(row, col, distance) of the foreground pixel farthest from background."""
    fg = _as_binary(binary)
    if not fg.any():
        raise ValueError("binary image has no foreground pixel")
    d = chamfer_distance_transform(fg)
    idx = np.unravel_index(np.argmax(d), d.shape)
    return int(idx[0]), int(idx[1]), float(d[idx])
