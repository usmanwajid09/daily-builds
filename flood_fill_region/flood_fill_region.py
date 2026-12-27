"""Flood fill / region growing with tolerance (numpy only).

Images are float arrays in [0, 1], either grayscale (H, W) or colour
(H, W, 3); uint8 images are converted by /255. A pixel joins the region
when every channel differs from the *seed* pixel by at most ``tolerance``
(fixed-range region growing), reached via 4- or 8-connectivity.
"""
import numpy as np
from collections import deque

def _as_image(image):
    a = np.asarray(image)
    if a.ndim not in (2, 3) or a.size == 0 or (a.ndim == 3 and a.shape[2] not in (1, 3)):
        raise ValueError("image must be (H, W) or (H, W, 3) and non-empty")
    if a.dtype == np.uint8:
        return a.astype(float) / 255.0
    a = a.astype(float)
    if not np.all(np.isfinite(a)):
        raise ValueError("image must contain only finite values")
    if a.min() < 0.0 or a.max() > 1.0:
        raise ValueError("float image values must lie in [0, 1]")
    return a

def flood_fill(image, seed, tolerance=0.1, connectivity=4):
    """Return a boolean mask of the region grown from ``seed=(row, col)``."""
    img = _as_image(image)
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    if len(seed) != 2:
        raise ValueError("seed must be a (row, col) pair")
    sr, sc = int(seed[0]), int(seed[1])
    h, w = img.shape[:2]
    if not (0 <= sr < h and 0 <= sc < w):
        raise ValueError(f"seed {(sr, sc)} is outside image of shape {(h, w)}")
    ref = img[sr, sc]
    diff = np.max(np.abs(img - ref), axis=2) if img.ndim == 3 else np.abs(img - ref)
    similar = diff <= tolerance
    mask = np.zeros((h, w), dtype=bool)
    steps = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        steps += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    queue = deque([(sr, sc)])
    mask[sr, sc] = True
    while queue:
        r, c = queue.popleft()
        for dr, dc in steps:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not mask[nr, nc] and similar[nr, nc]:
                mask[nr, nc] = True
                queue.append((nr, nc))
    return mask

region_growing = flood_fill

def region_stats(image, mask):
    """Area, mean colour and bounding box of a boolean region mask."""
    img = _as_image(image)
    m = np.asarray(mask)
    if m.shape != img.shape[:2]:
        raise ValueError("mask shape must match image height/width")
    m = m.astype(bool)
    area = int(m.sum())
    if area == 0:
        raise ValueError("mask selects no pixels")
    rows, cols = np.where(m)
    mean = img[m].mean(axis=0)
    return {"area": area,
            "mean_color": float(mean) if np.ndim(mean) == 0 else tuple(float(x) for x in np.atleast_1d(mean)),
            "bbox": (int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max())),
            "centroid": (float(rows.mean()), float(cols.mean()))}

def flood_fill_region(image, seed, tolerance=0.1, connectivity=4):
    """Flood fill plus stats: dict with mask, area, mean_color, bbox, centroid."""
    mask = flood_fill(image, seed, tolerance, connectivity)
    stats = region_stats(image, mask)
    return {"mask": mask, **stats}
