"""Seam carving content-aware width reduction (numpy only).

Images are float arrays in [0, 1], grayscale (H, W) or colour (H, W, 3);
uint8 is converted by /255. Energy is gradient magnitude; the lowest-energy
vertical seam (one pixel per row, moving at most 1 column per row) is found
by dynamic programming and removed, repeatedly, to shrink the width while
preserving high-energy content.
"""
import numpy as np

def _as_image(image):
    a = np.asarray(image)
    if a.ndim not in (2, 3) or a.size == 0 or (a.ndim == 3 and a.shape[2] != 3):
        raise ValueError("image must be (H, W) or (H, W, 3) and non-empty")
    if a.dtype == np.uint8:
        return a.astype(float) / 255.0
    a = a.astype(float)
    if not np.all(np.isfinite(a)):
        raise ValueError("image must contain only finite values")
    if a.min() < 0.0 or a.max() > 1.0:
        raise ValueError("float image values must lie in [0, 1]")
    return a

def energy_map(image):
    """Gradient-magnitude energy of each pixel (central differences)."""
    img = _as_image(image)
    gray = img.mean(axis=2) if img.ndim == 3 else img
    gx = np.gradient(gray, axis=1)
    gy = np.gradient(gray, axis=0)
    return np.hypot(gx, gy)

def cumulative_energy(energy):
    """DP table: cheapest seam cost ending at each pixel."""
    e = np.asarray(energy, dtype=float)
    if e.ndim != 2 or e.size == 0:
        raise ValueError("energy must be a non-empty 2-D array")
    if np.any(e < 0) or not np.all(np.isfinite(e)):
        raise ValueError("energy values must be finite and non-negative")
    cost = e.copy()
    for i in range(1, e.shape[0]):
        prev = cost[i - 1]
        left = np.concatenate(([np.inf], prev[:-1]))
        right = np.concatenate((prev[1:], [np.inf]))
        cost[i] += np.minimum(np.minimum(left, prev), right)
    return cost

def find_vertical_seam(energy):
    """Column index per row of the minimum-energy vertical seam."""
    cost = cumulative_energy(energy)
    h, w = cost.shape
    seam = np.empty(h, dtype=int)
    seam[-1] = int(np.argmin(cost[-1]))
    for i in range(h - 2, -1, -1):
        c = seam[i + 1]
        lo, hi = max(0, c - 1), min(w, c + 2)
        seam[i] = lo + int(np.argmin(cost[i, lo:hi]))
    return seam

def remove_vertical_seam(image, seam):
    """Return the image with one seam pixel removed from every row."""
    img = _as_image(image)
    seam = np.asarray(seam)
    h, w = img.shape[:2]
    if seam.shape != (h,):
        raise ValueError(f"seam must have one column per row ({h},)")
    if np.any(seam < 0) or np.any(seam >= w):
        raise ValueError("seam columns must lie inside the image width")
    if w < 2:
        raise ValueError("cannot remove a seam from a 1-pixel-wide image")
    mask = np.ones((h, w), dtype=bool)
    mask[np.arange(h), seam] = False
    if img.ndim == 3:
        return img[mask].reshape(h, w - 1, img.shape[2])
    return img[mask].reshape(h, w - 1)

def resize_width(image, target_width):
    """Shrink width to ``target_width`` by repeatedly removing seams."""
    img = _as_image(image)
    if not isinstance(target_width, (int, np.integer)) or target_width < 1:
        raise ValueError("target_width must be a positive integer")
    if target_width > img.shape[1]:
        raise ValueError("seam carving here only shrinks: target_width exceeds image width")
    out = img
    while out.shape[1] > target_width:
        out = remove_vertical_seam(out, find_vertical_seam(energy_map(out)))
    return out

seam_carve_resize = resize_width

def mark_seam(image, seam):
    """Copy of the image with seam pixels set to 1 (for visualisation)."""
    img = _as_image(image).copy()
    seam = np.asarray(seam)
    if seam.shape != (img.shape[0],):
        raise ValueError("seam must have one column per row")
    img[np.arange(img.shape[0]), seam] = 1.0
    return img
