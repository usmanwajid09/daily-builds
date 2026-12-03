"""HSV colour segmentation from scratch (no OpenCV).

RGB -> HSV is implemented vectorised with numpy, a mask is built from
hue / saturation / value ranges (hue ranges may wrap around 0, e.g.
red = 350..10 degrees), and the largest connected region of the mask
is reported as a bounding box.
"""

import numpy as np

__all__ = ["rgb_to_hsv", "segment_hsv", "largest_region_bbox"]


def _validate_rgb(img):
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("expected an HxWx3 RGB image, got shape %s" % (img.shape,))
    if img.size == 0:
        raise ValueError("image must not be empty")
    if not np.issubdtype(img.dtype, np.number):
        raise ValueError("image must have a numeric dtype, got %s" % img.dtype)
    if img.min() < 0 or img.max() > 255:
        raise ValueError("pixel values must be in [0, 255]")
    return img.astype(np.float64) / 255.0


def rgb_to_hsv(img):
    """Convert an HxWx3 RGB image (0-255) to HSV.

    Returns a float array with H in [0, 360) degrees, S and V in [0, 1].
    """
    rgb = _validate_rgb(img)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 0
    # Red is max.
    idx = mask & (cmax == r)
    h[idx] = (60.0 * ((g[idx] - b[idx]) / delta[idx])) % 360.0
    # Green is max.
    idx = mask & (cmax == g)
    h[idx] = 60.0 * ((b[idx] - r[idx]) / delta[idx]) + 120.0
    # Blue is max.
    idx = mask & (cmax == b)
    h[idx] = 60.0 * ((r[idx] - g[idx]) / delta[idx]) + 240.0

    s = np.zeros_like(cmax)
    s[cmax > 0] = delta[cmax > 0] / cmax[cmax > 0]
    return np.stack([h, s, cmax], axis=2)


def segment_hsv(img, hue_min, hue_max, sat_min=0.0, val_min=0.0):
    """Boolean mask of pixels inside the HSV ranges.

    Hue is in degrees [0, 360); if ``hue_min > hue_max`` the range wraps
    around 0 (e.g. red: 350..10). Saturation/value thresholds are in
    [0, 1].
    """
    if not (0 <= hue_min < 360 and 0 <= hue_max < 360):
        raise ValueError("hue bounds must be in [0, 360), got %r, %r"
                         % (hue_min, hue_max))
    if not (0 <= sat_min <= 1 and 0 <= val_min <= 1):
        raise ValueError("sat_min/val_min must be in [0, 1], got %r, %r"
                         % (sat_min, val_min))
    hsv = rgb_to_hsv(img)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if hue_min <= hue_max:
        hue_ok = (h >= hue_min) & (h <= hue_max)
    else:  # wrap-around range, e.g. red
        hue_ok = (h >= hue_min) | (h <= hue_max)
    return hue_ok & (s >= sat_min) & (v >= val_min)


def largest_region_bbox(mask):
    """Bounding box of the largest 4-connected region in a boolean mask.

    Returns ``(x0, y0, x1, y1, area)`` with exclusive upper bounds, or
    ``None`` if the mask is empty.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("mask must be 2D, got shape %s" % (mask.shape,))
    mask = mask.astype(bool)
    if not mask.any():
        return None
    h, w = mask.shape
    seen = np.zeros_like(mask)
    best = None
    for sy in range(h):
        for sx in range(w):
            if not mask[sy, sx] or seen[sy, sx]:
                continue
            # Flood fill this component.
            stack = [(sy, sx)]
            seen[sy, sx] = True
            area = 0
            x0 = x1 = sx
            y0 = y1 = sy
            while stack:
                y, x = stack.pop()
                area += 1
                x0, x1 = min(x0, x), max(x1, x)
                y0, y1 = min(y0, y), max(y1, y)
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if best is None or area > best[4]:
                best = (x0, y0, x1 + 1, y1 + 1, area)
    return best
