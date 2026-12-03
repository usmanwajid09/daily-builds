"""Integral (summed-area) image, fast box filtering and Haar-like features.

The integral image lets any axis-aligned rectangle sum be computed in
O(1) time from four lookups, which makes box filtering and Haar-like
feature evaluation independent of the window size.
"""

import numpy as np

__all__ = ["integral_image", "box_sum", "box_filter", "naive_box_filter",
           "haar_two_rectangle"]


def _validate_image(img):
    img = np.asarray(img)
    if img.ndim != 2:
        raise ValueError("expected a 2D grayscale image, got shape %s" % (img.shape,))
    if img.size == 0:
        raise ValueError("image must not be empty")
    if not np.issubdtype(img.dtype, np.number):
        raise ValueError("image must have a numeric dtype, got %s" % img.dtype)
    return img


def integral_image(img):
    """Return the summed-area table of a 2D image.

    The result has shape (H + 1, W + 1) with a zero first row/column, so
    the sum over rows [y0, y1) and columns [x0, x1) is::

        ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
    """
    img = _validate_image(img).astype(np.float64)
    ii = np.zeros((img.shape[0] + 1, img.shape[1] + 1), dtype=np.float64)
    ii[1:, 1:] = np.cumsum(np.cumsum(img, axis=0), axis=1)
    return ii


def box_sum(ii, x0, y0, x1, y1):
    """Sum of the rectangle rows [y0, y1), columns [x0, x1) from an integral image."""
    ii = np.asarray(ii)
    if ii.ndim != 2:
        raise ValueError("integral image must be 2D, got shape %s" % (ii.shape,))
    h, w = ii.shape[0] - 1, ii.shape[1] - 1
    if not (0 <= x0 <= x1 <= w and 0 <= y0 <= y1 <= h):
        raise ValueError("rectangle (%d, %d)-(%d, %d) out of bounds for %dx%d image"
                         % (x0, y0, x1, y1, w, h))
    return float(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0])


def box_filter(img, ksize):
    """Mean (box) filter of odd size ``ksize`` computed via the integral image.

    Border pixels use edge-replicated padding, matching :func:`naive_box_filter`.
    """
    img = _validate_image(img)
    if not isinstance(ksize, (int, np.integer)) or ksize < 1 or ksize % 2 == 0:
        raise ValueError("ksize must be a positive odd integer, got %r" % (ksize,))
    pad = ksize // 2
    padded = np.pad(img.astype(np.float64), pad, mode="edge")
    ii = integral_image(padded)
    h, w = img.shape
    out = np.empty((h, w), dtype=np.float64)
    for y in range(h):
        for x in range(w):
            out[y, x] = box_sum(ii, x, y, x + ksize, y + ksize) / (ksize * ksize)
    return out


def naive_box_filter(img, ksize):
    """Reference mean filter computed by direct window averaging (slow)."""
    img = _validate_image(img)
    if not isinstance(ksize, (int, np.integer)) or ksize < 1 or ksize % 2 == 0:
        raise ValueError("ksize must be a positive odd integer, got %r" % (ksize,))
    pad = ksize // 2
    padded = np.pad(img.astype(np.float64), pad, mode="edge")
    h, w = img.shape
    out = np.empty((h, w), dtype=np.float64)
    for y in range(h):
        for x in range(w):
            out[y, x] = padded[y:y + ksize, x:x + ksize].mean()
    return out


def haar_two_rectangle(ii, x, y, w, h, vertical=True):
    """Evaluate a two-rectangle Haar-like feature from an integral image.

    Splits the ``w`` x ``h`` window at (x, y) into two equal halves and
    returns (sum of the first half) - (sum of the second half). With
    ``vertical=True`` the split is left/right; otherwise top/bottom.
    A bright-left / dark-right patch gives a large positive value.
    """
    ii = np.asarray(ii)
    if ii.ndim != 2:
        raise ValueError("integral image must be 2D, got shape %s" % (ii.shape,))
    if w < 2 or h < 2:
        raise ValueError("Haar window must be at least 2x2, got %dx%d" % (w, h))
    if vertical:
        if w % 2 != 0:
            raise ValueError("vertical Haar feature needs an even width, got %d" % w)
        half = w // 2
        left = box_sum(ii, x, y, x + half, y + h)
        right = box_sum(ii, x + half, y, x + w, y + h)
    else:
        if h % 2 != 0:
            raise ValueError("horizontal Haar feature needs an even height, got %d" % h)
        half = h // 2
        left = box_sum(ii, x, y, x + w, y + half)
        right = box_sum(ii, x, y + half, x + w, y + h)
    return float(left - right)
