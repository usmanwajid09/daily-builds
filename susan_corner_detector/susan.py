"""SUSAN corner detection.

SUSAN (Smallest Univalue Segment Assimilating Nucleus) finds corners
without computing image derivatives.  A circular mask is centred on each
pixel (the nucleus); the USAN is the area of the mask whose pixels have
(nearly) the same brightness as the nucleus.  Corners have a small USAN
(about a quarter of the mask), edges about half, and flat regions the
whole mask, so the corner response is ``g - USAN`` whenever ``USAN < g``.

Only NumPy and the standard library are used.
"""

import numpy as np

# Circular mask of radius ~3 (offsets with dr**2 + dc**2 <= 10): 37 pixels.
MASK_OFFSETS = tuple(
    (dr, dc)
    for dr in range(-3, 4)
    for dc in range(-3, 4)
    if dr * dr + dc * dc <= 10
)
MASK_RADIUS = 3
MAX_USAN = len(MASK_OFFSETS)  # 37
DEFAULT_GEOMETRIC_THRESHOLD = 0.75 * MAX_USAN  # 27.75


def _validate_image(image):
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2:
        raise ValueError(f"image must be 2D grayscale, got shape {image.shape}")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if not np.all(np.isfinite(image)):
        raise ValueError("image must contain only finite values")
    if image.shape[0] < 2 * MASK_RADIUS + 1 or image.shape[1] < 2 * MASK_RADIUS + 1:
        raise ValueError(
            f"image must be at least {2 * MASK_RADIUS + 1}x{2 * MASK_RADIUS + 1}, "
            f"got shape {image.shape}"
        )
    return image


def usan_area(image, brightness_threshold=27.0, geometric_threshold=None):
    """Return the USAN area map and the corner response map.

    Parameters
    ----------
    image : 2D array-like
        Grayscale image.
    brightness_threshold : float
        Two pixels count as "same brightness" when their absolute
        difference is at most this value. Must be > 0.
    geometric_threshold : float, optional
        ``g`` in the SUSAN response; defaults to 3/4 of the mask size.

    Returns
    -------
    usan : ndarray of int, same shape as image
        Number of mask pixels with brightness similar to the nucleus.
    response : ndarray of float, same shape as image
        ``g - USAN`` where ``USAN < g``, else 0.
    """
    if brightness_threshold <= 0:
        raise ValueError(
            f"brightness_threshold must be > 0, got {brightness_threshold}"
        )
    if geometric_threshold is not None and geometric_threshold <= 0:
        raise ValueError(
            f"geometric_threshold must be > 0, got {geometric_threshold}"
        )
    image = _validate_image(image)
    g = (
        DEFAULT_GEOMETRIC_THRESHOLD
        if geometric_threshold is None
        else float(geometric_threshold)
    )
    padded = np.pad(image, MASK_RADIUS, mode="edge")
    usan = np.zeros(image.shape, dtype=np.int64)
    for dr, dc in MASK_OFFSETS:
        shifted = padded[
            MASK_RADIUS + dr : MASK_RADIUS + dr + image.shape[0],
            MASK_RADIUS + dc : MASK_RADIUS + dc + image.shape[1],
        ]
        usan += (np.abs(shifted - image) <= brightness_threshold).astype(np.int64)
    response = np.where(usan < g, g - usan, 0.0)
    return usan, response


def non_maximum_suppression(response, window_size=5):
    """Keep only local maxima of ``response`` in a square window.

    Returns a boolean mask that is True at strict local maxima with a
    positive response (ties are kept only at the first maximum in
    row-major order, so flat plateaus yield a single point).
    """
    response = np.asarray(response, dtype=np.float64)
    if response.ndim != 2:
        raise ValueError(f"response must be 2D, got shape {response.shape}")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError(
            f"window_size must be a positive odd integer, got {window_size}"
        )
    radius = window_size // 2
    padded = np.pad(response, radius, mode="constant", constant_values=-np.inf)
    keep = np.zeros(response.shape, dtype=bool)
    rows, cols = response.shape
    for r in range(rows):
        for c in range(cols):
            value = response[r, c]
            if value <= 0:
                continue
            window = padded[r : r + window_size, c : c + window_size]
            if value >= np.max(window):
                # Break ties deterministically: only the first maximum
                # (row-major) inside the window survives.
                first_r, first_c = np.unravel_index(
                    np.argmax(window), window.shape
                )
                if first_r == radius and first_c == radius:
                    keep[r, c] = True
    return keep


def detect_corners(image, brightness_threshold=27.0, geometric_threshold=None,
                   nms_window=5):
    """Detect SUSAN corners in a grayscale image.

    Returns a list of ``(row, col, response)`` tuples sorted by
    decreasing response.
    """
    _, response = usan_area(
        image,
        brightness_threshold=brightness_threshold,
        geometric_threshold=geometric_threshold,
    )
    keep = non_maximum_suppression(response, window_size=nms_window)
    rows, cols = np.nonzero(keep)
    corners = [
        (int(r), int(c), float(response[r, c])) for r, c in zip(rows, cols)
    ]
    corners.sort(key=lambda item: item[2], reverse=True)
    return corners
