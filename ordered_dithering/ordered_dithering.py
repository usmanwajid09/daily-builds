"""Bayer ordered dithering (numpy only).

Ordered dithering quantises an image to fewer intensity levels while
hiding the quantisation error in a regular pattern: each pixel is
compared against a threshold taken from a tiled Bayer matrix, so a
mid-grey becomes a checkerboard of black and white whose local mean
is still mid-grey.  Larger matrices (8x8 vs 2x2) spread the pattern
over more threshold steps and look smoother; ``levels`` controls how
many output intensities are allowed (2 = pure black/white).
"""

import numpy as np

_VALID_SIZES = (2, 4, 8, 16)


def bayer_matrix(size=4):
    """Return the ``size`` x ``size`` Bayer threshold matrix.

    Values are the classic recursive Bayer indices normalised to
    ``(index + 0.5) / size**2``, i.e. evenly spaced thresholds in
    (0, 1).  ``size`` must be one of 2, 4, 8, 16.
    """
    if size not in _VALID_SIZES:
        raise ValueError(f"size must be one of {_VALID_SIZES}, got {size!r}")
    matrix = np.array([[0, 2], [3, 1]], dtype=np.float64)
    current = 2
    while current < size:
        matrix = np.block(
            [[4 * matrix, 4 * matrix + 2], [4 * matrix + 3, 4 * matrix + 1]]
        )
        current *= 2
    return (matrix + 0.5) / float(size * size)


def ordered_dither(image, matrix_size=4, levels=2):
    """Dither ``image`` to ``levels`` intensities per channel.

    ``image`` is grayscale ``(H, W)`` or colour ``(H, W, 3)``, either
    uint8 (0-255) or float in [0, 1].  The output has the same shape
    and kind: uint8 in 0-255, or float with values in
    ``{0, 1/(levels-1), ..., 1}``.  The same Bayer threshold is used
    for every channel at a given pixel.
    """
    thresholds = bayer_matrix(matrix_size)  # validates matrix_size
    if not isinstance(levels, (int, np.integer)) or levels < 2:
        raise ValueError(f"levels must be an integer >= 2, got {levels!r}")
    arr = np.asarray(image)
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] != 3):
        raise ValueError(f"image must be (H, W) or (H, W, 3), got shape {arr.shape}")
    if arr.size == 0 or 0 in arr.shape:
        raise ValueError("image must be non-empty")
    is_uint8 = arr.dtype == np.uint8
    img = arr.astype(np.float64) / 255.0 if is_uint8 else arr.astype(np.float64)
    if not np.all(np.isfinite(img)):
        raise ValueError("image must contain only finite values")
    if img.min() < 0.0 or img.max() > 1.0:
        raise ValueError("float image values must lie in [0, 1] (or pass uint8)")
    h, w = img.shape[:2]
    tiled = np.tile(
        thresholds,
        ((h + matrix_size - 1) // matrix_size, (w + matrix_size - 1) // matrix_size),
    )[:h, :w]
    if img.ndim == 3:
        tiled = tiled[:, :, None]
    scaled = img * (levels - 1)
    base = np.floor(scaled)
    frac = scaled - base
    quantised = np.clip(base + (frac > tiled), 0, levels - 1) / (levels - 1)
    if is_uint8:
        return np.round(quantised * 255).astype(np.uint8)
    return quantised
