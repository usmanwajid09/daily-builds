"""Kirsch compass edge operator: 8 directional 3x3 kernels.

For each pixel the response of all eight rotated kernels is computed;
the edge magnitude is the maximum absolute response and the direction
is the index of the kernel that produced it (0=N, 1=NE, 2=E, 3=SE,
4=S, 5=SW, 6=W, 7=NW). Every kernel sums to zero, so a uniform image
gives exactly zero response.
"""

import numpy as np

__all__ = ["KIRSCH_KERNELS", "DIRECTION_NAMES", "kirsch_edges", "convolve_3x3"]

DIRECTION_NAMES = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")

KIRSCH_KERNELS = np.array([
    [[5, 5, 5], [-3, 0, -3], [-3, -3, -3]],    # N
    [[5, 5, -3], [5, 0, -3], [-3, -3, -3]],    # NE
    [[5, -3, -3], [5, 0, -3], [5, -3, -3]],    # E
    [[-3, -3, -3], [5, 0, -3], [5, 5, -3]],    # SE
    [[-3, -3, -3], [-3, 0, -3], [5, 5, 5]],    # S
    [[-3, -3, -3], [-3, 0, 5], [-3, 5, 5]],    # SW
    [[-3, -3, 5], [-3, 0, 5], [-3, -3, 5]],    # W
    [[-3, 5, 5], [-3, 0, 5], [-3, -3, -3]],    # NW
], dtype=np.float64)


def _validate_image(img):
    img = np.asarray(img)
    if img.ndim != 2:
        raise ValueError("expected a 2D grayscale image, got shape %s" % (img.shape,))
    if img.size == 0:
        raise ValueError("image must not be empty")
    if not np.issubdtype(img.dtype, np.number):
        raise ValueError("image must have a numeric dtype, got %s" % img.dtype)
    if img.shape[0] < 3 or img.shape[1] < 3:
        raise ValueError("image must be at least 3x3, got shape %s" % (img.shape,))
    return img.astype(np.float64)


def convolve_3x3(img, kernel):
    """Correlate a 2D image with a 3x3 kernel (edge-replicated padding)."""
    img = _validate_image(img)
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.shape != (3, 3):
        raise ValueError("kernel must be 3x3, got shape %s" % (kernel.shape,))
    padded = np.pad(img, 1, mode="edge")
    out = np.zeros_like(img)
    for ky in range(3):
        for kx in range(3):
            out += kernel[ky, kx] * padded[ky:ky + img.shape[0], kx:kx + img.shape[1]]
    return out


def kirsch_edges(img):
    """Apply the Kirsch operator.

    Returns ``(magnitude, direction)`` where ``magnitude`` is the
    maximum absolute response over the 8 kernels and ``direction`` is
    an int array of kernel indices 0-7 naming the strongest direction.
    """
    img = _validate_image(img)
    responses = np.stack([convolve_3x3(img, k) for k in KIRSCH_KERNELS], axis=0)
    abs_resp = np.abs(responses)
    direction = np.argmax(abs_resp, axis=0).astype(np.int64)
    magnitude = np.max(abs_resp, axis=0)
    return magnitude, direction
