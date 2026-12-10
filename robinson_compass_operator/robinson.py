"""Robinson compass operator, from scratch (numpy only).

The Robinson operator correlates the image with eight compass masks --
one per direction, 45 degrees apart.  The masks are rotations of the
Sobel-like east mask ``[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]``.  At each
pixel the largest (most positive) response gives the edge magnitude
and its mask gives the direction in which intensity increases fastest.

Directions are clockwise in image coordinates (y pointing down):
0 = east (right), 45 = south-east, 90 = south (down), and so on.
Masks are applied by correlation with replicate padding, so the output
maps have the same shape as the input.
"""

import numpy as np

DIRECTIONS = (0, 45, 90, 135, 180, 225, 270, 315)


def _validate_image(image):
    arr = np.asarray(image)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"image must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"image must be 2D grayscale, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("image must contain only finite values")
    return arr


def robinson_masks():
    """Return the eight Robinson compass masks, shape ``(8, 3, 3)``.

    ``masks[k]`` corresponds to ``DIRECTIONS[k]`` degrees.
    """
    east = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    south_east = np.array([[-2, -1, 0], [-1, 0, 1], [0, 1, 2]], dtype=np.float64)
    south = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    south_west = np.array([[0, -1, -2], [1, 0, -1], [2, 1, 0]], dtype=np.float64)
    return np.stack([east, south_east, south, south_west,
                     -east, -south_east, -south, -south_west])


def _correlate(image, kernel):
    padded = np.pad(image, 1, mode="edge")
    out = np.zeros_like(image)
    for i in range(3):
        for j in range(3):
            if kernel[i, j] != 0.0:
                out += kernel[i, j] * padded[i:i + image.shape[0],
                                              j:j + image.shape[1]]
    return out


def robinson_responses(image):
    """Return all eight mask responses, shape ``(8, H, W)``."""
    arr = _validate_image(image)
    return np.stack([_correlate(arr, mask) for mask in robinson_masks()])


def magnitude_map(image):
    """Return the largest compass response at every pixel (>= 0)."""
    return np.max(robinson_responses(image), axis=0)


def direction_map(image):
    """Return the winning direction in degrees at every pixel.

    Values come from ``DIRECTIONS``; on a perfectly flat pixel every
    response is 0 and the tie resolves to 0 degrees.
    """
    winners = np.argmax(robinson_responses(image), axis=0)
    return np.asarray(DIRECTIONS, dtype=np.int64)[winners]


def edge_maps(image):
    """Return ``(magnitude, direction_degrees)`` from one response pass."""
    responses = robinson_responses(image)
    magnitude = np.max(responses, axis=0)
    direction = np.asarray(DIRECTIONS, dtype=np.int64)[np.argmax(responses, axis=0)]
    return magnitude, direction
