"""Frei-Chen edge operator, from scratch (numpy only).

The Frei-Chen operator projects every 3x3 neighbourhood onto an
orthonormal basis of nine masks.  The first four masks span the *edge*
subspace, the next four the *line* subspace, and the last is the local
average.  Because the basis is orthonormal, the squared responses sum
to the squared norm of the neighbourhood, so the fraction of energy in
the edge subspace is a normalised edge measure in ``[0, 1]`` that does
not depend on image contrast.

Masks are applied by correlation (no flipping) with replicate padding
at the borders, so output maps have the same shape as the input.
"""

import numpy as np

_SQRT2 = np.sqrt(2.0)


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


def frei_chen_masks():
    """Return the nine orthonormal Frei-Chen masks, shape ``(9, 3, 3)``.

    Order: masks 0-3 edge subspace, 4-7 line subspace, 8 average.
    """
    s = _SQRT2
    masks = np.array([
        [[1, s, 1], [0, 0, 0], [-1, -s, -1]],
        [[1, 0, -1], [s, 0, -s], [1, 0, -1]],
        [[0, -1, s], [1, 0, -1], [-s, 1, 0]],
        [[s, -1, 0], [-1, 0, 1], [0, 1, -s]],
        [[0, 1, 0], [-1, 0, -1], [0, 1, 0]],
        [[-1, 0, 1], [0, 0, 0], [1, 0, -1]],
        [[1, -2, 1], [-2, 4, -2], [1, -2, 1]],
        [[-2, 1, -2], [1, 4, 1], [-2, 1, -2]],
        [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
    ], dtype=np.float64)
    norms = np.array([2 * s, 2 * s, 2 * s, 2 * s, 2, 2, 6, 6, 3], dtype=np.float64)
    return masks / norms[:, None, None]


def _correlate(image, kernel):
    padded = np.pad(image, 1, mode="edge")
    out = np.zeros_like(image)
    for i in range(3):
        for j in range(3):
            if kernel[i, j] != 0.0:
                out += kernel[i, j] * padded[i:i + image.shape[0],
                                              j:j + image.shape[1]]
    return out


def frei_chen_responses(image):
    """Return all nine mask responses, shape ``(9, H, W)``."""
    arr = _validate_image(image)
    return np.stack([_correlate(arr, mask) for mask in frei_chen_masks()])


def subspace_energies(image):
    """Return ``(edge, line, average)`` squared-response energy maps."""
    responses = frei_chen_responses(image)
    edge = np.sum(responses[0:4] ** 2, axis=0)
    line = np.sum(responses[4:8] ** 2, axis=0)
    average = responses[8] ** 2
    return edge, line, average


def edge_magnitude(image):
    """Return sqrt of the edge-subspace energy at every pixel."""
    edge, _, _ = subspace_energies(image)
    return np.sqrt(edge)


def edge_ratio(image):
    """Return edge energy / total energy, in ``[0, 1]`` (0 where flat-zero).

    Contrast invariant: a faint ideal step and a strong one both score
    close to the same value, unlike the raw magnitude.
    """
    edge, line, average = subspace_energies(image)
    total = edge + line + average
    return np.divide(edge, total, out=np.zeros_like(edge), where=total > 0)


def edge_angle(image):
    """Return gradient direction in radians, ``(-pi, pi]``.

    0 means intensity increasing to the right, ``pi/2`` increasing
    downwards (image coordinates).  Derived from the first two masks:
    mask 0 responds negatively to downward increase and mask 1
    negatively to rightward increase, hence the sign flips.
    """
    responses = frei_chen_responses(image)
    return np.arctan2(-responses[0], -responses[1])
