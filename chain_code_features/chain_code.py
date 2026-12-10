"""Freeman chain code features, from scratch (numpy only).

A boundary is given as an ordered sequence of ``(row, col)`` pixel
coordinates where consecutive points are 8-neighbours.  Each step is
encoded as a direction 0-7, clockwise in image coordinates:

    5 6 7        0 = east      1 = south-east   2 = south
    4 . 0        3 = south-west 4 = west        5 = north-west
    3 2 1        6 = north     7 = north-east

From the code we derive the first difference (turn angles, invariant
to rotation by multiples of 45 degrees), the shape number (the
smallest cyclic rotation of the first difference, invariant to the
starting point), a perimeter estimate (1 per axial step, sqrt(2) per
diagonal step) and a direction histogram.
"""

import numpy as np

# (d_row, d_col) for codes 0..7.
DIRECTION_STEPS = ((0, 1), (1, 1), (1, 0), (1, -1),
                   (0, -1), (-1, -1), (-1, 0), (-1, 1))
_STEP_TO_CODE = {step: code for code, step in enumerate(DIRECTION_STEPS)}


def _validate_points(points, closed):
    arr = np.asarray(points)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"points must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError("points must contain at least 2 points")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("points must contain only finite values")
    if not np.allclose(arr, np.round(arr)):
        raise ValueError("points must be integer pixel coordinates")
    pts = np.round(arr).astype(np.int64)
    # A repeated closing point is a common convention; drop it.
    if closed and len(pts) > 2 and np.array_equal(pts[0], pts[-1]):
        pts = pts[:-1]
    if closed and len(pts) < 3:
        raise ValueError("a closed boundary needs at least 3 distinct points")
    steps = np.diff(pts, axis=0)
    if closed:
        steps = np.vstack([steps, pts[0] - pts[-1]])
    if (np.max(np.abs(steps), axis=1) != 1).any():
        raise ValueError(
            "consecutive points must be 8-neighbours "
            "(each step moves at most 1 row and 1 column, and is not zero)")
    return pts


def _validate_codes(codes):
    arr = np.asarray(codes)
    if arr.dtype.kind not in "iu":
        # Allow integral floats, reject everything else.
        if arr.dtype.kind == "f" and np.isfinite(arr).all() \
                and np.allclose(arr, np.round(arr)):
            arr = np.round(arr)
        else:
            raise ValueError(f"codes must be integers 0-7, got dtype {arr.dtype}")
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("codes must be a non-empty 1D sequence")
    arr = arr.astype(np.int64)
    if (arr < 0).any() or (arr > 7).any():
        raise ValueError("codes must be integers between 0 and 7")
    return arr


def chain_code(points, closed=False):
    """Return the Freeman chain code of an ordered boundary.

    ``points`` is an ``(N, 2)`` sequence of ``(row, col)`` coordinates.
    With ``closed=True`` the step from the last point back to the first
    is included (a repeated first point at the end is dropped first).
    """
    pts = _validate_points(points, closed)
    steps = np.diff(pts, axis=0)
    if closed:
        steps = np.vstack([steps, pts[0] - pts[-1]])
    return np.array([_STEP_TO_CODE[tuple(step)] for step in steps],
                    dtype=np.int64)


def first_difference(codes, closed=False):
    """Return turn angles ``(code[i+1] - code[i]) mod 8``.

    With ``closed=True`` the wrap-around turn back to the first code
    is included, giving one difference per code.
    """
    arr = _validate_codes(codes)
    if closed:
        return (np.roll(arr, -1) - arr) % 8
    if arr.size < 2:
        raise ValueError("first difference of an open code needs at least 2 codes")
    return np.diff(arr) % 8


def min_cyclic_rotation(sequence):
    """Return the lexicographically smallest cyclic rotation as a tuple."""
    seq = tuple(int(v) for v in sequence)
    if not seq:
        raise ValueError("sequence must not be empty")
    return min(seq[i:] + seq[:i] for i in range(len(seq)))


def shape_number(codes):
    """Return the shape number of a closed boundary's chain code.

    The first difference (closed) removes the effect of rotation; its
    smallest cyclic rotation removes the effect of the starting point.
    Two boundaries with the same shape number have the same shape up
    to rotation by a multiple of 45 degrees and choice of start point.
    """
    return min_cyclic_rotation(first_difference(codes, closed=True))


def perimeter(codes):
    """Estimate boundary length: 1 per axial step, sqrt(2) per diagonal."""
    arr = _validate_codes(codes)
    diagonal = int(np.sum(arr % 2 == 1))
    axial = int(arr.size - diagonal)
    return axial + diagonal * float(np.sqrt(2.0))


def direction_histogram(codes, normalized=False):
    """Return counts of each direction 0-7 (fractions if normalised)."""
    arr = _validate_codes(codes)
    counts = np.bincount(arr, minlength=8).astype(np.float64)
    if normalized:
        counts /= counts.sum()
    return counts
