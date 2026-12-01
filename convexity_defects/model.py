"""Convexity defects of a 2-D contour (numpy only).

A convexity defect is a place where a contour dips inwards away
from its convex hull: for each hull edge, the contour points between
the edge's two endpoints are examined and the point farthest from
the edge (perpendicular distance = defect depth) is reported when
it is deeper than ``min_depth``.

The hull is computed with a Graham scan written from scratch
(lowest point, sort by polar angle, monotone stack with a cross
product test).  Each defect is a dict with ``start``, ``end``
(the hull-edge endpoints), ``farthest`` (the deepest contour point)
and ``depth``.

Only numpy is used; there is no OpenCV dependency.
"""

import numpy as np

__all__ = [
    "convex_hull",
    "convexity_defects",
    "point_line_distance",
    "polygon_area",
]


def _as_points(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(
            f"points must be an (N, 2) array, got shape {points.shape}")
    if points.shape[0] < 3:
        raise ValueError(
            f"need at least 3 points, got {points.shape[0]}")
    if not np.isfinite(points).all():
        raise ValueError("points must contain only finite values")
    return points


def _cross(o, a, b):
    """2-D cross product (a - o) x (b - o)."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_hull(points):
    """Convex hull of ``points`` via a Graham scan.

    Returns the hull vertices as an (M, 2) float array in
    counter-clockwise order, starting from the lowest point.
    Collinear points on a hull edge are dropped, keeping only the
    endpoints.
    """
    points = _as_points(points)
    # Drop exact duplicates (keep first occurrence order irrelevant).
    unique = np.unique(points, axis=0)
    if unique.shape[0] < 3:
        raise ValueError(
            f"need at least 3 distinct points, got {unique.shape[0]}")
    # Lowest point (smallest y, then smallest x) is the pivot.
    pivot_idx = int(np.lexsort((unique[:, 0], unique[:, 1]))[0])
    pivot = unique[pivot_idx]
    others = np.delete(unique, pivot_idx, axis=0)
    # Sort by polar angle around the pivot, farthest first on ties.
    angles = np.arctan2(others[:, 1] - pivot[1], others[:, 0] - pivot[0])
    dists = (others[:, 0] - pivot[0]) ** 2 + (others[:, 1] - pivot[1]) ** 2
    order = np.lexsort((-dists, angles))
    ordered = others[order]
    # On equal angles keep only the farthest point from the pivot.
    kept = [ordered[0]]
    for point in ordered[1:]:
        if np.isclose(
                np.arctan2(point[1] - pivot[1], point[0] - pivot[0]),
                np.arctan2(kept[-1][1] - pivot[1], kept[-1][0] - pivot[0])):
            continue
        kept.append(point)
    if len(kept) < 2:
        raise ValueError("points are collinear; no area to hull")
    stack = [pivot, kept[0], kept[1]]
    for point in kept[2:]:
        while len(stack) >= 2 and _cross(stack[-2], stack[-1], point) <= 0:
            stack.pop()
        stack.append(point)
    return np.array(stack, dtype=float)


def point_line_distance(point, line_start, line_end):
    """Perpendicular distance from ``point`` to the line through two points."""
    point = np.asarray(point, dtype=float)
    a = np.asarray(line_start, dtype=float)
    b = np.asarray(line_end, dtype=float)
    length = np.linalg.norm(b - a)
    if length == 0:
        raise ValueError("line_start and line_end must differ")
    return abs(_cross(a, b, point)) / length


def polygon_area(points):
    """Signed area of a polygon (shoelace formula); negative means CW."""
    points = np.asarray(points, dtype=float)
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _contour_index_of(point, contour):
    """Index of the contour point closest to ``point``."""
    dists = np.linalg.norm(contour - np.asarray(point, dtype=float), axis=1)
    return int(np.argmin(dists))


def convexity_defects(contour, hull=None, min_depth=1.0):
    """Find convexity defects of an ordered closed contour.

    ``contour`` is an (N, 2) array of points in order around the
    shape (not repeating the first point at the end).  ``hull`` may
    be given (as returned by :func:`convex_hull`); otherwise it is
    computed.  Returns a list of dicts with keys ``start``,
    ``end``, ``farthest`` and ``depth``.
    """
    contour = _as_points(contour)
    if min_depth < 0:
        raise ValueError(f"min_depth must be >= 0, got {min_depth}")
    if hull is None:
        hull = convex_hull(contour)
    else:
        hull = np.asarray(hull, dtype=float)
        if hull.ndim != 2 or hull.shape[1] != 2 or hull.shape[0] < 3:
            raise ValueError(
                f"hull must be an (M, 2) array with M >= 3, got {hull.shape}")
    n = contour.shape[0]
    hull_idx = [_contour_index_of(v, contour) for v in hull]
    defects = []
    m = len(hull_idx)
    for i in range(m):
        i0 = hull_idx[i]
        i1 = hull_idx[(i + 1) % m]
        # Contour points strictly between the two hull vertices,
        # walking forward along the contour.
        between = []
        j = (i0 + 1) % n
        while j != i1:
            between.append(j)
            j = (j + 1) % n
        if not between:
            continue
        start, end = contour[i0], contour[i1]
        depths = np.array(
            [point_line_distance(contour[j], start, end) for j in between])
        k = int(np.argmax(depths))
        if depths[k] > min_depth:
            defects.append({
                "start": start,
                "end": end,
                "farthest": contour[between[k]],
                "depth": float(depths[k]),
            })
    return defects
