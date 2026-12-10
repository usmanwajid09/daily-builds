"""Ramer-Douglas-Peucker polyline/polygon simplification (numpy only).

Given an ordered sequence of 2D points and a tolerance ``epsilon``,
the algorithm keeps the endpoints, finds the interior point farthest
(perpendicular distance) from the straight line between them, and
recurses on both halves while that distance exceeds ``epsilon``.
Every discarded point is therefore within ``epsilon`` of the
simplified polyline.  This is the classic way to turn a pixel-chain
contour into a compact polygon.

With ``closed=True`` the input is treated as a polygon ring: a
repeated closing point is dropped, the ring is split at the point
farthest from the first point, both chains are simplified, and the
result is returned without repeating the first point at the end.
"""

import numpy as np


def _validate_points(points, minimum=2):
    arr = np.asarray(points)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"points must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {arr.shape}")
    if arr.shape[0] < minimum:
        raise ValueError(f"points must contain at least {minimum} points")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("points must contain only finite values")
    return arr


def _validate_epsilon(epsilon):
    if isinstance(epsilon, bool) or not isinstance(
            epsilon, (int, float, np.floating, np.integer)):
        raise ValueError(f"epsilon must be a non-negative number, got {epsilon!r}")
    epsilon = float(epsilon)
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError(f"epsilon must be a non-negative number, got {epsilon}")
    return epsilon


def _validate_point(point, name):
    arr = np.asarray(point)
    if arr.dtype.kind not in "fiu" or arr.shape != (2,):
        raise ValueError(f"{name} must be a 2D point, got shape {arr.shape}")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return arr


def perpendicular_distance(point, start, end):
    """Distance from ``point`` to the infinite line through start/end.

    If ``start == end`` the line is degenerate and the plain Euclidean
    distance to ``start`` is returned.
    """
    p = _validate_point(point, "point")
    a = _validate_point(start, "start")
    b = _validate_point(end, "end")
    segment = b - a
    length = np.linalg.norm(segment)
    if length == 0:
        return float(np.linalg.norm(p - a))
    cross = segment[0] * (a[1] - p[1]) - (a[0] - p[0]) * segment[1]
    return float(abs(cross) / length)


def _distances(points, start, end):
    segment = end - start
    length = np.linalg.norm(segment)
    if length == 0:
        return np.linalg.norm(points - start, axis=1)
    cross = (segment[0] * (start[1] - points[:, 1])
             - (start[0] - points[:, 0]) * segment[1])
    return np.abs(cross) / length


def _simplify_indices(points, epsilon):
    """Kept indices for an open polyline, endpoints always included."""
    n = len(points)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        first, last = stack.pop()
        if last - first < 2:
            continue
        distances = _distances(points[first + 1:last], points[first], points[last])
        offset = int(np.argmax(distances))
        if distances[offset] > epsilon:
            index = first + 1 + offset
            keep[index] = True
            stack.append((first, index))
            stack.append((index, last))
    return np.flatnonzero(keep)


def simplify_polyline(points, epsilon, closed=False):
    """Return the simplified points as an ``(M, 2)`` float array.

    Open polylines keep both endpoints.  Closed polygons keep the
    first point, are split at the farthest point from it, and are
    returned without a repeated closing point.
    """
    epsilon = _validate_epsilon(epsilon)
    pts = _validate_points(points, minimum=3 if closed else 2)
    if not closed:
        return pts[_simplify_indices(pts, epsilon)].copy()
    if len(pts) > 3 and np.array_equal(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        raise ValueError("a closed polygon needs at least 3 distinct points")
    farthest = int(np.argmax(np.linalg.norm(pts - pts[0], axis=1)))
    if farthest == 0:
        raise ValueError("closed polygon points must not all be identical")
    chain_a = pts[:farthest + 1]
    chain_b = np.vstack([pts[farthest:], pts[:1]])
    kept_a = _simplify_indices(chain_a, epsilon)
    kept_b = _simplify_indices(chain_b, epsilon)
    # chain_b starts at the farthest point (already kept by chain_a)
    # and ends back at pts[0]; drop both duplicates.
    return np.vstack([chain_a[kept_a], chain_b[kept_b[1:-1]]]).copy()


def simplify_polygon(points, epsilon):
    """Simplify a closed polygon ring (see :func:`simplify_polyline`)."""
    return simplify_polyline(points, epsilon, closed=True)
