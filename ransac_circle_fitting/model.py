"""RANSAC circle fitting for noisy 2-D points with outliers.

Samples triples of points, fits the unique circle through each
triple, and keeps the model with the most inliers (points within
``threshold`` of the circle).  The best model is then refined by an
algebraic least-squares (Kasa) fit on its inliers and the inliers
are recomputed.  Only numpy is used.
"""

import numpy as np

__all__ = [
    "circle_residuals",
    "fit_circle_from_3_points",
    "fit_circle_least_squares",
    "ransac_circle_fit",
]


def _as_points(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(
            f"points must have shape (N, 2), got {points.shape}"
        )
    if points.shape[0] < 3:
        raise ValueError(
            f"need at least 3 points to fit a circle, got {points.shape[0]}"
        )
    if not np.isfinite(points).all():
        raise ValueError("points must contain only finite values")
    return points


def fit_circle_from_3_points(p1, p2, p3):
    """Circle through three points, or None if they are collinear.

    Returns ``(center, radius)`` with center a length-2 array.
    """
    p1, p2, p3 = (np.asarray(p, dtype=float) for p in (p1, p2, p3))
    d = 2.0 * (p1[0] * (p2[1] - p3[1])
               + p2[0] * (p3[1] - p1[1])
               + p3[0] * (p1[1] - p2[1]))
    if abs(d) < 1e-12:
        return None
    sq1 = p1 @ p1
    sq2 = p2 @ p2
    sq3 = p3 @ p3
    cx = (sq1 * (p2[1] - p3[1]) + sq2 * (p3[1] - p1[1])
          + sq3 * (p1[1] - p2[1])) / d
    cy = (sq1 * (p3[0] - p2[0]) + sq2 * (p1[0] - p3[0])
          + sq3 * (p2[0] - p1[0])) / d
    center = np.array([cx, cy])
    radius = float(np.linalg.norm(p1 - center))
    if radius <= 0 or not np.isfinite(radius):
        return None
    return center, radius


def fit_circle_least_squares(points):
    """Algebraic (Kasa) least-squares circle fit.

    Solves ``x^2 + y^2 = 2*a*x + 2*b*y + c`` for the centre ``(a, b)``
    and ``radius = sqrt(c + a^2 + b^2)``.
    """
    points = _as_points(points)
    x, y = points[:, 0], points[:, 1]
    design = np.column_stack([2.0 * x, 2.0 * y, np.ones(points.shape[0])])
    target = x ** 2 + y ** 2
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    a, b, c = solution
    radius_sq = c + a ** 2 + b ** 2
    if radius_sq <= 0:
        raise ValueError("least-squares fit produced a non-positive radius")
    return np.array([a, b]), float(np.sqrt(radius_sq))


def circle_residuals(points, center, radius):
    """Absolute distance of each point from the circle."""
    points = np.asarray(points, dtype=float)
    center = np.asarray(center, dtype=float)
    if center.shape != (2,):
        raise ValueError(f"center must have shape (2,), got {center.shape}")
    if radius <= 0:
        raise ValueError(f"radius must be positive, got {radius}")
    return np.abs(np.linalg.norm(points - center, axis=1) - radius)


def ransac_circle_fit(points, threshold=1.0, max_iterations=500,
                      min_inliers=10, seed=0):
    """Fit a circle to ``points`` with RANSAC.

    Returns a dict with ``center`` (array), ``radius`` (float),
    ``inliers`` (boolean mask), ``inlier_count`` (int) and
    ``iterations`` (int).  The returned model is refined by a
    least-squares fit on its inliers.
    """
    points = _as_points(points)
    if threshold <= 0:
        raise ValueError(f"threshold must be positive, got {threshold}")
    if max_iterations < 1:
        raise ValueError(f"max_iterations must be >= 1, got {max_iterations}")
    if min_inliers < 3:
        raise ValueError(f"min_inliers must be >= 3, got {min_inliers}")

    rng = np.random.default_rng(seed)
    n = points.shape[0]
    best_inliers = None
    best_count = 0
    iterations_run = 0
    for iteration in range(max_iterations):
        iterations_run = iteration + 1
        sample = rng.choice(n, size=3, replace=False)
        fitted = fit_circle_from_3_points(
            points[sample[0]], points[sample[1]], points[sample[2]]
        )
        if fitted is None:
            continue
        center, radius = fitted
        inliers = circle_residuals(points, center, radius) <= threshold
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_inliers = inliers
            if best_count == n:
                break
    if best_inliers is None or best_count < min_inliers:
        raise RuntimeError(
            f"RANSAC found no circle with at least {min_inliers} inliers "
            f"after {iterations_run} iterations (best: {best_count})"
        )

    # Refine on the inliers and recompute the inlier set.
    try:
        center, radius = fit_circle_least_squares(points[best_inliers])
        refined = circle_residuals(points, center, radius) <= threshold
        if int(refined.sum()) >= best_count:
            best_inliers, best_count = refined, int(refined.sum())
        else:
            center, radius = fit_circle_least_squares(points[best_inliers])
    except ValueError:
        center, radius = fit_circle_least_squares(points[best_inliers])

    return {
        "center": center,
        "radius": radius,
        "inliers": best_inliers,
        "inlier_count": best_count,
        "iterations": iterations_run,
    }
