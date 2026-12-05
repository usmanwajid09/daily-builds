"""Fundamental matrix estimation from scratch (numpy only).

The fundamental matrix F (3x3, rank 2) relates corresponding points in
two views of the same scene: for a point x1 in image 1 and its match x2
in image 2 (homogeneous coordinates), x2^T F x1 = 0.
"""

import numpy as np

__all__ = [
    "normalize_points",
    "estimate_fundamental_matrix",
    "sampson_distance",
    "epipolar_error",
    "estimate_fundamental_matrix_ransac",
    "synthetic_correspondences",
]


def _validate_points(pts, name):
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(
            f"{name} must have shape (N, 2), got shape {pts.shape}"
        )
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"{name} must contain only finite values")
    return pts


def _validate_pair(pts1, pts2, min_points=8):
    pts1 = _validate_points(pts1, "pts1")
    pts2 = _validate_points(pts2, "pts2")
    if pts1.shape != pts2.shape:
        raise ValueError(
            f"pts1 and pts2 must have the same shape, got "
            f"{pts1.shape} and {pts2.shape}"
        )
    if pts1.shape[0] < min_points:
        raise ValueError(
            f"need at least {min_points} correspondences, "
            f"got {pts1.shape[0]}"
        )
    return pts1, pts2


def normalize_points(pts):
    """Hartley normalization of 2-D points.

    Translates the centroid to the origin and scales isotropically so
    the mean distance of the points from the origin is sqrt(2).

    Returns (normalized_pts, T) where T is the 3x3 transform such that
    normalized homogeneous points = T @ homogeneous points.
    """
    pts = _validate_points(pts, "pts")
    if pts.shape[0] == 0:
        raise ValueError("normalize_points needs at least one point")
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    distances = np.sqrt(np.sum(centered ** 2, axis=1))
    mean_dist = distances.mean()
    if mean_dist == 0.0:
        raise ValueError(
            "cannot normalize points: all points are identical "
            "(mean distance from centroid is zero)"
        )
    scale = np.sqrt(2.0) / mean_dist
    T = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return centered * scale, T


def _to_homogeneous(pts):
    return np.hstack([pts, np.ones((pts.shape[0], 1))])


def estimate_fundamental_matrix(pts1, pts2):
    """Estimate F with the normalized 8-point algorithm.

    Hartley-normalizes both point sets, builds the linear system
    A f = 0 from x2^T F x1 = 0, solves it by SVD (smallest singular
    vector), enforces rank 2 by zeroing the smallest singular value
    of F, denormalizes, and returns F scaled to unit Frobenius norm.
    """
    pts1, pts2 = _validate_pair(pts1, pts2, min_points=8)

    pts1n, T1 = normalize_points(pts1)
    pts2n, T2 = normalize_points(pts2)
    x1 = _to_homogeneous(pts1n)
    x2 = _to_homogeneous(pts2n)

    # Row i of A: x2_i^T F x1_i = 0, with F flattened row-major.
    A = np.column_stack(
        [
            x2[:, 0] * x1[:, 0],
            x2[:, 0] * x1[:, 1],
            x2[:, 0],
            x2[:, 1] * x1[:, 0],
            x2[:, 1] * x1[:, 1],
            x2[:, 1],
            x1[:, 0],
            x1[:, 1],
            np.ones(pts1.shape[0]),
        ]
    )
    _, _, Vt = np.linalg.svd(A)
    F = Vt[-1].reshape(3, 3)

    # Enforce rank 2: zero the smallest singular value.
    U, S, Vt_f = np.linalg.svd(F)
    S[2] = 0.0
    F = U @ np.diag(S) @ Vt_f

    # Denormalize: F = T2^T F_norm T1.
    F = T2.T @ F @ T1

    norm = np.linalg.norm(F)
    if norm == 0.0:
        raise ValueError("estimated fundamental matrix is zero")
    return F / norm


def epipolar_error(F, pts1, pts2):
    """Algebraic epipolar error |x2^T F x1| per correspondence."""
    F = np.asarray(F, dtype=np.float64)
    if F.shape != (3, 3):
        raise ValueError(f"F must have shape (3, 3), got {F.shape}")
    pts1 = _validate_points(pts1, "pts1")
    pts2 = _validate_points(pts2, "pts2")
    if pts1.shape != pts2.shape:
        raise ValueError(
            f"pts1 and pts2 must have the same shape, got "
            f"{pts1.shape} and {pts2.shape}"
        )
    x1 = _to_homogeneous(pts1)
    x2 = _to_homogeneous(pts2)
    return np.abs(np.einsum("ij,jk,ik->i", x2, F, x1))


def sampson_distance(F, pts1, pts2):
    """First-order geometric (Sampson) error per correspondence.

    Sampson error = |x2^T F x1| / sqrt((Fx1)_x^2 + (Fx1)_y^2
    + (F^T x2)_x^2 + (F^T x2)_y^2), i.e. the algebraic error divided
    by the gradient magnitude -- an approximation of the distance
    (in point-coordinate units) from each point to its epipolar line.
    """
    F = np.asarray(F, dtype=np.float64)
    if F.shape != (3, 3):
        raise ValueError(f"F must have shape (3, 3), got {F.shape}")
    pts1 = _validate_points(pts1, "pts1")
    pts2 = _validate_points(pts2, "pts2")
    if pts1.shape != pts2.shape:
        raise ValueError(
            f"pts1 and pts2 must have the same shape, got "
            f"{pts1.shape} and {pts2.shape}"
        )
    x1 = _to_homogeneous(pts1)
    x2 = _to_homogeneous(pts2)
    Fx1 = x1 @ F.T
    Ftx2 = x2 @ F
    residual = np.einsum("ij,ij->i", x2, Fx1)
    denom = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    denom = np.where(denom == 0.0, np.finfo(float).tiny, denom)
    return np.abs(residual) / np.sqrt(denom)


def estimate_fundamental_matrix_ransac(pts1, pts2, threshold=1e-3,
                                        max_iters=1000, seed=0):
    """Robust F estimation with RANSAC + Sampson-error inliers.

    Repeatedly fits F to a random 8-point sample, scores all points
    by Sampson distance, and keeps the model with the most inliers
    (distance < threshold). Finally refits on all inliers of the
    best model and returns (F, inlier_mask).
    """
    pts1, pts2 = _validate_pair(pts1, pts2, min_points=8)
    if threshold <= 0:
        raise ValueError(f"threshold must be positive, got {threshold}")
    if max_iters < 1:
        raise ValueError(f"max_iters must be >= 1, got {max_iters}")

    n = pts1.shape[0]
    rng = np.random.default_rng(seed)
    best_mask = None
    best_count = -1

    for _ in range(int(max_iters)):
        sample = rng.choice(n, size=8, replace=False)
        try:
            F_candidate = estimate_fundamental_matrix(
                pts1[sample], pts2[sample]
            )
        except ValueError:
            continue
        mask = sampson_distance(F_candidate, pts1, pts2) < threshold
        count = int(mask.sum())
        if count > best_count:
            best_count = count
            best_mask = mask
            if best_count == n:
                break

    if best_mask is None or best_count < 8:
        # No usable sample: fall back to fitting all points.
        F = estimate_fundamental_matrix(pts1, pts2)
        mask = sampson_distance(F, pts1, pts2) < threshold
        return F, mask

    # Refit on all inliers of the best model.
    F = estimate_fundamental_matrix(pts1[best_mask], pts2[best_mask])
    mask = sampson_distance(F, pts1, pts2) < threshold
    return F, mask


def synthetic_correspondences(n_inliers=60, n_outliers=20, seed=0):
    """Generate synthetic correspondences from a random rank-2 F.

    Picks a random rank-2 fundamental matrix, samples x1 uniformly
    in [0, 100]^2, computes the epipolar line l2 = F x1, picks x2 on
    that line, then adds uniformly random outlier pairs. The returned
    points are shuffled, so inliers/outliers are interleaved.

    Returns (pts1, pts2, F_true, inlier_mask) with F_true scaled to
    unit Frobenius norm.
    """
    if n_inliers < 8:
        raise ValueError(
            f"need at least 8 inliers, got {n_inliers}"
        )
    if n_outliers < 0:
        raise ValueError(f"n_outliers must be >= 0, got {n_outliers}")

    rng = np.random.default_rng(seed)

    # Random rank-2 F: random 3x3, zero its smallest singular value.
    F_rand = rng.standard_normal((3, 3))
    U, S, Vt = np.linalg.svd(F_rand)
    S[2] = 0.0
    F_true = U @ np.diag(S) @ Vt
    F_true = F_true / np.linalg.norm(F_true)

    pts1_in, pts2_in = [], []
    while len(pts1_in) < n_inliers:
        x1 = rng.uniform(0.0, 100.0, size=2)
        x1h = np.array([x1[0], x1[1], 1.0])
        line = F_true @ x1h  # epipolar line l2 = (a, b, c)
        a, b, c = line
        if np.hypot(a, b) < 1e-8:
            continue
        # A point on the line: (-c/a, 0) if |a| >= |b| else (0, -c/b).
        if abs(a) >= abs(b):
            base = np.array([-c / a, 0.0])
        else:
            base = np.array([0.0, -c / b])
        direction = np.array([-b, a]) / np.hypot(a, b)
        t = rng.uniform(-50.0, 50.0)
        x2 = base + t * direction
        if not np.all(np.isfinite(x2)) or np.max(np.abs(x2)) > 500.0:
            continue
        pts1_in.append(x1)
        pts2_in.append(x2)

    pts1 = np.array(pts1_in)
    pts2 = np.array(pts2_in)
    if n_outliers:
        out1 = rng.uniform(0.0, 100.0, size=(n_outliers, 2))
        out2 = rng.uniform(0.0, 100.0, size=(n_outliers, 2))
        pts1 = np.vstack([pts1, out1])
        pts2 = np.vstack([pts2, out2])

    inlier_mask = np.zeros(pts1.shape[0], dtype=bool)
    inlier_mask[:n_inliers] = True

    # Shuffle so inliers and outliers are interleaved.
    perm = rng.permutation(pts1.shape[0])
    return pts1[perm], pts2[perm], F_true, inlier_mask[perm]
