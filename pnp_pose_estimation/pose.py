"""Perspective-n-Point (PnP) pose estimation from scratch (numpy only).

Given 2D-3D correspondences and known camera intrinsics, recover the
camera pose (rotation R and translation t) that maps world points into
the camera frame. The estimator is the Direct Linear Transform (DLT):
each correspondence contributes two linear equations in the 12 entries
of the projection matrix, the system is solved with an SVD, and the
rotation is recovered by orthonormalization (again via SVD).
"""

import numpy as np

__all__ = [
    "estimate_pose_pnp",
    "mean_reprojection_error",
    "project_points",
    "reprojection_error",
    "rotation_error_degrees",
    "synthetic_pnp_scene",
]


def _as_float_array(a, name):
    arr = np.asarray(a, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def project_points(points_3d, K, R, t):
    """Project 3D world points to pixel coordinates.

    Parameters
    ----------
    points_3d : (N, 3) array of world points.
    K : (3, 3) camera intrinsic matrix.
    R : (3, 3) rotation matrix (world -> camera).
    t : (3,) translation vector.

    Returns
    -------
    (N, 2) array of pixel coordinates (u, v).

    Raises
    ------
    ValueError
        If shapes are wrong or any point lies behind the camera (z <= 0
        in the camera frame).
    """
    points_3d = _as_float_array(points_3d, "points_3d")
    K = _as_float_array(K, "K")
    R = _as_float_array(R, "R")
    t = _as_float_array(t, "t")
    if points_3d.ndim != 2 or points_3d.shape[1] != 3:
        raise ValueError(
            f"points_3d must have shape (N, 3), got {points_3d.shape}."
        )
    if K.shape != (3, 3):
        raise ValueError(f"K must have shape (3, 3), got {K.shape}.")
    if R.shape != (3, 3):
        raise ValueError(f"R must have shape (3, 3), got {R.shape}.")
    if t.shape != (3,):
        raise ValueError(f"t must have shape (3,), got {t.shape}.")
    if points_3d.shape[0] == 0:
        raise ValueError("points_3d must contain at least one point.")

    # World -> camera frame.
    points_cam = points_3d @ R.T + t
    z = points_cam[:, 2]
    if np.any(z <= 0):
        raise ValueError(
            "All points must be in front of the camera (z > 0 in the "
            f"camera frame); got {int(np.sum(z <= 0))} point(s) with z <= 0."
        )
    points_h = points_cam @ K.T
    pixels = points_h[:, :2] / z[:, None]
    return pixels


def estimate_pose_pnp(points_3d, points_2d, K):
    """Estimate camera pose from 2D-3D correspondences (DLT + SVD).

    The 2D points are first normalized with K^-1, so the linear system
    directly estimates [R | t] (up to scale). Each correspondence
    contributes two rows from the cross-product constraint
    x_n x [R|t] X = 0, where x_n is the normalized image point and
    X the homogeneous world point. The 12-vector solution is the
    smallest right-singular vector of the stacked system; the rotation
    is then orthonormalized with an SVD (U Vt, with det forced to +1)
    and the translation rescaled to match.

    Parameters
    ----------
    points_3d : (N, 3) array of world points.
    points_2d : (N, 2) array of observed pixel coordinates.
    K : (3, 3) camera intrinsic matrix (must be invertible).

    Returns
    -------
    (R, t) : (3, 3) rotation matrix and (3,) translation vector.

    Raises
    ------
    ValueError
        If fewer than 6 correspondences are given, shapes mismatch,
        or K is singular.
    """
    points_3d = _as_float_array(points_3d, "points_3d")
    points_2d = _as_float_array(points_2d, "points_2d")
    K = _as_float_array(K, "K")
    if points_3d.ndim != 2 or points_3d.shape[1] != 3:
        raise ValueError(
            f"points_3d must have shape (N, 3), got {points_3d.shape}."
        )
    if points_2d.ndim != 2 or points_2d.shape[1] != 2:
        raise ValueError(
            f"points_2d must have shape (N, 2), got {points_2d.shape}."
        )
    if points_3d.shape[0] != points_2d.shape[0]:
        raise ValueError(
            "points_3d and points_2d must have the same number of rows: "
            f"got {points_3d.shape[0]} and {points_2d.shape[0]}."
        )
    n = points_3d.shape[0]
    if n < 6:
        raise ValueError(
            "PnP needs at least 6 point correspondences (DLT has 12 "
            f"unknowns, 2 equations per point); got {n}."
        )
    if K.shape != (3, 3):
        raise ValueError(f"K must have shape (3, 3), got {K.shape}.")
    try:
        K_inv = np.linalg.inv(K)
    except np.linalg.LinAlgError:
        raise ValueError("K must be invertible (it is singular).")
    if abs(np.linalg.det(K)) < 1e-12:
        raise ValueError("K must be invertible (determinant is ~0).")

    # Normalized image coordinates: x_n = K^-1 [u, v, 1]^T.
    points_2d_h = np.hstack([points_2d, np.ones((n, 1))])
    points_n = points_2d_h @ K_inv.T
    points_n = points_n[:, :2] / points_n[:, 2:3]

    # Homogeneous world points.
    X = np.hstack([points_3d, np.ones((n, 1))])

    # Build the 2N x 12 DLT system. For each point, with normalized
    # image point (x, y) and homogeneous world point X:
    #   x (p3 . X) - (p1 . X) = 0
    #   y (p3 . X) - (p2 . X) = 0
    # where p1, p2, p3 are the rows of [R | t].
    A = np.zeros((2 * n, 12))
    for i in range(n):
        x, y = points_n[i]
        Xi = X[i]
        A[2 * i] = np.concatenate([np.zeros(4), -Xi, y * Xi])
        A[2 * i + 1] = np.concatenate([Xi, np.zeros(4), -x * Xi])

    # Smallest right-singular vector solves min ||A p|| subject to ||p||=1.
    _, _, Vt = np.linalg.svd(A)
    P = Vt[-1].reshape(3, 4)

    # Resolve the sign/scale ambiguity: depths of the observed points
    # must be positive. Flip the whole matrix if they are negative.
    depths = (P @ X.T)[2]
    if np.median(depths) < 0:
        P = -P

    # Scale: the rotation part should have unit-norm columns.
    col_norms = np.linalg.norm(P[:, :3], axis=0)
    scale = float(np.mean(col_norms))
    if scale < 1e-12:
        raise ValueError(
            "DLT solution is degenerate (rotation part is ~zero); "
            "check that the correspondences are consistent."
        )
    M = P[:, :3] / scale
    t = P[:, 3] / scale

    # Orthonormalize the rotation: nearest rotation matrix via SVD.
    U, _, Vt_r = np.linalg.svd(M)
    R = U @ Vt_r
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt_r

    # Final sign check: reprojected depths must be positive; if the
    # scale came out negative, flip t (R is unaffected by the flip
    # because orthonormalization already fixed its handedness).
    depths = (points_3d @ R.T + t)[:, 2]
    if np.median(depths) < 0:
        t = -t

    return R, t


def reprojection_error(points_3d, points_2d, K, R, t):
    """Per-point reprojection error in pixels.

    Returns an (N,) array of Euclidean distances between the observed
    pixel coordinates and the projection of the 3D points under (K, R, t).
    """
    projected = project_points(points_3d, K, R, t)
    points_2d = _as_float_array(points_2d, "points_2d")
    if points_2d.shape != projected.shape:
        raise ValueError(
            "points_2d must have shape "
            f"{projected.shape}, got {points_2d.shape}."
        )
    return np.linalg.norm(projected - points_2d, axis=1)


def mean_reprojection_error(points_3d, points_2d, K, R, t):
    """Mean reprojection error in pixels (scalar float)."""
    return float(np.mean(reprojection_error(points_3d, points_2d, K, R, t)))


def rotation_error_degrees(R_est, R_true):
    """Angle (degrees) of the relative rotation R_true^T R_est.

    Returns 0 for identical rotations and 180 for opposite ones.
    """
    R_est = _as_float_array(R_est, "R_est")
    R_true = _as_float_array(R_true, "R_true")
    if R_est.shape != (3, 3) or R_true.shape != (3, 3):
        raise ValueError("Both rotations must have shape (3, 3).")
    R_err = R_true.T @ R_est
    cos_angle = (np.trace(R_err) - 1.0) / 2.0
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_angle)))


def synthetic_pnp_scene(n_points=30, seed=0):
    """Generate a synthetic noise-free PnP scene.

    Random intrinsics, a random rotation (via QR of a Gaussian matrix,
    det fixed to +1) and translation, and random 3D points in front of
    the camera. The 2D points are the exact projections (no noise).

    Returns (points_3d, points_2d, K, R_true, t_true).
    """
    if n_points < 1:
        raise ValueError("n_points must be at least 1.")
    rng = np.random.default_rng(seed)

    fx = float(rng.uniform(700, 900))
    fy = float(rng.uniform(700, 900))
    cx = float(rng.uniform(300, 340))
    cy = float(rng.uniform(220, 260))
    K = np.array([[fx, 0.0, cx],
                  [0.0, fy, cy],
                  [0.0, 0.0, 1.0]])

    # Random rotation: QR of a Gaussian matrix, det forced to +1.
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    R_true = Q
    t_true = np.array([rng.uniform(-0.5, 0.5),
                       rng.uniform(-0.5, 0.5),
                       rng.uniform(2.5, 4.5)])

    # Random points in the camera frame (in front of the camera),
    # then mapped back to world coordinates.
    points_cam = np.column_stack([
        rng.uniform(-1.5, 1.5, n_points),
        rng.uniform(-1.5, 1.5, n_points),
        rng.uniform(2.0, 5.0, n_points),
    ])
    points_3d = (points_cam - t_true) @ R_true
    points_2d = project_points(points_3d, K, R_true, t_true)
    return points_3d, points_2d, K, R_true, t_true
