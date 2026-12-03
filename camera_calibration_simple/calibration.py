"""Pinhole camera model: projection, DLT calibration, reprojection error.

A 3D point X projects to a 2D pixel x as::

    x_h ~ K [R | t] X_h

with intrinsics K (fx, fy, cx, cy), rotation R and translation t.
:func:`calibrate_dlt` recovers K, R, t from 3D/2D correspondences via
the Direct Linear Transform (SVD) followed by RQ decomposition of the
projection matrix.
"""

import numpy as np

__all__ = ["project_points", "calibrate_dlt", "reprojection_error",
           "rotation_matrix"]


def _validate_points3d(points, min_points=1):
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("3D points must have shape (N, 3), got %s" % (pts.shape,))
    if pts.shape[0] < min_points:
        raise ValueError("need at least %d 3D points, got %d" % (min_points, pts.shape[0]))
    return pts


def _validate_points2d(points):
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("2D points must have shape (N, 2), got %s" % (pts.shape,))
    return pts


def rotation_matrix(rx, ry, rz):
    """Rotation matrix from Euler angles (radians, applied X then Y then Z)."""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _validate_K(K):
    K = np.asarray(K, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError("K must be 3x3, got shape %s" % (K.shape,))
    if K[2, 2] == 0:
        raise ValueError("K[2, 2] must be non-zero")
    return K


def _validate_Rt(R, t):
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(3)
    if R.shape != (3, 3):
        raise ValueError("R must be 3x3, got shape %s" % (R.shape,))
    if t.shape != (3,):
        raise ValueError("t must have 3 elements, got shape %s" % (t.shape,))
    return R, t


def project_points(points3d, K, R, t):
    """Project (N, 3) world points to (N, 2) pixel coordinates."""
    pts = _validate_points3d(points3d)
    K = _validate_K(K)
    R, t = _validate_Rt(R, t)
    cam = (R @ pts.T).T + t
    if np.any(cam[:, 2] <= 0):
        raise ValueError("all points must be in front of the camera (Z > 0)")
    pix = (K @ cam.T).T
    return pix[:, :2] / pix[:, 2:3]


def _rq_decomposition(M):
    """RQ decomposition of a 3x3 matrix: M = K @ R, K upper triangular.

    Sign fix: flipping column i of K and row i of R leaves K @ R
    unchanged (K D)(D R) = K R since D is diagonal with +-1 entries.
    """
    Q, Rq = np.linalg.qr(np.flip(M.T))
    K = np.flip(Rq.T)
    R = np.flip(Q.T)
    for i in range(3):
        if K[i, i] < 0:
            K[:, i] *= -1
            R[i, :] *= -1
    return K, R


def calibrate_dlt(points3d, points2d):
    """Recover (K, R, t) from 3D/2D correspondences.

    Solves the DLT system by SVD, then splits the projection matrix
    P = K [R | t] (up to scale) with an RQ decomposition. Returns
    ``(K, R, t)`` with K normalised so K[2, 2] == 1 and R a proper
    rotation (det +1). Noise-free correspondences recover the true
    camera (up to the usual scale ambiguity, fixed by K[2, 2] == 1).
    """
    pts3 = _validate_points3d(points3d, min_points=6)
    pts2 = _validate_points2d(points2d)
    if pts3.shape[0] != pts2.shape[0]:
        raise ValueError("need the same number of 3D and 2D points, got %d and %d"
                         % (pts3.shape[0], pts2.shape[0]))
    n = pts3.shape[0]
    A = np.zeros((2 * n, 12))
    for i in range(n):
        X, Y, Z = pts3[i]
        u, v = pts2[i]
        A[2 * i] = [X, Y, Z, 1, 0, 0, 0, 0, -u * X, -u * Y, -u * Z, -u]
        A[2 * i + 1] = [0, 0, 0, 0, X, Y, Z, 1, -v * X, -v * Y, -v * Z, -v]
    _, _, Vt = np.linalg.svd(A)
    P = Vt[-1].reshape(3, 4)
    K, R = _rq_decomposition(P[:, :3])
    if np.linalg.det(R) < 0:
        # Flip last row of R / last column of K: K @ R unchanged, det(R) flips.
        K[:, 2] *= -1
        R[2, :] *= -1
    # t must be solved with the un-normalised K: P = a * K_norm [R | t]
    # with a = K[2, 2], so solve(K, P[:, 3]) already gives the right t.
    t = np.linalg.solve(K, P[:, 3])
    K = K / K[2, 2]
    return K, R, t


def reprojection_error(points3d, points2d, K, R, t):
    """Mean Euclidean reprojection error in pixels."""
    pts3 = _validate_points3d(points3d)
    pts2 = _validate_points2d(points2d)
    if pts3.shape[0] != pts2.shape[0]:
        raise ValueError("need the same number of 3D and 2D points, got %d and %d"
                         % (pts3.shape[0], pts2.shape[0]))
    projected = project_points(pts3, K, R, t)
    return float(np.mean(np.linalg.norm(projected - pts2, axis=1)))
