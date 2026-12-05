"""Iterative Closest Point (ICP) point-cloud registration from scratch.

Only numpy + stdlib. No scipy, no OpenCV, no matplotlib.

Algorithm
---------
Given a ``source`` cloud and a ``target`` cloud, ICP repeats:

1. **Correspondences** — for every (currently transformed) source point,
   find the nearest target point (:func:`nearest_neighbours`).
2. **Kabsch step** — compute the rotation ``R`` and translation ``t``
   that best align the matched pairs in the least-squares sense
   (:func:`best_rigid_transform`). This uses the SVD of the cross-
   covariance matrix ``H = X_centered.T @ Y_centered``; ``R = V @ U.T``
   with a sign flip on the last column of ``V`` if ``det(R) < 0`` so the
   result is a proper rotation (no reflection).
3. **Update** — apply the new transform to the source and accumulate it
   into the total transform.

The loop stops when the change in RMS error between iterations falls
below ``tolerance`` (convergence) or ``max_iterations`` is reached.

:func:`icp` returns ``(R, t, history)`` where ``history`` is the list of
RMS errors, one per iteration, so ``history[-1]`` is the final RMS error.
"""

import numpy as np


def _validate_cloud(points, name="points"):
    """Validate a point cloud: 2D float array of shape (N, D), N > 0."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array of shape (N, D), "
                         f"got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def nearest_neighbours(source, target):
    """Return, for each source point, the index of its nearest target point.

    Parameters
    ----------
    source : array-like, shape (N, D)
    target : array-like, shape (M, D)

    Returns
    -------
    indices : ndarray, shape (N,) of int
        ``indices[i]`` is the index into ``target`` of the point closest
        to ``source[i]`` (Euclidean distance).

    Notes
    -----
    Implemented with numpy broadcasting in chunks of 256 source points
    at a time, so memory stays bounded for large clouds. No scipy.
    """
    source = _validate_cloud(source, "source")
    target = _validate_cloud(target, "target")
    if source.shape[1] != target.shape[1]:
        raise ValueError(
            f"source and target must have the same dimension, got "
            f"{source.shape[1]} and {target.shape[1]}")

    indices = np.empty(source.shape[0], dtype=np.int64)
    chunk = 256
    for start in range(0, source.shape[0], chunk):
        block = source[start:start + chunk]              # (B, D)
        # Squared distances via ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        sq = (np.sum(block ** 2, axis=1, keepdims=True)
              + np.sum(target ** 2, axis=1)
              - 2.0 * block @ target.T)
        np.maximum(sq, 0.0, out=sq)  # guard against tiny negative round-off
        indices[start:start + chunk] = np.argmin(sq, axis=1)
    return indices


def best_rigid_transform(source, target):
    """Best rigid transform aligning ``source`` onto ``target`` (Kabsch).

    Parameters
    ----------
    source, target : array-like, shape (N, D)
        Matched point pairs, same order: ``source[i]`` corresponds to
        ``target[i]``. At least ``D`` points are required.

    Returns
    -------
    R : ndarray, shape (D, D)
        Rotation matrix (orthogonal, ``det(R) == +1``).
    t : ndarray, shape (D,)
        Translation vector, so ``target ~= source @ R.T + t``
        (equivalently ``(R @ source.T).T + t``).
    """
    source = _validate_cloud(source, "source")
    target = _validate_cloud(target, "target")
    if source.shape != target.shape:
        raise ValueError(
            f"source and target must have the same shape, got "
            f"{source.shape} and {target.shape}")
    if source.shape[0] < source.shape[1]:
        raise ValueError(
            f"need at least D={source.shape[1]} points to determine a "
            f"{source.shape[1]}D rigid transform, got {source.shape[0]}")

    centroid_x = source.mean(axis=0)
    centroid_y = target.mean(axis=0)
    x_centered = source - centroid_x
    y_centered = target - centroid_y

    h = x_centered.T @ y_centered
    u, _s, vt = np.linalg.svd(h)
    v = vt.T
    r = v @ u.T
    if np.linalg.det(r) < 0:  # reflection -> flip last column of V
        v[:, -1] *= -1
        r = v @ u.T
    t = centroid_y - r @ centroid_x
    return r, t


def apply_transform(points, R, t):
    """Apply a rigid transform: ``(R @ points.T).T + t``.

    Parameters
    ----------
    points : array-like, shape (N, D)
    R : array-like, shape (D, D)
    t : array-like, shape (D,)

    Returns
    -------
    transformed : ndarray, shape (N, D)
    """
    points = _validate_cloud(points, "points")
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] != R.shape[1] \
            or R.shape[0] != points.shape[1]:
        raise ValueError(f"R must be a ({points.shape[1]}, {points.shape[1]}) "
                         f"matrix, got shape {R.shape}")
    if t.shape != (points.shape[1],):
        raise ValueError(f"t must have shape ({points.shape[1]},), "
                         f"got {t.shape}")
    return (R @ points.T).T + t


def rms_error(source, target):
    """Root mean square Euclidean distance between matched point pairs.

    ``source`` and ``target`` must have the same shape; pair ``i`` is
    compared with pair ``i``. Returns 0.0 for identical clouds.
    """
    source = _validate_cloud(source, "source")
    target = _validate_cloud(target, "target")
    if source.shape != target.shape:
        raise ValueError(
            f"source and target must have the same shape, got "
            f"{source.shape} and {target.shape}")
    return float(np.sqrt(np.mean(np.sum((source - target) ** 2, axis=1))))


def icp(source, target, max_iterations=50, tolerance=1e-6,
        initial_R=None, initial_t=None):
    """Register ``source`` onto ``target`` with Iterative Closest Point.

    Parameters
    ----------
    source, target : array-like, shape (N, D) / (M, D)
    max_iterations : int, default 50
    tolerance : float, default 1e-6
        Stop when the change in RMS error between iterations is smaller
        than this.
    initial_R, initial_t : optional starting transform applied to the
        source before the first iteration (defaults: identity / zero).

    Returns
    -------
    R : ndarray, shape (D, D)
        Total rotation mapping the original source onto the target.
    t : ndarray, shape (D,)
        Total translation.
    history : list of float
        RMS error after each iteration; ``history[-1]`` is the final
        RMS error and ``len(history)`` is the number of iterations run.

    Raises
    ------
    ValueError
        If either cloud is empty, the dimensions do not match, or
        ``max_iterations`` / ``tolerance`` are not positive.
    """
    source = _validate_cloud(source, "source")
    target = _validate_cloud(target, "target")
    if source.shape[1] != target.shape[1]:
        raise ValueError(
            f"source and target must have the same dimension, got "
            f"{source.shape[1]} and {target.shape[1]}")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")

    dim = source.shape[1]
    total_R = np.eye(dim) if initial_R is None else np.asarray(initial_R, dtype=np.float64)
    total_t = np.zeros(dim) if initial_t is None else np.asarray(initial_t, dtype=np.float64)
    if total_R.shape != (dim, dim):
        raise ValueError(f"initial_R must have shape ({dim}, {dim}), "
                         f"got {total_R.shape}")
    if total_t.shape != (dim,):
        raise ValueError(f"initial_t must have shape ({dim},), got {total_t.shape}")

    current = apply_transform(source, total_R, total_t)
    history = []
    prev_rms = None
    for _ in range(max_iterations):
        indices = nearest_neighbours(current, target)
        matched = target[indices]
        step_R, step_t = best_rigid_transform(current, matched)
        current = apply_transform(current, step_R, step_t)
        total_R = step_R @ total_R
        total_t = step_R @ total_t + step_t
        error = rms_error(current, matched)
        history.append(error)
        if prev_rms is not None and abs(prev_rms - error) < tolerance:
            break
        prev_rms = error
    return total_R, total_t, history


def synthetic_clouds(n_points=200, seed=0):
    """Random source cloud and a transformed, slightly noisy copy.

    A random rotation (axis-angle, angle uniformly drawn between 10 and
    30 degrees — ICP is a *local* method, so the true transform must lie
    inside its basin of convergence) and a random translation in [-1, 1]
    map the source onto the target, plus Gaussian noise with sigma 0.01.

    Returns
    -------
    source : ndarray, shape (n_points, 3)
    target : ndarray, shape (n_points, 3)
    R_true : ndarray, shape (3, 3)
    t_true : ndarray, shape (3,)
    """
    rng = np.random.default_rng(seed)
    source = rng.normal(size=(n_points, 3))

    # Modest rotation: random axis, angle 10-30 degrees.
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = np.radians(rng.uniform(10.0, 30.0))
    kx, ky, kz = axis
    k_cross = np.array([[0.0, -kz, ky],
                        [kz, 0.0, -kx],
                        [-ky, kx, 0.0]])
    r_true = (np.eye(3) * np.cos(angle)
              + (1.0 - np.cos(angle)) * np.outer(axis, axis)
              + np.sin(angle) * k_cross)
    t_true = rng.uniform(-1.0, 1.0, size=3)

    target = apply_transform(source, r_true, t_true)
    target = target + rng.normal(scale=0.01, size=target.shape)
    return source, target, r_true, t_true
