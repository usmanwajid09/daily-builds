"""Weighted least squares (WLS) edge-preserving smoothing.

Farbman et al. (2008): minimise
``sum (u - I)^2 + lambda * sum a_x (du/dx)^2 + a_y (du/dy)^2`` where
the affinities ``a = 1 / (|dI|^alpha + eps)`` are tiny across strong
edges, so smoothing does not cross them.  The linear system
``(I + lambda L) u = I`` is solved with a hand-written conjugate
gradient method that only applies the operator (no dense matrix), so
it scales to reasonably sized images.

Images are 2-D grayscale float arrays in ``[0, 1]`` or ``[0, 255]``
(scale preserved); ``eps`` is in squared-gradient units, so for
``[0, 255]`` images pass a proportionally larger ``eps``.
"""
import numpy as np


def _validate(image, lambda_, alpha, eps, max_iter, tol):
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"image must be 2-D grayscale, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    if not np.isfinite(lambda_) or lambda_ < 0:
        raise ValueError(f"lambda_ must be non-negative, got {lambda_}")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError(f"max_iter must be a positive integer, got {max_iter}")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError(f"tol must be positive, got {tol}")
    return arr


def affinity_weights(image, alpha=1.2, eps=1e-4):
    """Return (a_x, a_y) edge affinities between adjacent pixels.

    ``a_x`` has shape (H, W-1) (horizontal neighbours), ``a_y`` shape
    (H-1, W).  Large where the image is flat, small across edges.
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"image must be 2-D grayscale, got shape {img.shape}")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    a_x = 1.0 / (np.abs(np.diff(img, axis=1)) ** alpha + eps)
    a_y = 1.0 / (np.abs(np.diff(img, axis=0)) ** alpha + eps)
    return a_x, a_y


def _apply_operator(u, a_x, a_y, lambda_):
    """Compute (I + lambda L) u for the WLS Laplacian L."""
    out = u.copy()
    flux_x = a_x * np.diff(u, axis=1)
    out[:, :-1] -= lambda_ * flux_x
    out[:, 1:] += lambda_ * flux_x
    flux_y = a_y * np.diff(u, axis=0)
    out[:-1, :] -= lambda_ * flux_y
    out[1:, :] += lambda_ * flux_y
    return out


def weighted_least_squares_filter(image, lambda_=0.2, alpha=1.2, eps=1e-4,
                                  max_iter=200, tol=1e-8):
    """Smooth ``image`` with WLS edge-preserving regularisation.

    ``lambda_`` controls smoothing strength (0 returns the input),
    ``alpha`` how sharply affinity drops at edges.  Solved by
    conjugate gradient to relative residual ``tol``.  Returns a
    float64 array of the same shape and scale as the input.
    """
    img = _validate(image, lambda_, alpha, eps, max_iter, tol)
    if lambda_ == 0:
        return img.copy()
    a_x, a_y = affinity_weights(img, alpha, eps)
    # Conjugate gradient on (I + lambda L) u = img, starting at img.
    u = img.copy()
    r = img - _apply_operator(u, a_x, a_y, lambda_)
    p = r.copy()
    rs = float(np.sum(r * r))
    target = tol ** 2 * max(1.0, float(np.sum(img * img)))
    for _ in range(max_iter):
        if rs <= target:
            break
        ap = _apply_operator(p, a_x, a_y, lambda_)
        denom = float(np.sum(p * ap))
        if denom <= 0:
            break
        step = rs / denom
        u = u + step * p
        r = r - step * ap
        rs_new = float(np.sum(r * r))
        p = r + (rs_new / rs) * p
        rs = rs_new
    return u
