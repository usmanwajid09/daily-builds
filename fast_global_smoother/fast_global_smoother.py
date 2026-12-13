"""Fast global smoother (FGS), Min et al. (IEEE TIP 2014).

Approximates the global WLS edge-preserving smoother by alternating
1-D weighted-least-squares smoothing along rows and columns.  Each 1-D
problem is tridiagonal and solved exactly with the Thomas algorithm
(vectorised over all rows/columns at once); a few alternations with a
decreasing lambda schedule approach the 2-D solution at a fraction of
the cost.

Images are 2-D grayscale float arrays in ``[0, 1]`` or ``[0, 255]``
(scale preserved); ``sigma`` is in intensity units.
"""
import numpy as np


def _validate(image, lambda_, sigma, iterations):
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"image must be 2-D grayscale, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    if not np.isfinite(lambda_) or lambda_ < 0:
        raise ValueError(f"lambda_ must be non-negative, got {lambda_}")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError(f"iterations must be a positive integer, got {iterations}")
    return arr


def _solve_tridiagonal(lower, diag, upper, rhs):
    """Thomas algorithm; arrays are (n_lines, n), solved along axis 1."""
    n = rhs.shape[1]
    c = np.zeros_like(rhs)
    d = np.zeros_like(rhs)
    denom = diag[:, 0]
    c[:, 0] = upper[:, 0] / denom
    d[:, 0] = rhs[:, 0] / denom
    for i in range(1, n):
        denom = diag[:, i] - lower[:, i] * c[:, i - 1]
        c[:, i] = upper[:, i] / denom if i < n - 1 else 0.0
        d[:, i] = (rhs[:, i] - lower[:, i] * d[:, i - 1]) / denom
    x = np.zeros_like(rhs)
    x[:, -1] = d[:, -1]
    for i in range(n - 2, -1, -1):
        x[:, i] = d[:, i] - c[:, i] * x[:, i + 1]
    return x


def _smooth_1d(lines, guide_lines, lambda_, sigma):
    """1-D WLS smoothing of each row of ``lines`` guided by ``guide_lines``."""
    if lines.shape[1] == 1:
        return lines.copy()
    diff = guide_lines[:, 1:] - guide_lines[:, :-1]
    w = np.exp(-diff ** 2 / (2.0 * sigma ** 2))  # edge affinity
    lw = lambda_ * w
    diag = np.ones_like(lines)
    diag[:, :-1] += lw
    diag[:, 1:] += lw
    lower = np.zeros_like(lines); lower[:, 1:] = -lw
    upper = np.zeros_like(lines); upper[:, :-1] = -lw
    return _solve_tridiagonal(lower, diag, upper, lines)


def fast_global_smoother(image, lambda_=100.0, sigma=0.1, iterations=3):
    """Smooth ``image`` with the fast global smoother.

    ``lambda_`` controls smoothing strength (larger = smoother; the
    FGS schedule divides it across iterations), ``sigma`` is the
    intensity scale below which differences count as texture rather
    than edges (0.1 suits ``[0, 1]`` images; use ~25 for ``[0, 255]``).
    Returns float64, same shape and scale as the input.
    """
    img = _validate(image, lambda_, sigma, iterations)
    if lambda_ == 0:
        return img.copy()
    out = img.copy()
    for i in range(iterations):
        # Geometric lambda schedule across alternations (Min et al.).
        lam = lambda_ / (2.0 ** (iterations - i - 1)) \
            if iterations > 1 else lambda_
        out = _smooth_1d(out, img, lam, sigma)              # rows
        out = _smooth_1d(out.T, img.T, lam, sigma).T        # columns
    return out
