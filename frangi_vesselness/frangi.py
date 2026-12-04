"""Frangi vesselness filter from scratch (numpy only).

Detects bright tubular structures (vessels) in a 2D grayscale image by
analysing the eigenvalues of the Gaussian-smoothed Hessian at several
scales, following Frangi et al. (1998).
"""

import math

import numpy as np

__all__ = ["hessian_eigenvalues", "frangi_vesselness", "vessel_mask"]


def _validate_image(image):
    """Return ``image`` as a 2D float array, or raise ValueError."""
    try:
        arr = np.asarray(image, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("image must be convertible to a float array") from exc
    if arr.ndim != 2:
        raise ValueError(f"image must be 2D, got {arr.ndim}D")
    if arr.size == 0:
        raise ValueError("image must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    return arr


def _validate_positive(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return number


def _gaussian_derivative_kernels(sigma):
    """Return 1D Gaussian, 1st- and 2nd-derivative kernels for ``sigma``.

    Kernels are truncated at 3 sigma. The 2nd-derivative kernel is
    re-centred to sum to exactly zero so a flat image stays flat.
    """
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    gauss = np.exp(-0.5 * (x / sigma) ** 2)
    gauss /= gauss.sum()
    first = -x / sigma ** 2 * gauss
    second = (x ** 2 / sigma ** 2 - 1.0) / sigma ** 2 * gauss
    second -= second.mean()  # exact zero sum: flat images stay flat
    return gauss, first, second


def _convolve_separable(image, kernel_x, kernel_y):
    """Convolve ``image`` with separable kernels (x = columns, y = rows).

    Replicate (edge) padding is used so flat regions stay flat.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    radius_x = (len(kernel_x) - 1) // 2
    radius_y = (len(kernel_y) - 1) // 2
    padded = np.pad(image, ((radius_y, radius_y), (radius_x, radius_x)),
                    mode="edge")
    # Convolve along columns.
    windows = sliding_window_view(padded, len(kernel_x), axis=1)
    tmp = np.tensordot(windows, kernel_x, axes=([2], [0]))
    # Convolve along rows.
    windows = sliding_window_view(tmp, len(kernel_y), axis=0)
    return np.tensordot(windows, kernel_y, axes=([2], [0]))


def hessian_eigenvalues(image, sigma):
    """Eigenvalues of the Gaussian-smoothed Hessian at scale ``sigma``.

    Second derivatives are computed with separable Gaussian-derivative
    kernels and scale-normalised by ``sigma**2``. Returns
    ``(lambda1, lambda2)`` sorted so ``|lambda1| <= |lambda2|`` at every
    pixel.
    """
    arr = _validate_image(image)
    sigma = _validate_positive(sigma, "sigma")
    gauss, first, second = _gaussian_derivative_kernels(sigma)
    scale = sigma ** 2
    dxx = scale * _convolve_separable(arr, second, gauss)
    dyy = scale * _convolve_separable(arr, gauss, second)
    dxy = scale * _convolve_separable(arr, first, first)

    trace = dxx + dyy
    det = dxx * dyy - dxy * dxy
    disc = np.sqrt(np.maximum(trace * trace - 4.0 * det, 0.0))
    lam_plus = 0.5 * (trace + disc)
    lam_minus = 0.5 * (trace - disc)
    # Sort by magnitude: |lambda1| <= |lambda2|.
    swap = np.abs(lam_plus) > np.abs(lam_minus)
    lambda1 = np.where(swap, lam_minus, lam_plus)
    lambda2 = np.where(swap, lam_plus, lam_minus)
    return lambda1, lambda2


def _vesselness_at_scale(image, sigma, beta, c):
    """Frangi vesselness at a single scale (bright tubular structures)."""
    lambda1, lambda2 = hessian_eigenvalues(image, sigma)
    rb = np.abs(lambda1) / np.maximum(np.abs(lambda2), 1e-12)
    structureness = np.sqrt(lambda1 ** 2 + lambda2 ** 2)
    response = (np.exp(-rb ** 2 / (2.0 * beta ** 2))
                * (1.0 - np.exp(-structureness ** 2 / (2.0 * c ** 2))))
    # Bright structures only: the larger-magnitude eigenvalue must be
    # negative (dark tube on bright background gives lambda2 > 0).
    return np.where(lambda2 < 0, response, 0.0)


def frangi_vesselness(image, sigmas, beta=0.5, c=15.0):
    """Multi-scale Frangi vesselness, max over ``sigmas``.

    Returns a float array the same shape as ``image`` with values in
    [0, 1]; 1 means a bright tubular structure of a matching width.
    """
    arr = _validate_image(image)
    if sigmas is None:
        raise ValueError("sigmas must be a non-empty sequence")
    try:
        sigmas = [float(s) for s in sigmas]
    except (TypeError, ValueError) as exc:
        raise ValueError("sigmas must be a non-empty sequence of numbers") from exc
    if len(sigmas) == 0:
        raise ValueError("sigmas must be non-empty")
    for s in sigmas:
        if not math.isfinite(s) or s <= 0:
            raise ValueError(f"every sigma must be > 0, got {s!r}")
    beta = _validate_positive(beta, "beta")
    c = _validate_positive(c, "c")

    best = np.zeros(arr.shape, dtype=np.float64)
    for sigma in sigmas:
        response = _vesselness_at_scale(arr, sigma, beta, c)
        np.maximum(best, response, out=best)
    return np.clip(best, 0.0, 1.0)


def vessel_mask(vesselness, threshold):
    """Boolean mask of pixels with vesselness >= ``threshold``."""
    arr = _validate_image(vesselness)
    try:
        threshold = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold must be a number") from exc
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")
    return arr >= threshold
