"""Structure tensor analysis, from scratch (numpy only).

The structure tensor summarises local gradient directions.  From image
gradients ``(gx, gy)`` it forms, per pixel, the 2x2 matrix::

    S = [[<gx*gx>, <gx*gy>],
         [<gx*gy>, <gy*gy>]]

where ``<>`` is Gaussian smoothing at scale ``sigma``.  Its eigenvalues
``lambda1 >= lambda2 >= 0`` classify local structure: both small =
flat, one large = edge, both large = corner/texture.  Derived maps:
Harris and Shi-Tomasi cornerness, coherence (how aligned gradients
are, 0-1) and dominant orientation.

Images are 2D grayscale numpy arrays, float in ``[0, 1]`` or ``uint8``
in ``[0, 255]``; eigenvalue magnitudes scale with amplitude squared,
while coherence and orientation are amplitude-invariant.  Gradients
use Sobel kernels normalised by 1/8; smoothing uses replicate padding.
"""

import numpy as np


def _validate_image(image, name="image"):
    arr = np.asarray(image)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D grayscale, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _validate_sigma(sigma):
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float, np.floating)):
        raise ValueError(f"sigma must be a positive number, got {sigma!r}")
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"sigma must be a positive number, got {sigma}")
    return sigma


def _convolve2d(image, kernel):
    radius = kernel.shape[0] // 2
    padded = np.pad(image, radius, mode="edge")
    out = np.zeros_like(image)
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            if kernel[i, j] != 0.0:
                out += kernel[i, j] * padded[i:i + image.shape[0],
                                              j:j + image.shape[1]]
    return out


def _gaussian_blur(image, sigma):
    radius = int(np.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    # Separable: columns then rows.
    padded = np.pad(image, ((0, 0), (radius, radius)), mode="edge")
    tmp = sum(w * padded[:, i:i + image.shape[1]] for i, w in enumerate(kernel))
    padded = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    return sum(w * padded[i:i + image.shape[0], :] for i, w in enumerate(kernel))


def image_gradients(image):
    """Return ``(gx, gy)`` Sobel gradients (x = columns, y = rows).

    Kernels are normalised by 1/8, so a unit step edge gives a peak
    gradient magnitude of 0.5.  Replicate padding is used at borders.
    """
    arr = _validate_image(image)
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64) / 8.0
    sobel_y = sobel_x.T.copy()
    return _convolve2d(arr, sobel_x), _convolve2d(arr, sobel_y)


def structure_tensor(image, sigma=1.0):
    """Return ``(Sxx, Sxy, Syy)``, the smoothed gradient outer products.

    ``sigma`` is the Gaussian integration scale; larger values pool
    gradient evidence over a wider neighbourhood.
    """
    arr = _validate_image(image)
    sigma = _validate_sigma(sigma)
    gx, gy = image_gradients(arr)
    return (_gaussian_blur(gx * gx, sigma),
            _gaussian_blur(gx * gy, sigma),
            _gaussian_blur(gy * gy, sigma))


def _validate_tensor(Sxx, Sxy, Syy):
    parts = [_validate_image(a, name) for a, name in
             ((Sxx, "Sxx"), (Sxy, "Sxy"), (Syy, "Syy"))]
    if not (parts[0].shape == parts[1].shape == parts[2].shape):
        raise ValueError(
            f"Sxx, Sxy, Syy must have equal shapes, got "
            f"{parts[0].shape}, {parts[1].shape}, {parts[2].shape}")
    return parts


def eigenvalues(Sxx, Sxy, Syy):
    """Return ``(lambda1, lambda2)`` with ``lambda1 >= lambda2``.

    Closed form for a symmetric 2x2 matrix.  Tiny negative values from
    floating-point round-off are clipped to 0.
    """
    Sxx, Sxy, Syy = _validate_tensor(Sxx, Sxy, Syy)
    trace = Sxx + Syy
    disc = np.sqrt(np.maximum((Sxx - Syy) ** 2 + 4.0 * Sxy ** 2, 0.0))
    lambda1 = np.maximum(0.5 * (trace + disc), 0.0)
    lambda2 = np.maximum(0.5 * (trace - disc), 0.0)
    return lambda1, lambda2


def harris_response(image, sigma=1.0, k=0.04):
    """Return the Harris cornerness map ``det(S) - k * trace(S)**2``.

    Large positive at corners, negative along straight edges, ~0 in
    flat regions.  ``k`` is typically 0.04-0.06 and must lie in
    ``[0, 0.5]``.
    """
    if isinstance(k, bool) or not isinstance(k, (int, float, np.floating)):
        raise ValueError(f"k must be a number in [0, 0.5], got {k!r}")
    k = float(k)
    if not np.isfinite(k) or not 0.0 <= k <= 0.5:
        raise ValueError(f"k must be a number in [0, 0.5], got {k}")
    Sxx, Sxy, Syy = structure_tensor(image, sigma)
    det = Sxx * Syy - Sxy ** 2
    trace = Sxx + Syy
    return det - k * trace ** 2


def shi_tomasi_response(image, sigma=1.0):
    """Return the Shi-Tomasi cornerness map: the smaller eigenvalue.

    Large only where gradients are strong in *two* directions, i.e.
    at corners and textured patches.
    """
    return eigenvalues(*structure_tensor(image, sigma))[1]


def coherence_map(image, sigma=1.0):
    """Return coherence in ``[0, 1]``: ``((l1-l2)/(l1+l2))**2``.

    Near 1 along a straight edge (all gradients aligned), near 0 in
    flat regions and at isotropic corners/texture.  Defined as 0
    where the total gradient energy is negligible (<= 1e-12), so
    floating-point noise in a flat region cannot fake coherence.
    """
    lambda1, lambda2 = eigenvalues(*structure_tensor(image, sigma))
    total = lambda1 + lambda2
    out = np.zeros_like(total)
    np.divide((lambda1 - lambda2) ** 2, total ** 2, out=out,
              where=total > 1e-12)
    return out


def orientation_map(image, sigma=1.0):
    """Return dominant gradient orientation in radians, in ``(-pi/2, pi/2]``.

    ``0`` means gradients point along +x (a vertical edge); ``+/-pi/2``
    means gradients point along y (a horizontal edge).  Orientation is
    modulo pi because ``g`` and ``-g`` describe the same edge.
    """
    Sxx, Sxy, Syy = structure_tensor(image, sigma)
    return 0.5 * np.arctan2(2.0 * Sxy, Sxx - Syy)
