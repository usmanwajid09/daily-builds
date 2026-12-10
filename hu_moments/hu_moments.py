"""Image moments and Hu invariant moments, from scratch (numpy only).

Coordinates follow image convention: ``x`` is the column index and
``y`` is the row index.  Raw moments are ``m_pq = sum(x^p y^q I(x, y))``;
central moments shift the origin to the centroid (translation
invariance), normalised central moments additionally divide by a power
of the total mass (scale invariance), and the seven Hu moments combine
the normalised moments into quantities that are also (mostly) rotation
invariant -- the seventh changes sign under reflection, which makes it
useful for telling mirror images apart.

The input must be a 2D, finite, non-negative array with non-zero total
mass (a binary shape mask or a grayscale image both work).
"""

import numpy as np


def _validate_image(image):
    arr = np.asarray(image)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"image must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"image must be 2D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("image must contain only finite values")
    if (arr < 0).any():
        raise ValueError("image must be non-negative")
    if arr.sum() <= 0:
        raise ValueError("image must have non-zero total mass")
    return arr


def _validate_order(p, q):
    for name, value in (("p", p), ("q", q)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        if value < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value}")
    return int(p), int(q)


def _coordinates(shape):
    rows, cols = shape
    y, x = np.mgrid[0:rows, 0:cols]
    return x.astype(np.float64), y.astype(np.float64)


def raw_moment(image, p, q):
    """Return the raw moment ``m_pq = sum(x^p y^q I)`` (x=col, y=row)."""
    arr = _validate_image(image)
    p, q = _validate_order(p, q)
    x, y = _coordinates(arr.shape)
    return float(np.sum((x ** p) * (y ** q) * arr))


def centroid(image):
    """Return the intensity centroid ``(x_bar, y_bar)`` in pixel units."""
    arr = _validate_image(image)
    x, y = _coordinates(arr.shape)
    mass = arr.sum()
    return float(np.sum(x * arr) / mass), float(np.sum(y * arr) / mass)


def central_moment(image, p, q):
    """Return the central moment ``mu_pq`` about the centroid."""
    arr = _validate_image(image)
    p, q = _validate_order(p, q)
    x, y = _coordinates(arr.shape)
    x_bar, y_bar = centroid(arr)
    return float(np.sum(((x - x_bar) ** p) * ((y - y_bar) ** q) * arr))


def normalized_central_moment(image, p, q):
    """Return ``eta_pq = mu_pq / mu_00 ** (1 + (p + q) / 2)``."""
    arr = _validate_image(image)
    p, q = _validate_order(p, q)
    if p + q < 2:
        raise ValueError("normalized central moments need p + q >= 2")
    mu00 = float(arr.sum())
    return central_moment(arr, p, q) / mu00 ** (1.0 + (p + q) / 2.0)


def _eta_table(arr):
    return {(p, q): normalized_central_moment(arr, p, q)
            for p, q in ((2, 0), (0, 2), (1, 1), (3, 0), (1, 2), (2, 1), (0, 3))}


def hu_moments(image):
    """Return the seven Hu invariant moments as a length-7 array."""
    arr = _validate_image(image)
    eta = _eta_table(arr)
    e20, e02, e11 = eta[(2, 0)], eta[(0, 2)], eta[(1, 1)]
    e30, e12, e21, e03 = eta[(3, 0)], eta[(1, 2)], eta[(2, 1)], eta[(0, 3)]
    h1 = e20 + e02
    h2 = (e20 - e02) ** 2 + 4.0 * e11 ** 2
    h3 = (e30 - 3.0 * e12) ** 2 + (3.0 * e21 - e03) ** 2
    h4 = (e30 + e12) ** 2 + (e21 + e03) ** 2
    h5 = ((e30 - 3.0 * e12) * (e30 + e12)
          * ((e30 + e12) ** 2 - 3.0 * (e21 + e03) ** 2)
          + (3.0 * e21 - e03) * (e21 + e03)
          * (3.0 * (e30 + e12) ** 2 - (e21 + e03) ** 2))
    h6 = ((e20 - e02) * ((e30 + e12) ** 2 - (e21 + e03) ** 2)
          + 4.0 * e11 * (e30 + e12) * (e21 + e03))
    h7 = ((3.0 * e21 - e03) * (e30 + e12)
          * ((e30 + e12) ** 2 - 3.0 * (e21 + e03) ** 2)
          - (e30 - 3.0 * e12) * (e21 + e03)
          * (3.0 * (e30 + e12) ** 2 - (e21 + e03) ** 2))
    return np.array([h1, h2, h3, h4, h5, h6, h7], dtype=np.float64)


def log_hu_moments(image):
    """Return ``-sign(h) * log10(|h|)`` per Hu moment (0 where h == 0).

    Hu moments span many orders of magnitude; the signed log transform
    is the form usually fed to a classifier or distance metric.
    """
    moments = hu_moments(image)
    out = np.zeros_like(moments)
    nonzero = moments != 0.0
    out[nonzero] = -np.sign(moments[nonzero]) * np.log10(np.abs(moments[nonzero]))
    return out


def hu_distance(image_a, image_b):
    """Euclidean distance between the log-Hu vectors of two images."""
    return float(np.linalg.norm(log_hu_moments(image_a) - log_hu_moments(image_b)))
