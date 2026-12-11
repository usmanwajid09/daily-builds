"""Elastic deformation augmentation, from scratch (numpy only).

Elastic deformation (Simard et al., 2003; popularised for MNIST and
U-Net biomedical segmentation) warps an image with a smooth random
displacement field: draw per-pixel random offsets, Gaussian-smooth them
(``sigma`` controls smoothness), scale by ``alpha`` (strength in
pixels), then resample with bilinear interpolation.  The result looks
like the same object under a gentle physical wobble -- exactly the kind
of variation a classifier/segmenter should be invariant to.

Supports HxW and HxWxC images.  ``alpha=0`` is the identity.  Seedable
for reproducibility; explicit displacement fields can be supplied (e.g.
to warp an image and its segmentation mask identically).
"""

import numpy as np


def _validate_image(image):
    arr = np.asarray(image)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"image must be numeric, got dtype {arr.dtype}")
    if arr.ndim not in (2, 3):
        raise ValueError(f"image must be HxW or HxWxC, got shape {arr.shape}")
    if arr.size == 0 or min(arr.shape[:2]) < 2:
        raise ValueError(f"image is too small, got shape {arr.shape}")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("image must contain only finite values")
    return arr


def _validate_alpha_sigma(alpha, sigma):
    if isinstance(alpha, bool) or not np.isfinite(alpha) or alpha < 0:
        raise ValueError(f"alpha must be non-negative, got {alpha!r}")
    if isinstance(sigma, bool) or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma!r}")
    return float(alpha), float(sigma)


def _gaussian_blur_2d(field, sigma):
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    padded = np.pad(field, ((0, 0), (radius, radius)), mode="edge")
    blurred = np.apply_along_axis(
        lambda row: np.convolve(row, kernel, mode="valid"), 1, padded)
    padded = np.pad(blurred, ((radius, radius), (0, 0)), mode="edge")
    return np.apply_along_axis(
        lambda col: np.convolve(col, kernel, mode="valid"), 0, padded)


def displacement_fields(shape, alpha=10.0, sigma=4.0, seed=None):
    """Smooth random (dx, dy) displacement fields for an HxW grid.

    Raw uniform noise in [-1, 1] is Gaussian-smoothed with ``sigma`` and
    scaled by ``alpha``; larger sigma = smoother, more coherent warp.
    """
    if len(shape) < 2 or min(shape[:2]) < 2:
        raise ValueError(f"shape must be at least 2x2, got {shape}")
    alpha, sigma = _validate_alpha_sigma(alpha, sigma)
    rows, cols = int(shape[0]), int(shape[1])
    if alpha == 0.0:
        return np.zeros((rows, cols)), np.zeros((rows, cols))
    rng = np.random.default_rng(seed)
    dx = _gaussian_blur_2d(rng.uniform(-1.0, 1.0, (rows, cols)), sigma)
    dy = _gaussian_blur_2d(rng.uniform(-1.0, 1.0, (rows, cols)), sigma)
    # Normalise so alpha is roughly the max displacement in pixels.
    scale = max(np.abs(dx).max(), np.abs(dy).max())
    if scale > 0:
        dx, dy = dx / scale * alpha, dy / scale * alpha
    return dx, dy


def bilinear_sample(image, xs, ys):
    """Sample ``image`` (HxW or HxWxC) at float coordinates (xs, ys).

    Coordinates are clamped to the image edge (replicate padding).
    """
    arr = _validate_image(image)
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if xs.shape != ys.shape:
        raise ValueError(f"xs and ys must have equal shape, got "
                         f"{xs.shape} and {ys.shape}")
    if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
        raise ValueError("coordinates must be finite")
    rows, cols = arr.shape[:2]
    xs = np.clip(xs, 0.0, cols - 1.0)
    ys = np.clip(ys, 0.0, rows - 1.0)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    x1, y1 = np.minimum(x0 + 1, cols - 1), np.minimum(y0 + 1, rows - 1)
    fx, fy = xs - x0, ys - y0
    if arr.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    top = arr[y0, x0] * (1 - fx) + arr[y0, x1] * fx
    bottom = arr[y1, x0] * (1 - fx) + arr[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def elastic_deform(image, alpha=10.0, sigma=4.0, seed=None,
                   displacement=None):
    """Warp ``image`` with a smooth random displacement field.

    Pass ``displacement=(dx, dy)`` to reuse a field (e.g. the same warp
    for an image and its mask); otherwise one is drawn from
    ``alpha``/``sigma``/``seed``.  Output shape equals input shape.
    """
    arr = _validate_image(image)
    alpha, sigma = _validate_alpha_sigma(alpha, sigma)
    rows, cols = arr.shape[:2]
    if displacement is None:
        dx, dy = displacement_fields(arr.shape, alpha, sigma, seed=seed)
    else:
        try:
            dx, dy = (np.asarray(d, dtype=np.float64) for d in displacement)
        except (TypeError, ValueError) as exc:
            raise ValueError("displacement must be a (dx, dy) pair") from exc
        if dx.shape != (rows, cols) or dy.shape != (rows, cols):
            raise ValueError(
                f"displacement fields must have shape {(rows, cols)}, "
                f"got {dx.shape} and {dy.shape}")
        if not (np.isfinite(dx).all() and np.isfinite(dy).all()):
            raise ValueError("displacement fields must be finite")
    grid_y, grid_x = np.mgrid[0:rows, 0:cols].astype(np.float64)
    return bilinear_sample(arr, grid_x + dx, grid_y + dy)
