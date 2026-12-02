"""Farneback-style dense optical flow (numpy only, no OpenCV).

Approximates Farneback's method: each image neighbourhood is fitted
with a quadratic polynomial by weighted least squares (polynomial
expansion), and the displacement between the two frames follows from
the change in the polynomial coefficients::

    d = -0.5 * A_avg^-1 (b2 - b1)

where ``A`` is the quadratic part and ``b`` the linear part of the
polynomial.  A two-level pyramid and a warp-and-refine loop let the
method track displacements larger than the expansion window.
"""

import numpy as np


def _validate_image(image):
    """Return a 2D float64 array, raising ValueError on bad input."""
    if not isinstance(image, np.ndarray):
        raise ValueError("image must be a numpy array")
    if image.ndim != 2:
        raise ValueError(
            f"image must be 2D grayscale, got {image.ndim}D"
        )
    if image.size == 0:
        raise ValueError("image must not be empty")
    if not np.issubdtype(image.dtype, np.number):
        raise ValueError("image must have a numeric dtype")
    arr = image.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    return arr


def _design_pinv(window):
    """Pseudo-inverse of the weighted polynomial design matrix.

    Basis: [1, x, y, x^2, y^2, x*y] over a ``window`` x ``window``
    neighbourhood, weighted by a Gaussian applicability function.
    Returns ``(pinv, sqrt_weights)`` where ``pinv`` is the (6,
    window*window) pseudo-inverse of the weighted design and
    ``sqrt_weights`` is the flattened square root of the weights, so the
    same weights can be applied to the patch values.
    """
    radius = window // 2
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    sigma = window / 3.0
    weights = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    design = np.stack(
        [
            np.ones_like(xx, dtype=np.float64),
            xx.astype(np.float64),
            yy.astype(np.float64),
            (xx ** 2).astype(np.float64),
            (yy ** 2).astype(np.float64),
            (xx * yy).astype(np.float64),
        ],
        axis=-1,
    ).reshape(-1, 6)
    sqrt_weights = np.sqrt(weights).reshape(-1)
    weighted = design * sqrt_weights[:, None]
    return np.linalg.pinv(weighted), sqrt_weights


def polynomial_expansion(image, window=5):
    """Fit a quadratic polynomial to every neighbourhood of an image.

    Returns ``(A, b, c)`` where ``A`` is (H, W, 2, 2) (the quadratic
    part), ``b`` is (H, W, 2) (the linear part) and ``c`` is (H, W)
    (the constant part).
    """
    if not isinstance(window, (int, np.integer)) or window < 3 or window % 2 == 0:
        raise ValueError(f"window must be an odd integer >= 3, got {window!r}")
    arr = _validate_image(image)
    pinv, sqrt_weights = _design_pinv(window)
    pad = window // 2
    padded = np.pad(arr, pad, mode="edge")
    patches = np.lib.stride_tricks.sliding_window_view(padded, (window, window))
    # patches: (H, W, window, window) -> (H, W, window*window)
    flat = patches.reshape(arr.shape[0], arr.shape[1], -1)
    # Apply the same Gaussian weights to the patch values as to the design.
    coeffs = (flat * sqrt_weights) @ pinv.T  # (H, W, 6): [c0, c1, c2, c3, c4, c5]
    a_mat = np.zeros(arr.shape + (2, 2), dtype=np.float64)
    a_mat[..., 0, 0] = coeffs[..., 3]
    a_mat[..., 0, 1] = coeffs[..., 5] / 2.0
    a_mat[..., 1, 0] = coeffs[..., 5] / 2.0
    a_mat[..., 1, 1] = coeffs[..., 4]
    b_vec = coeffs[..., 1:3]
    return a_mat, b_vec, coeffs[..., 0]


def _displacement(a1, b1, a2, b2):
    """Solve d = -0.5 * A_avg^-1 (b2 - b1) per pixel (vectorised).

    A small Tikhonov term keeps near-singular (flat) regions from
    producing wild displacements.
    """
    a_avg = 0.5 * (a1 + a2)
    # Regularise so near-singular (flat) regions still solve.
    reg = 0.05 * np.eye(2)[None, None, :, :]
    delta_b = b2 - b1
    rhs = -0.5 * delta_b
    return np.linalg.solve(a_avg + reg, rhs[..., None])[..., 0]


def _clip_magnitude(vectors, max_magnitude):
    """Scale any vector longer than ``max_magnitude`` down to it."""
    norms = np.sqrt((vectors ** 2).sum(axis=-1, keepdims=True))
    scale = np.minimum(1.0, max_magnitude / np.maximum(norms, 1e-12))
    return vectors * scale


def warp_image(image, flow):
    """Bilinearly sample ``image`` at ``(x + u, y + v)`` for each pixel."""
    arr = _validate_image(image)
    if flow.shape != arr.shape + (2,):
        raise ValueError(
            f"flow must have shape {arr.shape + (2,)}, got {flow.shape}"
        )
    height, width = arr.shape
    yy, xx = np.mgrid[0:height, 0:width]
    sample_x = np.clip(xx + flow[..., 0], 0, width - 1)
    sample_y = np.clip(yy + flow[..., 1], 0, height - 1)
    x0 = np.floor(sample_x).astype(int)
    y0 = np.floor(sample_y).astype(int)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = sample_x - x0
    fy = sample_y - y0
    top = arr[y0, x0] * (1 - fx) + arr[y0, x1] * fx
    bottom = arr[y1, x0] * (1 - fx) + arr[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def _warp_field(field, flow):
    """Bilinearly sample a per-pixel field at ``(x + u, y + v)``.

    ``field`` is (H, W) or (H, W, C); ``flow`` is (H, W, 2).
    """
    field = np.asarray(field, dtype=np.float64)
    if field.ndim == 2:
        return warp_image(field, flow)
    if field.ndim == 3:
        return np.stack(
            [warp_image(field[:, :, c], flow) for c in range(field.shape[2])],
            axis=2,
        )
    if field.ndim == 4:
        height, width = field.shape[0], field.shape[1]
        flat = field.reshape(height, width, -1)
        warped = np.stack(
            [warp_image(flat[:, :, c], flow) for c in range(flat.shape[2])],
            axis=2,
        )
        return warped.reshape(field.shape)
    raise ValueError(f"field must be 2D, 3D or 4D, got {field.ndim}D")


def _downsample(image):
    """Halve an image by 2x2 block averaging (odd sizes are edge-padded)."""
    height, width = image.shape
    pad_h = height % 2
    pad_w = width % 2
    padded = np.pad(image, ((0, pad_h), (0, pad_w)), mode="edge")
    return padded.reshape(padded.shape[0] // 2, 2, padded.shape[1] // 2, 2).mean(axis=(1, 3))
    """Halve an image by 2x2 block averaging (odd sizes are edge-padded)."""
    height, width = image.shape
    pad_h = height % 2
    pad_w = width % 2
    padded = np.pad(image, ((0, pad_h), (0, pad_w)), mode="edge")
    return padded.reshape(padded.shape[0] // 2, 2, padded.shape[1] // 2, 2).mean(axis=(1, 3))


def _upsample_flow(flow):
    """Double a flow field (nearest neighbour, displacements doubled)."""
    return np.repeat(np.repeat(flow, 2, axis=0), 2, axis=1) * 2.0


def _flow_single_scale(img1, img2, flow, window, iterations):
    """Warp-and-refine the flow at one pyramid level.

    This is Farneback's own iteration: the second frame's polynomial
    coefficients are sampled at the displaced position ``x + d`` and
    the residual displacement is solved from those, so no image
    resampling (and its interpolation blur) is involved.  Each
    iteration's residual is clipped to the window size: a per-pixel
    step larger than the expansion window cannot be trusted, and
    unclipped outliers would corrupt the next iteration.
    """
    a1, b1, _ = polynomial_expansion(img1, window=window)
    a2, b2, _ = polynomial_expansion(img2, window=window)
    current = flow.copy()
    for _ in range(iterations):
        a2w = _warp_field(a2, current)
        b2w = _warp_field(b2, current)
        residual = _clip_magnitude(_displacement(a1, b1, a2w, b2w), float(window))
        current = current + residual
    return current


def farneback_flow(img1, img2, window=5, pyramid_levels=2, iterations=2):
    """Dense optical flow from ``img1`` to ``img2`` (Farneback-style).

    Returns an (H, W, 2) float64 array of ``(dx, dy)`` displacements.
    Both images must be 2D grayscale with the same shape.
    """
    if not isinstance(pyramid_levels, (int, np.integer)) or pyramid_levels < 1:
        raise ValueError(
            f"pyramid_levels must be a positive integer, got {pyramid_levels!r}"
        )
    if not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError(
            f"iterations must be a positive integer, got {iterations!r}"
        )
    arr1 = _validate_image(img1)
    arr2 = _validate_image(img2)
    if arr1.shape != arr2.shape:
        raise ValueError(
            f"images must have the same shape, got {arr1.shape} and {arr2.shape}"
        )
    pyramid1 = [arr1]
    pyramid2 = [arr2]
    for _ in range(pyramid_levels - 1):
        pyramid1.append(_downsample(pyramid1[-1]))
        pyramid2.append(_downsample(pyramid2[-1]))
    flow = np.zeros(pyramid1[-1].shape + (2,), dtype=np.float64)
    for level in range(pyramid_levels - 1, -1, -1):
        if level < pyramid_levels - 1:
            flow = _upsample_flow(flow)
            target = pyramid1[level].shape + (2,)
            flow = flow[: target[0], : target[1]]
        flow = _flow_single_scale(
            pyramid1[level], pyramid2[level], flow, window, iterations
        )
    return flow


def flow_magnitude(flow):
    """Per-pixel flow speed ``sqrt(dx^2 + dy^2)``."""
    flow = np.asarray(flow, dtype=np.float64)
    if flow.ndim != 3 or flow.shape[2] != 2:
        raise ValueError(f"flow must have shape (H, W, 2), got {flow.shape}")
    if not np.all(np.isfinite(flow)):
        raise ValueError("flow must contain only finite values")
    return np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)


def mean_flow_in_mask(flow, mask):
    """Mean (dx, dy) displacement over the True pixels of ``mask``."""
    flow = np.asarray(flow, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if flow.ndim != 3 or flow.shape[2] != 2:
        raise ValueError(f"flow must have shape (H, W, 2), got {flow.shape}")
    if mask.shape != flow.shape[:2]:
        raise ValueError(
            f"mask must have shape {flow.shape[:2]}, got {mask.shape}"
        )
    if not np.any(mask):
        raise ValueError("mask must contain at least one True pixel")
    return flow[mask].mean(axis=0)
