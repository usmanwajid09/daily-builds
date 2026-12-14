"""Joint bilateral upsampling guided by a high-resolution image.

All images are float arrays in ``[0, 1]``.  The low-resolution input is
``(h, w)`` grayscale or ``(h, w, 3)`` RGB (e.g. a coarse depth map);
the guide is ``(H, W)`` or ``(H, W, 3)`` with ``H = factor * h`` and
``W = factor * w`` for an integer ``factor`` (e.g. the matching colour
photo).  The output is ``(H, W)`` / ``(H, W, 3)`` matching the
low-resolution input's channels.

Each high-resolution pixel is a weighted average of nearby
low-resolution pixels.  Weights combine spatial closeness with guide
similarity: a low-resolution pixel contributes little if the guide at
its location looks different from the guide at the output pixel.  Edges
present in the guide therefore appear sharp in the output even though
the low-resolution input never contained them (Kopf et al., 2007).
"""

import numpy as np


def _validate_image(image, name):
    """Return ``image`` as a float64 array, or raise ``ValueError``."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"{name} must be 2-D grayscale (H, W) or 3-D RGB (H, W, 3), "
            f"got shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] != 3:
        raise ValueError(
            f"{name} with 3 dimensions must have 3 channels, "
            f"got shape {arr.shape}")
    if arr.size == 0 or 0 in arr.shape:
        raise ValueError(f"{name} must not be empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(
            f"{name} values must lie in [0, 1], got range "
            f"[{arr.min():.4g}, {arr.max():.4g}]")
    return arr


def _validate_factor(factor):
    if isinstance(factor, bool) or not isinstance(factor, (int, np.integer)):
        raise ValueError(f"factor must be an integer, got {factor!r}")
    if factor < 2:
        raise ValueError(f"factor must be at least 2, got {factor}")
    return int(factor)


def _validate_sigma(value, name):
    if isinstance(value, bool) or not np.isscalar(value):
        raise ValueError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return value


def nearest_neighbour_upsample(low_res, factor):
    """Blocky nearest-neighbour upsampling (the unguided baseline)."""
    low = _validate_image(low_res, "low_res")
    factor = _validate_factor(factor)
    return np.repeat(np.repeat(low, factor, axis=0), factor, axis=1)


def mean_squared_error(a, b):
    """Mean squared difference between two same-shaped ``[0, 1]`` images."""
    arr_a = _validate_image(a, "a")
    arr_b = _validate_image(b, "b")
    if arr_a.shape != arr_b.shape:
        raise ValueError(
            f"a and b must have the same shape, got {arr_a.shape} "
            f"and {arr_b.shape}")
    return float(np.mean((arr_a - arr_b) ** 2))


def joint_bilateral_upsample(low_res, guide, factor, sigma_space=1.5,
                             sigma_range=0.1, window_radius=2):
    """Upsample ``low_res`` by ``factor`` using ``guide`` for the edges.

    ``sigma_space`` is the spatial Gaussian width in low-resolution
    pixels, ``sigma_range`` the guide-difference width in ``[0, 1]``
    units (small = follow guide edges strictly), and ``window_radius``
    how many low-resolution pixels around each output pixel are
    considered.  Returns a new float64 array in ``[0, 1]``.
    """
    low = _validate_image(low_res, "low_res")
    guide_arr = _validate_image(guide, "guide")
    factor = _validate_factor(factor)
    sigma_space = _validate_sigma(sigma_space, "sigma_space")
    sigma_range = _validate_sigma(sigma_range, "sigma_range")
    if isinstance(window_radius, bool) or not isinstance(
            window_radius, (int, np.integer)):
        raise ValueError(
            f"window_radius must be an integer, got {window_radius!r}")
    if window_radius < 1:
        raise ValueError(
            f"window_radius must be at least 1, got {window_radius}")
    h, w = low.shape[:2]
    height, width = guide_arr.shape[:2]
    if (height, width) != (factor * h, factor * w):
        raise ValueError(
            f"guide shape {(height, width)} must be factor={factor} times "
            f"low_res shape {(h, w)}, i.e. {(factor * h, factor * w)}")

    low_work = low[:, :, None] if low.ndim == 2 else low
    guide_work = guide_arr[:, :, None] if guide_arr.ndim == 2 else guide_arr
    channels = low_work.shape[2]

    # High-res pixel centres expressed in low-res pixel coordinates,
    # and the nearest low-res pixel for each output pixel.
    ys = (np.arange(height) + 0.5) / factor - 0.5
    xs = (np.arange(width) + 0.5) / factor - 0.5
    nearest_y = np.clip(np.round(ys).astype(int), 0, h - 1)
    nearest_x = np.clip(np.round(xs).astype(int), 0, w - 1)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    base_y, base_x = np.meshgrid(nearest_y, nearest_x, indexing="ij")

    weighted_sum = np.zeros((height, width, channels))
    weight_total = np.zeros((height, width))
    for oy in range(-window_radius, window_radius + 1):
        for ox in range(-window_radius, window_radius + 1):
            cand_y = base_y + oy
            cand_x = base_x + ox
            valid = ((cand_y >= 0) & (cand_y < h)
                     & (cand_x >= 0) & (cand_x < w))
            safe_y = np.clip(cand_y, 0, h - 1)
            safe_x = np.clip(cand_x, 0, w - 1)
            values = low_work[safe_y, safe_x, :]
            # Guide sample at the centre of the candidate's block.
            guide_sample = guide_work[safe_y * factor + factor // 2,
                                      safe_x * factor + factor // 2, :]
            diff = np.sqrt(np.mean((guide_sample - guide_work) ** 2, axis=2))
            dist_sq = (grid_y - cand_y) ** 2 + (grid_x - cand_x) ** 2
            weight = (np.exp(-dist_sq / (2.0 * sigma_space ** 2))
                      * np.exp(-(diff ** 2) / (2.0 * sigma_range ** 2)))
            weight = np.where(valid, weight, 0.0)
            weighted_sum += weight[:, :, None] * values
            weight_total += weight
    if np.any(weight_total <= 0.0):
        raise ValueError("some output pixels received zero total weight; "
                         "increase sigma_range or window_radius")
    out = np.clip(weighted_sum / weight_total[:, :, None], 0.0, 1.0)
    return out[:, :, 0] if low.ndim == 2 else out
