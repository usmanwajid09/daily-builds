"""Rolling guidance filter (Zhang et al., ECCV 2014).

Small structures are first removed with a Gaussian blur; that blurred
image then guides a joint bilateral filter.  The output becomes the
guidance for the next iteration ("rolling" guidance), so large-scale
edges are progressively recovered and sharpened while small texture
stays removed.

Images are 2-D grayscale float arrays in ``[0, 1]`` or ``[0, 255]``
(scale preserved); ``sigma_r`` is in image intensity units.
"""
import numpy as np


def _validate(image, sigma_s, sigma_r, iterations, radius):
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"image must be 2-D grayscale, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    if not np.isfinite(sigma_s) or sigma_s <= 0:
        raise ValueError(f"sigma_s must be positive, got {sigma_s}")
    if not np.isfinite(sigma_r) or sigma_r <= 0:
        raise ValueError(f"sigma_r must be positive, got {sigma_r}")
    if not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError(f"iterations must be a positive integer, got {iterations}")
    if radius is not None and (not isinstance(radius, (int, np.integer)) or radius < 1):
        raise ValueError(f"radius must be a positive integer or None, got {radius}")
    return arr


def gaussian_blur(image, sigma):
    """Separable Gaussian blur with edge (replicate) padding."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"image must be 2-D grayscale, got shape {arr.shape}")
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-x ** 2 / (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    out = arr
    for axis in (1, 0):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        padded = np.pad(out, pad, mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(
            padded, 2 * radius + 1, axis=axis)
        out = windows @ kernel
    return out


def joint_bilateral_filter(image, guidance, sigma_s=3.0, sigma_r=0.1, radius=None):
    """Bilateral-filter ``image`` using range weights from ``guidance``."""
    img = np.asarray(image, dtype=np.float64)
    guide = np.asarray(guidance, dtype=np.float64)
    if img.ndim != 2 or guide.shape != img.shape:
        raise ValueError(
            f"image and guidance must be 2-D with equal shape, got "
            f"{img.shape} and {guide.shape}")
    if radius is None:
        radius = max(1, int(np.ceil(2.0 * sigma_s)))
    padded_img = np.pad(img, radius, mode="edge")
    padded_guide = np.pad(guide, radius, mode="edge")
    h, w = img.shape
    acc = np.zeros_like(img)
    weight_sum = np.zeros_like(img)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            spatial = np.exp(-(dx ** 2 + dy ** 2) / (2.0 * sigma_s ** 2))
            shifted_img = padded_img[radius + dy:radius + dy + h,
                                     radius + dx:radius + dx + w]
            shifted_guide = padded_guide[radius + dy:radius + dy + h,
                                         radius + dx:radius + dx + w]
            weight = spatial * np.exp(
                -(shifted_guide - guide) ** 2 / (2.0 * sigma_r ** 2))
            acc += weight * shifted_img
            weight_sum += weight
    return acc / weight_sum


def rolling_guidance_filter(image, sigma_s=3.0, sigma_r=0.1, iterations=4,
                            radius=None):
    """Remove small structures/texture while restoring large edges.

    ``sigma_s`` (pixels) sets both the initial Gaussian scale and the
    spatial bilateral width; ``sigma_r`` is in intensity units (e.g.
    0.1 for ``[0, 1]`` images, 25 for ``[0, 255]``).  Returns a
    float64 array of the same shape and scale as the input.
    """
    img = _validate(image, sigma_s, sigma_r, iterations, radius)
    guidance = gaussian_blur(img, sigma_s)
    out = guidance
    for _ in range(iterations):
        out = joint_bilateral_filter(img, guidance, sigma_s, sigma_r, radius)
        guidance = out
    return out
