"""Detail enhancement via edge-preserving base/detail decomposition.

The image is split into a smooth *base* layer (bilateral-style smoothing:
spatial Gaussian weights times range weights, so smoothing stops at strong
edges) and a *detail* layer (image - base).  Recombining with the detail
amplified, ``base + boost * detail``, sharpens texture without the halos a
plain unsharp mask produces around edges.  Works on grayscale (HxW) and
colour (HxWx3) float or uint8 images; output scale matches the input.
"""
import numpy as np


def _validate(image):
    img = np.asarray(image)
    if img.ndim not in (2, 3) or (img.ndim == 3 and img.shape[2] != 3):
        raise ValueError(f"image must be HxW or HxWx3, got shape {img.shape}")
    if min(img.shape[:2]) < 3:
        raise ValueError(f"image must be at least 3x3, got shape {img.shape}")
    if not np.all(np.isfinite(img.astype(float))):
        raise ValueError("image contains non-finite values")
    return img


def _to_float(img):
    """Return (float image in [0,1]-ish scale, scale, was_uint8)."""
    if img.dtype == np.uint8:
        return img.astype(float) / 255.0, 255.0, True
    return img.astype(float), 1.0, False


def bilateral_smooth(image, sigma_spatial=2.0, sigma_range=0.1, radius=None):
    """Edge-preserving smoothing with a bilateral filter.

    ``sigma_range`` is in image-intensity units (for uint8 input it is
    interpreted on the 0-255 scale).  ``radius`` defaults to
    ``ceil(2*sigma_spatial)``.
    """
    img = _validate(image)
    if sigma_spatial <= 0:
        raise ValueError("sigma_spatial must be positive")
    if sigma_range <= 0:
        raise ValueError("sigma_range must be positive")
    if radius is None:
        radius = int(np.ceil(2 * sigma_spatial))
    if not isinstance(radius, (int, np.integer)) or radius < 1:
        raise ValueError("radius must be a positive integer")
    work, scale, was_uint8 = _to_float(img)
    sigma_r = sigma_range / scale
    single = work.ndim == 2
    if single:
        work = work[..., None]
    padded = np.pad(work, ((radius, radius), (radius, radius), (0, 0)),
                    mode="edge")
    h, w = work.shape[:2]
    accum = np.zeros_like(work)
    weight_sum = np.zeros((h, w, 1))
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            spatial = np.exp(-(dy ** 2 + dx ** 2) / (2 * sigma_spatial ** 2))
            shifted = padded[radius + dy:radius + dy + h,
                             radius + dx:radius + dx + w]
            diff = shifted - work
            # Range weight from colour distance (all channels jointly).
            range_w = np.exp(-np.sum(diff ** 2, axis=2, keepdims=True)
                             / (2 * sigma_r ** 2))
            weight = spatial * range_w
            accum += weight * shifted
            weight_sum += weight
    out = accum / weight_sum
    if single:
        out = out[..., 0]
    if was_uint8:
        return np.clip(np.round(out * 255), 0, 255).astype(np.uint8)
    return out


def base_detail_decomposition(image, sigma_spatial=2.0, sigma_range=0.1,
                              radius=None):
    """Split into (base, detail) float layers with base + detail == image.

    Layers are returned in the input's intensity scale (0-255 for uint8).
    """
    img = _validate(image)
    base = bilateral_smooth(img, sigma_spatial, sigma_range, radius)
    detail = img.astype(float) - base.astype(float)
    return base.astype(float), detail


def detail_enhance(image, boost=2.0, sigma_spatial=2.0, sigma_range=0.1,
                   radius=None):
    """Enhance detail: ``base + boost * detail``, clipped to the input range.

    ``boost=1`` returns (approximately) the original, ``boost=0`` returns
    just the smoothed base, and values above 1 amplify texture/edges.
    """
    img = _validate(image)
    if boost < 0:
        raise ValueError("boost must be non-negative")
    base, detail = base_detail_decomposition(
        img, sigma_spatial=sigma_spatial, sigma_range=sigma_range,
        radius=radius)
    out = base + boost * detail
    if img.dtype == np.uint8:
        return np.clip(np.round(out), 0, 255).astype(np.uint8)
    lo, hi = float(img.min()), float(img.max())
    return np.clip(out, lo, hi) if hi > lo else out
