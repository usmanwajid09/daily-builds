"""Simple shadow detection and removal (numpy only).

Model: a shadow multiplies the illumination by a factor alpha < 1
and adds a little blue skylight, so shadowed pixels are much darker
than the scene's bright (90th-percentile) luminance while their blue
chromaticity ``B / (R + G + B)`` rises.  Detection combines both
cues -- dark *and* blue-shifted -- which keeps merely dark (but
warm) objects from being flagged.  Removal estimates a per-channel
illumination scale from the median lit vs shadowed colour (which
also undoes the blue cast) and multiplies the shadowed pixels by it.

This is deliberately simple: it assumes a mostly bright scene and a
single shadow strength, which the synthetic demo scene satisfies.
"""

import numpy as np

_LUMA = np.array([0.299, 0.587, 0.114])


def _validate_image(image):
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"image must be (H, W, 3), got shape {arr.shape}")
    if arr.size == 0 or 0 in arr.shape:
        raise ValueError("image must be non-empty")
    img = arr.astype(np.float64)
    if not np.all(np.isfinite(img)):
        raise ValueError("image must contain only finite values")
    if img.min() < 0 or img.max() > 255:
        raise ValueError("image values must lie in [0, 255]")
    return img


def make_synthetic_scene(size=128, alpha=0.4, ambient=(10.0, 15.0, 35.0)):
    """Return ``(shadowed, shadow_mask, original)`` for a synthetic scene.

    Bright warm/green shapes on a pale background; a diagonal shadow
    band covering roughly the right half scales colours by ``alpha``
    and adds blue ``ambient`` light.  Images are uint8, mask is bool.
    """
    if not isinstance(size, (int, np.integer)) or size < 16:
        raise ValueError("size must be an integer >= 16")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha (shadow illumination factor) must lie in (0, 1)")
    ambient = np.asarray(ambient, dtype=np.float64)
    if ambient.shape != (3,) or not np.all(np.isfinite(ambient)):
        raise ValueError("ambient must be a finite (R, G, B) triple")
    yy, xx = np.mgrid[0:size, 0:size]
    original = np.tile(np.array([220.0, 200.0, 160.0]), (size, size, 1))
    original[(yy > size // 8) & (yy < size // 2) & (xx > size // 10) & (xx < 3 * size // 5)] = (210, 80, 70)
    disc = (xx - 2 * size // 3) ** 2 + (yy - 2 * size // 3) ** 2 <= (size // 5) ** 2
    original[disc] = (70, 180, 80)
    original[yy > 4 * size // 5] = (235, 200, 70)
    original[(yy > size // 2) & (yy < 3 * size // 5)] = (230, 140, 60)
    shadow_mask = xx + yy // 2 > 3 * size // 4
    shadowed = original.copy()
    shadowed[shadow_mask] = alpha * original[shadow_mask] + ambient
    return (
        np.clip(np.round(shadowed), 0, 255).astype(np.uint8),
        shadow_mask,
        np.clip(np.round(original), 0, 255).astype(np.uint8),
    )


def detect_shadow(image, darkness_ratio=0.6, blue_chroma_min=0.20):
    """Boolean shadow mask: dark relative to the scene's bright
    (90th-percentile) luminance *and* blue chromaticity above
    ``blue_chroma_min``.  A percentile reference is used rather than
    the median so detection still works when the shadow covers
    about half the scene."""
    img = _validate_image(image)
    if not (0.0 < darkness_ratio < 1.0):
        raise ValueError("darkness_ratio must lie in (0, 1)")
    if not (0.0 <= blue_chroma_min <= 1.0):
        raise ValueError("blue_chroma_min must lie in [0, 1]")
    luminance = img @ _LUMA
    blue_chroma = img[:, :, 2] / np.maximum(img.sum(axis=2), 1e-9)
    return (luminance < darkness_ratio * np.percentile(luminance, 90)) & (
        blue_chroma > blue_chroma_min
    )


def remove_shadow(image, mask, scale=None):
    """Brighten masked pixels by an illumination ``scale`` (uint8 out).

    If ``scale`` is None a per-channel scale is estimated as
    ``median lit colour / median shadow colour``.  Unmasked pixels
    are returned unchanged.
    """
    img = _validate_image(image)
    mask = np.asarray(mask)
    if mask.shape != img.shape[:2] or mask.dtype != bool:
        raise ValueError(f"mask must be a bool array of shape {img.shape[:2]}")
    if scale is not None and (not np.isfinite(scale) or scale <= 0):
        raise ValueError("scale must be a positive finite number")
    out = img.copy()
    if mask.any():
        if scale is None:
            if mask.all():
                raise ValueError("cannot estimate scale when every pixel is shadowed")
            shadow_med = np.median(img[mask], axis=0)
            if np.any(shadow_med <= 0):
                raise ValueError("shadowed pixels have a zero median channel; pass scale")
            scale = np.median(img[~mask], axis=0) / shadow_med
        out[mask] = img[mask] * scale
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def evaluate_shadow(mask, true_mask, corrected, original, shadowed):
    """Return dict with detection IoU and MAE before/after correction."""
    mask, true_mask = np.asarray(mask), np.asarray(true_mask)
    if mask.shape != true_mask.shape or mask.dtype != bool or true_mask.dtype != bool:
        raise ValueError("mask and true_mask must be bool arrays of equal shape")
    for name, img in (("corrected", corrected), ("original", original), ("shadowed", shadowed)):
        if np.asarray(img).shape != mask.shape + (3,):
            raise ValueError(f"{name} must have shape {mask.shape + (3,)}")
    union = np.logical_or(mask, true_mask).sum()
    iou = float(np.logical_and(mask, true_mask).sum() / union) if union else 1.0
    mae = lambda a, b: float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    return {"iou": iou, "mae_before": mae(shadowed, original), "mae_after": mae(corrected, original)}
