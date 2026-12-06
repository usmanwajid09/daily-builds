"""Vignette detection and correction via radial flat-field estimation.

A vignette darkens the corners of an image relative to its centre.  This
module estimates that falloff from the image itself — no calibration photo
needed — by assuming the brightest content is roughly uniform across the
frame, so the 90th percentile of luminance in each radial ring traces the
illumination profile.  Inverting that profile gives a per-pixel gain map
that brightens the corners back up.

Only numpy and the standard library are used.
"""

import numpy as np

__all__ = [
    "estimate_vignette",
    "detect_vignetting",
    "correct_vignetting",
    "apply_vignette",
]

_MAX_GAIN = 3.0
_N_BINS = 32


def _validate(image):
    """Return ``image`` as a float64 ndarray, raising ValueError if invalid."""
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"image must be 2D (grayscale) or 3D (HxWxC), got {arr.ndim}D "
            f"with shape {arr.shape}"
        )
    if arr.size == 0:
        raise ValueError("image must be non-empty")
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"image must be numeric, got dtype {arr.dtype}")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    return arr


def _luminance(image):
    """2D luminance (float64) from a validated 2D or 3D image."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 3:
        # Rec. 601 luma weights.
        return (
            0.299 * image[:, :, 0]
            + 0.587 * image[:, :, 1]
            + 0.114 * image[:, :, 2]
        )
    return image.mean(axis=2)


def _radius_map(height, width):
    """Normalised radial distance from the image centre (0 at centre, 1 at a corner)."""
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    y, x = np.mgrid[0:height, 0:width]
    r = np.hypot(x - cx, y - cy)
    r_max = np.hypot(cx, cy)
    if r_max == 0:
        return np.zeros((height, width), dtype=np.float64)
    return r / r_max


def _radial_profile(lum, radius, n_bins=_N_BINS):
    """Robust per-ring brightness: 90th percentile of luminance per radial bin.

    Returns (bin_centres, profile) with missing bins filled by interpolation.
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    idx = np.clip(np.digitize(radius.ravel(), edges) - 1, 0, n_bins - 1)
    flat = lum.ravel()
    profile = np.full(n_bins, np.nan)
    for b in range(n_bins):
        vals = flat[idx == b]
        if vals.size:
            profile[b] = np.percentile(vals, 90)
    good = ~np.isnan(profile)
    if not good.any():
        raise ValueError("could not estimate a radial profile from the image")
    if not good.all():
        profile = np.interp(centres, centres[good], profile[good])
    # Smooth the profile (moving average, window 5) to suppress noise.
    kernel = np.ones(5) / 5.0
    profile = np.convolve(np.pad(profile, 2, mode="edge"), kernel, mode="valid")
    return centres, profile


def estimate_vignette(image):
    """Estimate a radial gain map from the image itself.

    The 90th-percentile luminance in each radial ring is taken as the
    flat-field estimate (bright content should be roughly uniform), the
    profile is smoothed and normalised so the centre is 1.0, and the gain
    is its reciprocal.  Returns a 2D float64 array the same height/width
    as ``image``, with gain >= 1 at the corners and ~1 at the centre,
    clipped to a maximum of 3.0.
    """
    arr = _validate(image)
    lum = _luminance(arr)
    radius = _radius_map(*lum.shape)
    centres, profile = _radial_profile(lum, radius)
    centre_value = profile[0]
    if centre_value <= 0:
        raise ValueError("image is too dark to estimate a vignette profile")
    gain_profile = centre_value / np.maximum(profile, 1e-9)
    gain = np.interp(radius.ravel(), centres, gain_profile).reshape(lum.shape)
    return np.clip(gain, 1.0, _MAX_GAIN)


def detect_vignetting(image):
    """Detect a vignette from the corner-to-centre luminance ratio.

    Returns ``(has_vignette, ratio)`` where ``ratio`` is the mean luminance
    of the outer corners (r > 0.8) divided by the mean luminance of the
    centre (r < 0.25).  A vignette is flagged when ``ratio < 0.85``.
    """
    arr = _validate(image)
    lum = _luminance(arr)
    radius = _radius_map(*lum.shape)
    centre = lum[radius < 0.25]
    corners = lum[radius > 0.8]
    if centre.size == 0 or corners.size == 0:
        raise ValueError("image is too small to measure corner/centre regions")
    centre_mean = float(centre.mean())
    if centre_mean <= 0:
        raise ValueError("image centre is too dark to measure a vignette ratio")
    ratio = float(corners.mean()) / centre_mean
    return ratio < 0.85, ratio


def correct_vignetting(image):
    """Correct a vignette by applying the estimated gain map.

    Returns an image with the same shape and dtype as the input, with
    values clipped to 0-255.  The gain is clipped to at most 3.0 so dark
    corners are never boosted into noise.
    """
    arr = _validate(image)
    gain = np.clip(estimate_vignette(arr), 1.0, _MAX_GAIN)
    if arr.ndim == 3:
        gain = gain[:, :, np.newaxis]
    corrected = arr * gain
    corrected = np.clip(corrected, 0, 255)
    original = np.asarray(image)
    if np.issubdtype(original.dtype, np.integer):
        corrected = np.rint(corrected).astype(original.dtype)
    else:
        corrected = corrected.astype(original.dtype)
    return corrected


def apply_vignette(image, strength):
    """Synthetically darken the corners with a radial falloff.

    ``strength`` in [0, 1]: 0 leaves the image unchanged, 1 darkens the
    extreme corners to black.  The falloff is ``1 - strength * r**2``,
    where ``r`` is the normalised distance from the centre.  Returns an
    image with the same shape and dtype as the input.
    """
    if not np.isfinite(strength):
        raise ValueError("strength must be finite")
    if not 0.0 <= float(strength) <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    arr = _validate(image)
    radius = _radius_map(arr.shape[0], arr.shape[1])
    factor = 1.0 - float(strength) * radius ** 2
    if arr.ndim == 3:
        factor = factor[:, :, np.newaxis]
    darkened = np.clip(arr * factor, 0, 255)
    original = np.asarray(image)
    if np.issubdtype(original.dtype, np.integer):
        darkened = np.rint(darkened).astype(original.dtype)
    else:
        darkened = darkened.astype(original.dtype)
    return darkened
