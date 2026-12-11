"""White balance (gray-world and white-patch), from scratch (numpy only).

A camera under coloured light records a colour cast: everything is
tinted toward the illuminant's colour.  White balance estimates the
illuminant and divides it out with one gain per channel.

Two classic estimators:

* **Gray world** -- assume the average colour of the scene is gray, so
  scale each channel until all three channel means are equal.
* **White patch** -- assume the brightest pixels are white, so scale
  each channel until a high percentile (default 99th, robust to a few
  hot pixels) is equal across channels.

Images are HxWx3 float arrays (any non-negative scale, e.g. 0-255).
"""

import numpy as np


def _validate_image(image):
    arr = np.asarray(image)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"image must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"image must be HxWx3, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("image must contain only finite values")
    if (arr < 0).any():
        raise ValueError("image must be non-negative")
    return arr


def _validate_percentile(percentile):
    if isinstance(percentile, bool) or not isinstance(
            percentile, (int, float, np.integer, np.floating)):
        raise ValueError(f"percentile must be a number, got {percentile!r}")
    if not (0.0 < percentile <= 100.0):
        raise ValueError(f"percentile must be in (0, 100], got {percentile}")
    return float(percentile)


def channel_means(image):
    """Mean of each colour channel, shape (3,)."""
    return _validate_image(image).mean(axis=(0, 1))


def colour_cast(image):
    """Cast strength: std of channel means / their mean (0 = neutral)."""
    means = channel_means(image)
    if means.mean() == 0:
        raise ValueError("image is entirely black; cast is undefined")
    return float(means.std() / means.mean())


def _gains_from_reference(reference, target=None):
    if (reference <= 0).any():
        raise ValueError(
            f"cannot white-balance: a channel reference is zero {reference}")
    if target is None:
        target = reference.mean()
    if target <= 0:
        raise ValueError(f"target must be positive, got {target}")
    return target / reference


def gray_world_gains(image, target=None):
    """Per-channel gains making all channel means equal (gray world)."""
    return _gains_from_reference(channel_means(image), target)


def white_patch_gains(image, percentile=99.0, target=None):
    """Per-channel gains equalising a high percentile (white patch)."""
    arr = _validate_image(image)
    percentile = _validate_percentile(percentile)
    reference = np.percentile(arr.reshape(-1, 3), percentile, axis=0)
    return _gains_from_reference(reference, target)


def apply_gains(image, gains, clip_max=None):
    """Multiply each channel by its gain, optionally clipping above."""
    arr = _validate_image(image)
    gains = np.asarray(gains, dtype=np.float64)
    if gains.shape != (3,):
        raise ValueError(f"gains must have shape (3,), got {gains.shape}")
    if not np.isfinite(gains).all() or (gains <= 0).any():
        raise ValueError(f"gains must be positive and finite, got {gains}")
    result = arr * gains
    if clip_max is not None:
        if clip_max <= 0:
            raise ValueError(f"clip_max must be positive, got {clip_max}")
        result = np.clip(result, 0.0, clip_max)
    return result


def white_balance(image, method="gray_world", percentile=99.0,
                  clip_max=None):
    """White-balance ``image``; returns (balanced_image, gains)."""
    arr = _validate_image(image)
    if method == "gray_world":
        gains = gray_world_gains(arr)
    elif method == "white_patch":
        gains = white_patch_gains(arr, percentile=percentile)
    else:
        raise ValueError(
            f"method must be 'gray_world' or 'white_patch', got {method!r}")
    return apply_gains(arr, gains, clip_max=clip_max), gains


def estimate_illuminant(image, method="gray_world", percentile=99.0):
    """Estimated illuminant colour, normalised so its mean is 1."""
    if method == "gray_world":
        reference = channel_means(image)
    elif method == "white_patch":
        arr = _validate_image(image)
        percentile = _validate_percentile(percentile)
        reference = np.percentile(arr.reshape(-1, 3), percentile, axis=0)
    else:
        raise ValueError(
            f"method must be 'gray_world' or 'white_patch', got {method!r}")
    if reference.mean() == 0:
        raise ValueError("image is entirely black; illuminant is undefined")
    return reference / reference.mean()
