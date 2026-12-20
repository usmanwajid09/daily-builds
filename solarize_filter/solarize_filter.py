"""Solarize filter for RGB images (numpy only).

Solarization (the Sabatier effect) partially inverts a photograph:
tones above a threshold are flipped, tones below are left alone::

    out = v        if v <  threshold
    out = 1 - v    if v >= threshold

applied independently per channel.  The tone curve is therefore
V-shaped with a peak at the threshold -- bright skies go dark, and
colours shift strangely where only some channels cross the threshold.
``threshold=0`` inverts everything; ``threshold=1`` inverts only pure
white (to black) and leaves the rest untouched.

Images are HxWx3 arrays: either uint8 in [0, 255] or float in [0, 1].
The threshold is always in normalised [0, 1] units.  The output
mirrors the input kind (uint8 in, uint8 out; float in, float64 in
[0, 1] out).
"""
import numpy as np


def _validate_image(image):
    """Return ``(float_image_in_[0,1], was_uint8)`` or raise ValueError."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"expected an HxWx3 RGB image, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if arr.dtype == np.uint8:
        return arr.astype(np.float64) / 255.0, True
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(
            f"image dtype {arr.dtype} is not supported; "
            "use uint8 in [0, 255] or float in [0, 1]")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("image contains non-finite values (NaN or inf)")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(
            f"float image values must lie in [0, 1], got range "
            f"[{arr.min():.4g}, {arr.max():.4g}]")
    return arr, False


def _restore(image, was_uint8):
    """Clip a float image in [0, 1] back to the input's kind."""
    image = np.clip(image, 0.0, 1.0)
    if was_uint8:
        return np.rint(image * 255.0).astype(np.uint8)
    return image


def _validate_threshold(threshold):
    if not isinstance(threshold, (int, float, np.floating)) \
            or isinstance(threshold, bool) \
            or not np.isfinite(threshold) \
            or not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"threshold must lie in [0, 1], got {threshold!r}")
    return float(threshold)


def make_test_image(height=64, width=64):
    """Deterministic synthetic RGB image: colour gradients + a disc.

    Red sweeps left-to-right, green top-to-bottom, blue is their
    average; a bright disc sits in the centre.  Float in [0, 1].
    """
    for name, value in (("height", height), ("width", width)):
        if not isinstance(value, (int, np.integer)) \
                or isinstance(value, bool) or value < 8:
            raise ValueError(f"{name} must be an integer >= 8, got {value!r}")
    xs = np.linspace(0.0, 1.0, width)
    ys = np.linspace(0.0, 1.0, height)
    red = np.tile(xs, (height, 1))
    green = np.tile(ys[:, None], (1, width))
    blue = 0.5 * (red + green)
    image = np.stack([red, green, blue], axis=2)
    yy, xx = np.mgrid[0:height, 0:width]
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= (min(height, width) / 4.0) ** 2
    image[disc] = (0.9, 0.85, 0.8)
    return image


def solarize_curve(values, threshold=0.5):
    """The solarize tone curve applied to values in [0, 1].

    Values below ``threshold`` pass through; values at or above it
    are inverted to ``1 - v``.  Accepts a scalar or an array and
    returns a float64 array (0-d for a scalar).
    """
    threshold = _validate_threshold(threshold)
    arr = np.asarray(values)
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"values dtype {arr.dtype} is not numeric")
    arr = arr.astype(np.float64)
    if arr.size and (not np.all(np.isfinite(arr))
                     or arr.min() < 0.0 or arr.max() > 1.0):
        raise ValueError("values must be finite and lie in [0, 1]")
    return np.where(arr >= threshold, 1.0 - arr, arr)


def apply_solarize(image, threshold=0.5):
    """Solarize ``image`` per channel at ``threshold`` in [0, 1]."""
    image, was_uint8 = _validate_image(image)
    return _restore(solarize_curve(image, threshold=threshold), was_uint8)


def inverted_fraction(image, threshold=0.5):
    """Fraction of channel values at/above ``threshold`` (inverted)."""
    image, _ = _validate_image(image)
    threshold = _validate_threshold(threshold)
    return float(np.mean(image >= threshold))
