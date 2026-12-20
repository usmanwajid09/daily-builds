"""Duotone filter for RGB images (numpy only).

A duotone maps an image's luminance onto a gradient between two
colours: shadows take the ``shadow`` colour, highlights take the
``highlight`` colour, and midtones blend linearly between them::

    lum = 0.299*R + 0.587*G + 0.114*B
    out = shadow + lum**gamma * (highlight - shadow)

``gamma > 1`` darkens midtones (they stay nearer the shadow colour);
``gamma < 1`` brightens them.  Shadow black / highlight white gives
plain grayscale.  Every output pixel lies on the straight line
between the two endpoint colours, so the result uses a one-parameter
family of colours.

Images are HxWx3 arrays: either uint8 in [0, 255] or float in [0, 1].
Endpoint colours are RGB triples of floats in [0, 1].  The output
mirrors the input kind.
"""
import numpy as np

_LUMINANCE_WEIGHTS = np.array([0.299, 0.587, 0.114])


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
    image = np.clip(image, 0.0, 1.0)
    if was_uint8:
        return np.rint(image * 255.0).astype(np.uint8)
    return image


def _validate_colour(colour, name):
    arr = np.asarray(colour)
    if arr.shape != (3,) or arr.dtype == bool \
            or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(
            f"{name} colour must be an RGB triple of numbers, "
            f"got {colour!r}")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)) or arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(
            f"{name} colour values must be finite and lie in [0, 1], "
            f"got {colour!r}")
    return arr


def _validate_gamma(gamma):
    if not isinstance(gamma, (int, float, np.floating)) \
            or isinstance(gamma, bool) or not np.isfinite(gamma) \
            or not 0.1 <= gamma <= 5.0:
        raise ValueError(
            f"gamma must be a number in [0.1, 5.0], got {gamma!r}")
    return float(gamma)


def make_test_image(height=64, width=64):
    """Deterministic synthetic RGB image: colour gradients + a disc."""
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


def luminance(image):
    """Rec. 601 luminance of ``image`` as an HxW float array in [0, 1]."""
    image, _ = _validate_image(image)
    return image @ _LUMINANCE_WEIGHTS


def duotone_palette(steps=5, shadow=(0.05, 0.1, 0.35),
                    highlight=(0.98, 0.85, 0.55)):
    """``steps`` colours evenly spaced from ``shadow`` to ``highlight``."""
    if not isinstance(steps, (int, np.integer)) \
            or isinstance(steps, bool) or not 2 <= steps <= 256:
        raise ValueError(
            f"steps must be an integer in [2, 256], got {steps!r}")
    shadow = _validate_colour(shadow, "shadow")
    highlight = _validate_colour(highlight, "highlight")
    t = np.linspace(0.0, 1.0, int(steps))[:, None]
    return shadow[None, :] + t * (highlight - shadow)[None, :]


def apply_duotone(image, shadow=(0.05, 0.1, 0.35),
                  highlight=(0.98, 0.85, 0.55), gamma=1.0):
    """Map ``image`` luminance onto the shadow->highlight gradient."""
    image, was_uint8 = _validate_image(image)
    shadow = _validate_colour(shadow, "shadow")
    highlight = _validate_colour(highlight, "highlight")
    gamma = _validate_gamma(gamma)
    t = np.clip(image @ _LUMINANCE_WEIGHTS, 0.0, 1.0) ** gamma
    out = shadow[None, None, :] + t[:, :, None] * (highlight - shadow)
    return _restore(out, was_uint8)
