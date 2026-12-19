"""Vignette filter for RGB images (numpy only).

A vignette darkens an image towards its corners, drawing the eye to
the centre -- the look of a fast lens wide open.  The image is
multiplied by a radial mask that is 1 at the centre and falls to
``1 - strength`` at the corners::

    mask = 1 - strength * r ** falloff

where ``r`` is the normalised distance from the centre (0 at the
centre, 1 at the corners) and ``falloff`` controls how abruptly the
darkening sets in (higher = centre stays bright longer, corners drop
faster).

Images are HxWx3 arrays: either uint8 in [0, 255] or float in [0, 1].
The output mirrors the input kind (uint8 in, uint8 out; float in,
float64 in [0, 1] out).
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


def _validate_scalar(name, value, low, high):
    if not isinstance(value, (int, float, np.floating)) \
            or isinstance(value, bool) or not np.isfinite(value) \
            or not low <= value <= high:
        raise ValueError(f"{name} must lie in [{low}, {high}], got {value!r}")
    return float(value)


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


def vignette_mask(height, width, strength=0.6, falloff=2.0):
    """Radial darkening mask of shape ``(height, width)`` in [0, 1].

    1 at the centre, ``1 - strength`` at the corners, smooth in
    between.  ``strength`` lies in [0, 1]; ``falloff`` must be > 0.
    """
    for name, value in (("height", height), ("width", width)):
        if not isinstance(value, (int, np.integer)) \
                or isinstance(value, bool) or value < 1:
            raise ValueError(
                f"{name} must be a positive integer, got {value!r}")
    strength = _validate_scalar("strength", strength, 0.0, 1.0)
    if not isinstance(falloff, (int, float, np.floating)) \
            or isinstance(falloff, bool) or not np.isfinite(falloff) \
            or falloff <= 0:
        raise ValueError(f"falloff must be positive, got {falloff!r}")
    # Normalised coordinates in [-1, 1]; a 1-pixel axis sits at 0.
    ys = np.linspace(-1.0, 1.0, height) if height > 1 else np.zeros(1)
    xs = np.linspace(-1.0, 1.0, width) if width > 1 else np.zeros(1)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    radius = np.sqrt((xx ** 2 + yy ** 2) / 2.0)  # 0 centre, 1 corners
    return 1.0 - strength * radius ** float(falloff)


def apply_vignette(image, strength=0.6, falloff=2.0):
    """Darken ``image`` towards the corners by the vignette mask.

    ``strength=0`` returns the image unchanged; ``strength=1`` makes
    the corners fully black.  The centre pixel is never darkened.
    """
    image, was_uint8 = _validate_image(image)
    mask = vignette_mask(image.shape[0], image.shape[1],
                         strength=strength, falloff=falloff)
    return _restore(image * mask[:, :, None], was_uint8)
