"""Sepia tone filter for RGB images (numpy only).

Sepia gives a photo the warm brown tint of an old print.  Each output
pixel is a fixed linear mix of the input channels::

    out = M @ [R, G, B]

with the classic sepia matrix ``M`` whose red row weights the input
most and blue row least, so neutrals come out warm (R > G > B).  A
``strength`` in [0, 1] blends between the original and full sepia.

Images are HxWx3 arrays: either uint8 in [0, 255] or float in [0, 1].
The output mirrors the input kind (uint8 in, uint8 out; float in,
float64 in [0, 1] out).
"""
import numpy as np

_SEPIA_MATRIX = np.array(
    [[0.393, 0.769, 0.189],
     [0.349, 0.686, 0.168],
     [0.272, 0.534, 0.131]],
    dtype=np.float64,
)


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


def sepia_matrix():
    """The classic 3x3 sepia colour matrix (a copy; safe to mutate)."""
    return _SEPIA_MATRIX.copy()


def apply_sepia(image, strength=1.0):
    """Apply the sepia tone, blended by ``strength`` in [0, 1].

    ``strength=0`` returns the image unchanged, ``strength=1`` is full
    sepia.  Output values are clipped to the valid range (the matrix
    rows sum to more than 1, so bright pixels saturate).
    """
    image, was_uint8 = _validate_image(image)
    if not isinstance(strength, (int, float, np.floating)) \
            or isinstance(strength, bool) \
            or not np.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must lie in [0, 1], got {strength!r}")
    sepia = np.clip(image @ _SEPIA_MATRIX.T, 0.0, 1.0)
    return _restore((1.0 - strength) * image + strength * sepia, was_uint8)


def channel_means(image):
    """Mean of each channel as an ``(R, G, B)`` tuple, in [0, 1] units."""
    image, _ = _validate_image(image)
    return tuple(float(image[:, :, c].mean()) for c in range(3))
