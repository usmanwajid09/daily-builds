"""Emboss filter for RGB images (numpy only).

Embossing makes an image look stamped into metal: flat areas become
mid-gray and edges appear as a bright side and a dark side, as if lit
from one direction.  The image is converted to luminance, convolved
with the directional kernel::

    [[-1, -1,  0],
     [-1,  0,  1],
     [ 0,  1,  1]]

(which sums to zero, so flat regions respond with 0), shifted by a
mid-gray bias of 0.5, and replicated back to three channels.  A
``strength`` scales the edge response before the bias is added.

Images are HxWx3 arrays: either uint8 in [0, 255] or float in [0, 1].
The output mirrors the input kind (uint8 in, uint8 out; float in,
float64 in [0, 1] out) and is always grayscale (R == G == B).
"""
import numpy as np

_EMBOSS_KERNEL = np.array(
    [[-1.0, -1.0, 0.0],
     [-1.0, 0.0, 1.0],
     [0.0, 1.0, 1.0]],
    dtype=np.float64,
)
_LUMINANCE_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float64)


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


def emboss_kernel():
    """The 3x3 directional emboss kernel (a copy; sums to zero)."""
    return _EMBOSS_KERNEL.copy()


def luminance(image):
    """ITU-R 601 luminance of an RGB image, as a 2D float array."""
    image, _ = _validate_image(image)
    return image @ _LUMINANCE_WEIGHTS


def convolve2d(gray, kernel):
    """Convolve a 2D array with an odd-sized kernel (edge padding).

    Implemented as a sum of shifted views; the kernel is flipped, as
    in true convolution.  Output has the same shape as ``gray``.
    """
    gray = np.asarray(gray)
    kernel = np.asarray(kernel)
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError(f"gray must be a non-empty 2D array, "
                         f"got shape {gray.shape}")
    if kernel.ndim != 2 or kernel.size == 0 \
            or kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError(f"kernel must be 2D with odd dimensions, "
                         f"got shape {kernel.shape}")
    for name, arr in (("gray", gray), ("kernel", kernel)):
        if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"{name} dtype {arr.dtype} is not numeric")
        if not np.all(np.isfinite(arr.astype(np.float64))):
            raise ValueError(f"{name} contains non-finite values")
    gray = gray.astype(np.float64)
    kernel = kernel.astype(np.float64)[::-1, ::-1]  # flip for convolution
    pad_y, pad_x = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(gray, ((pad_y, pad_y), (pad_x, pad_x)), mode="edge")
    out = np.zeros_like(gray)
    for dy in range(kernel.shape[0]):
        for dx in range(kernel.shape[1]):
            out += kernel[dy, dx] * padded[dy:dy + gray.shape[0],
                                            dx:dx + gray.shape[1]]
    return out


def apply_emboss(image, strength=1.0):
    """Emboss ``image``: mid-gray flats, bright/dark edge sides.

    ``strength`` (>= 0) scales the edge response; ``strength=0``
    returns a flat mid-gray image.  Output is grayscale (R == G == B)
    in the same kind as the input.
    """
    image, was_uint8 = _validate_image(image)
    if not isinstance(strength, (int, float, np.floating)) \
            or isinstance(strength, bool) or not np.isfinite(strength) \
            or strength < 0:
        raise ValueError(f"strength must be >= 0, got {strength!r}")
    response = convolve2d(image @ _LUMINANCE_WEIGHTS, _EMBOSS_KERNEL)
    gray = np.clip(0.5 + float(strength) * response, 0.0, 1.0)
    return _restore(np.repeat(gray[:, :, None], 3, axis=2), was_uint8)
