"""Pixelate (mosaic) filter for RGB images (numpy only).

Pixelation divides the image into square blocks and replaces every
pixel in a block with the block's mean colour.  Detail smaller than
the block size is destroyed -- which is why it is used to anonymise
faces and plates -- while the overall tones survive: the global mean
colour is preserved exactly, because each block keeps its own mean.
Blocks at the right/bottom edge may be partial (narrower/shorter)
when the block size does not divide the image dimensions.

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


def apply_pixelate(image, block_size=8):
    """Replace each ``block_size`` x ``block_size`` block by its mean.

    ``block_size=1`` returns the image unchanged; a block size larger
    than the image collapses it to a single mean colour.  Edge blocks
    are partial when the size does not divide the dimensions.
    """
    image, was_uint8 = _validate_image(image)
    if not isinstance(block_size, (int, np.integer)) \
            or isinstance(block_size, bool) or block_size < 1:
        raise ValueError(
            f"block_size must be a positive integer, got {block_size!r}")
    height, width = image.shape[:2]
    out = np.empty_like(image)
    for top in range(0, height, block_size):
        for left in range(0, width, block_size):
            block = image[top:top + block_size, left:left + block_size]
            out[top:top + block_size, left:left + block_size] = \
                block.mean(axis=(0, 1))
    return _restore(out, was_uint8)


def count_unique_colors(image):
    """Number of distinct RGB colours in the image (exact match)."""
    image, _ = _validate_image(image)
    pixels = image.reshape(-1, 3)
    return int(np.unique(pixels, axis=0).shape[0])
