"""Frosted glass-block filter for images (numpy only).

The image is divided into square blocks, like the textured glass
bricks of a bathroom window.  Every block is displaced by its own
seeded random offset (up to ``max_displacement`` pixels in each
direction), so straight lines break up at block boundaries, and the
displaced pixels are blended toward their block's mean colour
(``frost``), which gives the milky, blurred look of frosted glass.

The same ``seed`` always gives the same displacement field, so the
effect is fully deterministic.  With ``max_displacement=0`` and
``frost=0`` the filter is the identity; a flat image is unchanged
under any settings.

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1].  Output has the same shape as the input, mirroring its kind
(uint8 in, uint8 out; float in, float64 in [0, 1] out).
"""
import numpy as np


def _validate_image(image):
    """Return ``(float_array_in_[0,1], was_uint8)`` or raise ValueError."""
    arr = np.asarray(image)
    if not ((arr.ndim == 3 and arr.shape[2] == 3) or arr.ndim == 2):
        raise ValueError(
            f"expected an HxW grayscale or HxWx3 RGB image, "
            f"got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if arr.dtype == np.uint8:
        return arr.astype(np.float64) / 255.0, True
    if np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("image contains non-finite values (NaN or inf)")
        if arr.min() < 0.0 or arr.max() > 1.0:
            raise ValueError(
                f"float image values must lie in [0, 1], got range "
                f"[{arr.min():.4g}, {arr.max():.4g}]")
        return arr, False
    raise ValueError(
        f"image dtype {arr.dtype} is not supported; "
        "use uint8 in [0, 255] or float in [0, 1]")


def _validate_int(name, value, low, high):
    if not isinstance(value, (int, np.integer)) \
            or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(
            f"{name} must be an integer in [{low}, {high}], got {value!r}")
    return int(value)


def _validate_seed(seed):
    if not isinstance(seed, (int, np.integer)) \
            or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    return int(seed)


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
    image[disc] = (0.15, 0.15, 0.2)
    return image


def displacement_map(shape, block_size=8, max_displacement=4, seed=0):
    """Per-pixel ``(dy, dx)`` sampling offsets for the glass blocks.

    Returns two HxW integer arrays.  The offset is constant within
    each block and drawn uniformly from
    ``[-max_displacement, max_displacement]`` with a seeded RNG, so
    the same seed reproduces the same field.
    """
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(
            f"shape must be a positive (height, width), got {shape!r}")
    block_size = _validate_int("block_size", block_size, 1, 128)
    max_displacement = _validate_int(
        "max_displacement", max_displacement, 0, 64)
    seed = _validate_seed(seed)
    height, width = shape
    rows = (height + block_size - 1) // block_size
    cols = (width + block_size - 1) // block_size
    rng = np.random.default_rng(seed)
    block_dy = rng.integers(-max_displacement, max_displacement + 1,
                            size=(rows, cols))
    block_dx = rng.integers(-max_displacement, max_displacement + 1,
                            size=(rows, cols))
    dy = np.repeat(np.repeat(block_dy, block_size, axis=0),
                   block_size, axis=1)[:height, :width]
    dx = np.repeat(np.repeat(block_dx, block_size, axis=0),
                   block_size, axis=1)[:height, :width]
    return dy, dx


def _block_means(arr, block_size):
    """Each pixel replaced by the mean of its block (per channel)."""
    height, width = arr.shape[:2]
    out = np.empty_like(arr)
    for i in range(0, height, block_size):
        for j in range(0, width, block_size):
            block = arr[i:i + block_size, j:j + block_size]
            out[i:i + block_size, j:j + block_size] = \
                block.mean(axis=(0, 1), keepdims=True)
    return out


def apply_glass_block(image, block_size=8, max_displacement=4, seed=0,
                      frost=0.35):
    """Frosted glass-block version of ``image``, same shape as input.

    Each block samples the source image shifted by its seeded random
    offset (coordinates clipped at the borders), then blends toward
    the block mean by ``frost`` (0 = sharp displaced blocks,
    1 = flat colour per block).
    """
    arr, was_uint8 = _validate_image(image)
    block_size = _validate_int("block_size", block_size, 1, 128)
    if not isinstance(frost, (int, float, np.floating)) \
            or isinstance(frost, bool) or not np.isfinite(frost) \
            or not 0.0 <= frost <= 1.0:
        raise ValueError(f"frost must lie in [0, 1], got {frost!r}")
    height, width = arr.shape[:2]
    dy, dx = displacement_map((height, width), block_size=block_size,
                              max_displacement=max_displacement, seed=seed)
    yy, xx = np.mgrid[0:height, 0:width]
    src_y = np.clip(yy + dy, 0, height - 1)
    src_x = np.clip(xx + dx, 0, width - 1)
    displaced = arr[src_y, src_x]
    if frost > 0.0:
        displaced = (1.0 - frost) * displaced \
            + frost * _block_means(displaced, block_size)
    out = np.clip(displaced, 0.0, 1.0)
    if was_uint8:
        return np.rint(out * 255.0).astype(np.uint8)
    return out
