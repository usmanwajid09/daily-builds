"""Focus stacking from scratch (numpy only).

A focus stack is a set of photos of the same scene taken with different
focal planes: in each shot only one depth layer is sharp. Focus stacking
merges them into a single all-in-focus image by measuring, at every
pixel, how sharp each shot is there and keeping the sharpest one.

Sharpness is measured with the variance of the Laplacian: the Laplacian
(second derivative) responds strongly to edges and fine detail, which
blur washes out, so a sharp region has a much larger local Laplacian
variance than the same region blurred. The variance is taken over a
small window around each pixel, and the per-pixel winner (argmax over
the stack) picks which image contributes that pixel.
"""

import numpy as np

__all__ = ["laplacian", "focus_measure", "focus_measures", "focus_stack"]

# 3x3 Laplacian kernel: second derivative, zero on flat regions.
_LAPLACIAN_KERNEL = np.array(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64
)


def _validate_image(image):
    """Return ``image`` as a float64 2D array or raise ValueError."""
    try:
        arr = np.asarray(image, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"image must be a numeric 2D array, got {image!r}")
    if arr.ndim != 2:
        raise ValueError(f"image must be 2D grayscale, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError("image must contain only finite values")
    return arr


def _validate_window(window):
    """Return ``window`` as an int, requiring an odd integer >= 1."""
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
        raise ValueError(f"window must be an odd integer >= 1, got {window!r}")
    window = int(window)
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be an odd integer >= 1, got {window}")
    return window


def laplacian(image):
    """Return the Laplacian of a 2D grayscale image.

    Convolves with the 3x3 kernel ``[[0, 1, 0], [1, -4, 1], [0, 1, 0]]``
    using replicate (edge) padding, so the output has the same shape as
    the input and flat regions give exactly zero.

    Raises:
        ValueError: if ``image`` is not a finite, non-empty 2D array.
    """
    arr = _validate_image(image)
    padded = np.pad(arr, 1, mode="edge")
    out = -4.0 * padded[1:-1, 1:-1]
    out += padded[:-2, 1:-1] + padded[2:, 1:-1]
    out += padded[1:-1, :-2] + padded[1:-1, 2:]
    return out


def _box_mean(values, window):
    """Mean of ``values`` over a ``window`` x ``window`` neighbourhood.

    Uses a summed-area table, so the cost is independent of the window
    size. Windows that run past the image border are clipped to the
    image (the mean is over the pixels that exist).
    """
    height, width = values.shape
    radius = window // 2
    # Integral image with a zero row/column on top and left.
    integral = np.zeros((height + 1, width + 1), dtype=np.float64)
    integral[1:, 1:] = np.cumsum(np.cumsum(values, axis=0), axis=1)
    rows = np.arange(height)
    cols = np.arange(width)
    r0 = np.clip(rows - radius, 0, height)
    r1 = np.clip(rows + radius + 1, 0, height)
    c0 = np.clip(cols - radius, 0, width)
    c1 = np.clip(cols + radius + 1, 0, width)
    sums = (
        integral[np.ix_(r1, c1)]
        - integral[np.ix_(r0, c1)]
        - integral[np.ix_(r1, c0)]
        + integral[np.ix_(r0, c0)]
    )
    counts = np.outer(r1 - r0, c1 - c0)
    return sums / counts


def focus_measure(image, window=5):
    """Return the local variance of the Laplacian of ``image``.

    At each pixel, the variance of the Laplacian over a ``window`` x
    ``window`` neighbourhood. Sharp, detailed regions score high;
    blurred or flat regions score near zero.

    Args:
        image: 2D grayscale array.
        window: odd integer >= 1, the side of the local window.

    Returns:
        A float64 array with the same shape as ``image``.

    Raises:
        ValueError: on a bad image or a window that is not odd and >= 1.
    """
    window = _validate_window(window)
    lap = laplacian(image)
    mean = _box_mean(lap, window)
    mean_sq = _box_mean(lap * lap, window)
    # E[x^2] - E[x]^2; tiny negative values are float round-off.
    return np.maximum(mean_sq - mean * mean, 0.0)


def _validate_stack(images):
    """Return the stack as a float64 array of shape (N, H, W)."""
    if isinstance(images, np.ndarray) and images.ndim == 3:
        arrays = [images[i] for i in range(images.shape[0])]
    elif isinstance(images, (list, tuple)):
        arrays = list(images)
    else:
        raise ValueError(
            "images must be a list of 2D arrays or a 3D array, "
            f"got {type(images).__name__}"
        )
    if len(arrays) < 2:
        raise ValueError(f"need at least 2 images to stack, got {len(arrays)}")
    validated = [_validate_image(img) for img in arrays]
    shape = validated[0].shape
    for i, arr in enumerate(validated):
        if arr.shape != shape:
            raise ValueError(
                f"all images must have the same shape: image 0 is {shape}, "
                f"image {i} is {arr.shape}"
            )
    return np.stack(validated, axis=0)


def focus_measures(images, window=5):
    """Return the focus measure of each image in the stack.

    Args:
        images: list of 2D grayscale arrays (or a 3D array) of the same
            shape, at least 2 of them.
        window: odd integer >= 1, the side of the local window.

    Returns:
        A float64 array of shape (N, H, W): the focus measure of image
        ``i`` at each pixel.

    Raises:
        ValueError: on a bad stack (see :func:`_validate_stack`) or a
            bad window.
    """
    window = _validate_window(window)
    stack = _validate_stack(images)
    return np.stack([focus_measure(stack[i], window) for i in range(stack.shape[0])])


def focus_stack(images, window=5):
    """Merge a focus stack into one all-in-focus image.

    At each pixel, the image with the highest focus measure (local
    Laplacian variance) contributes its pixel value. Ties go to the
    earliest image in the stack.

    Args:
        images: list of 2D grayscale arrays (or a 3D array) of the same
            shape, at least 2 of them.
        window: odd integer >= 1, the side of the local window.

    Returns:
        ``(stacked_image, focus_index_map)``: the composite float64
        image with the input shape, and an int array of the same shape
        giving, per pixel, the index of the image it came from.

    Raises:
        ValueError: on a bad stack or a bad window.
    """
    measures = focus_measures(images, window=window)
    stack = _validate_stack(images)
    index_map = np.argmax(measures, axis=0)
    stacked = np.take_along_axis(stack, index_map[np.newaxis, :, :], axis=0)[0]
    return stacked, index_map
