"""Black-hat morphological transform, numpy only.

The black-hat transform is ``closing(image) - image``: a closing
(dilation followed by erosion) fills in dark features that are
smaller than the structuring element, so subtracting the original
image leaves exactly those dark features -- thin dark lines, cracks,
small dark spots -- highlighted on a near-zero background.  It is the
complement of the white-hat (top-hat) transform, which finds bright
features.

Only numpy is used; morphology is implemented with
``sliding_window_view`` over an edge-replicated padded image.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

__all__ = [
    "blackhat_transform",
    "closing",
    "detect_dark_features",
    "dilate",
    "erode",
    "opening",
]


def _as_float_image(image):
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"image must be a 2-D array, got shape {image.shape}")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if not np.isfinite(image).all():
        raise ValueError("image must contain only finite values")
    return image


def _validate_kernel(kernel_size):
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, int):
        raise ValueError(
            f"kernel_size must be an integer, got {kernel_size!r}"
        )
    if kernel_size < 1:
        raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
    if kernel_size % 2 == 0:
        raise ValueError(
            f"kernel_size must be odd, got {kernel_size}"
        )
    return kernel_size


def _neighbourhoods(image, kernel_size):
    pad = kernel_size // 2
    padded = np.pad(image, pad, mode="edge")
    windows = sliding_window_view(padded, (kernel_size, kernel_size))
    return windows


def erode(image, kernel_size=3):
    """Morphological erosion with a square structuring element."""
    image = _as_float_image(image)
    kernel_size = _validate_kernel(kernel_size)
    return _neighbourhoods(image, kernel_size).min(axis=(2, 3))


def dilate(image, kernel_size=3):
    """Morphological dilation with a square structuring element."""
    image = _as_float_image(image)
    kernel_size = _validate_kernel(kernel_size)
    return _neighbourhoods(image, kernel_size).max(axis=(2, 3))


def opening(image, kernel_size=3):
    """Erosion followed by dilation; removes small bright features."""
    return dilate(erode(image, kernel_size), kernel_size)


def closing(image, kernel_size=3):
    """Dilation followed by erosion; fills small dark features."""
    return erode(dilate(image, kernel_size), kernel_size)


def blackhat_transform(image, kernel_size=3):
    """Black-hat transform: ``closing(image) - image``, clipped at 0.

    Returns a float array of the same shape; dark features smaller
    than the structuring element appear bright, everything else is
    near zero.
    """
    image = _as_float_image(image)
    kernel_size = _validate_kernel(kernel_size)
    return np.clip(closing(image, kernel_size) - image, 0.0, None)


def detect_dark_features(image, kernel_size=3, threshold=None):
    """Boolean mask of dark features found by the black-hat transform.

    With no ``threshold``, pixels above ``mean + 2 * std`` of the
    black-hat response are flagged.  Pass an explicit ``threshold``
    to control sensitivity.
    """
    response = blackhat_transform(image, kernel_size)
    if threshold is None:
        threshold = float(response.mean() + 2.0 * response.std())
    if threshold < 0:
        raise ValueError(f"threshold must be >= 0, got {threshold}")
    return response > threshold
