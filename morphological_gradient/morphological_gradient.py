"""Morphological gradient (numpy only).

The morphological gradient of an image is ``dilation - erosion`` with a
structuring element.  It is zero in flat regions and large at edges, so
it works as an edge detector that follows the shape of the structuring
element.  Also provides the internal gradient (``image - erosion``) and
the external gradient (``dilation - image``), plus a multi-scale variant
that takes the maximum gradient over several structuring-element sizes.
"""

import numpy as np


def _validate_image(image):
    """Return the image as a float64 array, raising ValueError on bad input."""
    if not isinstance(image, np.ndarray):
        raise ValueError("image must be a numpy array")
    if image.ndim not in (2, 3):
        raise ValueError(
            f"image must be 2D (grayscale) or 3D (RGB), got {image.ndim}D"
        )
    if image.size == 0:
        raise ValueError("image must not be empty")
    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError(
            f"RGB image must have 3 channels, got {image.shape[2]}"
        )
    if not np.issubdtype(image.dtype, np.number):
        raise ValueError("image must have a numeric dtype")
    arr = image.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    return arr


def structuring_element(size=3, shape="square"):
    """Return a boolean structuring element of the given size and shape.

    ``shape`` is ``"square"``, ``"cross"`` or ``"disk"``.  ``size`` must
    be an odd integer >= 1.
    """
    if not isinstance(size, (int, np.integer)) or size < 1 or size % 2 == 0:
        raise ValueError(f"size must be an odd integer >= 1, got {size!r}")
    if shape not in ("square", "cross", "disk"):
        raise ValueError(
            f"unknown shape {shape!r}; choose 'square', 'cross' or 'disk'"
        )
    if shape == "square":
        return np.ones((size, size), dtype=bool)
    if shape == "cross":
        elem = np.zeros((size, size), dtype=bool)
        mid = size // 2
        elem[mid, :] = True
        elem[:, mid] = True
        return elem
    yy, xx = np.mgrid[0:size, 0:size]
    centre = size // 2
    return (yy - centre) ** 2 + (xx - centre) ** 2 <= centre ** 2


def _morph_2d(image, elem, func):
    """Apply a min/max filter with a boolean structuring element."""
    size = elem.shape[0]
    pad = size // 2
    padded = np.pad(image, pad, mode="edge")
    rows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    # rows has shape (H, W, size, size); keep only the element positions.
    masked = np.where(elem, rows, -np.inf if func is np.max else np.inf)
    return func(masked, axis=(2, 3))


def dilate(image, size=3, shape="square"):
    """Morphological dilation (local maximum under the structuring element)."""
    arr = _validate_image(image)
    elem = structuring_element(size, shape)
    if arr.ndim == 2:
        return _morph_2d(arr, elem, np.max)
    return np.stack([_morph_2d(arr[:, :, c], elem, np.max) for c in range(3)], axis=2)


def erode(image, size=3, shape="square"):
    """Morphological erosion (local minimum under the structuring element)."""
    arr = _validate_image(image)
    elem = structuring_element(size, shape)
    if arr.ndim == 2:
        return _morph_2d(arr, elem, np.min)
    return np.stack([_morph_2d(arr[:, :, c], elem, np.min) for c in range(3)], axis=2)


def morphological_gradient(image, size=3, shape="square", mode="standard"):
    """Morphological gradient of an image.

    Modes: ``"standard"`` (dilation - erosion), ``"internal"``
    (image - erosion, edges on the bright side) and ``"external"``
    (dilation - image, edges on the dark side).
    """
    if mode not in ("standard", "internal", "external"):
        raise ValueError(
            f"unknown mode {mode!r}; choose 'standard', 'internal' or 'external'"
        )
    arr = _validate_image(image)
    dil = dilate(arr, size=size, shape=shape)
    ero = erode(arr, size=size, shape=shape)
    if mode == "standard":
        return dil - ero
    if mode == "internal":
        return arr - ero
    return dil - arr


def multiscale_morphological_gradient(image, sizes=(3, 5, 7), shape="square"):
    """Maximum morphological gradient over several element sizes.

    Larger elements catch wider, softer edges; taking the maximum keeps
    the strongest response at every scale.
    """
    if not sizes:
        raise ValueError("sizes must contain at least one size")
    arr = _validate_image(image)
    gradients = [
        morphological_gradient(arr, size=s, shape=shape, mode="standard")
        for s in sizes
    ]
    return np.max(np.stack(gradients, axis=0), axis=0)


def edge_pixel_count(gradient, threshold=None):
    """Count gradient pixels at or above ``threshold``.

    With no threshold, uses ``mean + standard deviation`` of the gradient.
    """
    grad = _validate_image(gradient)
    if threshold is None:
        threshold = float(grad.mean() + grad.std())
    if threshold < 0:
        raise ValueError(f"threshold must be >= 0, got {threshold}")
    return int(np.count_nonzero(grad >= threshold))
