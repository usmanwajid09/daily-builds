"""Morphological reconstruction by dilation and erosion.

Implements geodesic dilation/erosion and reconstruction from scratch
with numpy only — no OpenCV, no scipy. Reconstruction grows a *marker*
image inside a *mask* image, one geodesic step at a time, until nothing
changes; the result is the part of the mask that is connected to the
marker. Its two classic uses are here too: hole filling (reconstruct
the background from the image border) and removing objects that touch
the border.
"""

import numpy as np

__all__ = [
    "geodesic_dilation",
    "geodesic_erosion",
    "reconstruction_by_dilation",
    "reconstruction_by_erosion",
    "fill_holes",
    "remove_border_objects",
]


def _as_bool_array(image, name):
    """Return ``image`` as a 2D boolean array, or raise ValueError."""
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got {arr.ndim}D")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if arr.dtype == bool:
        return arr.copy()
    if np.issubdtype(arr.dtype, np.integer):
        unique = np.unique(arr)
        if not np.all((unique == 0) | (unique == 1)):
            raise ValueError(f"{name} must contain only 0 and 1 values")
        return arr.astype(bool)
    raise ValueError(f"{name} must be a boolean (or 0/1 integer) array, "
                     f"got dtype {arr.dtype}")


def _check_connectivity(connectivity):
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")


def _check_pair(marker, mask, name_marker="marker", name_mask="mask"):
    marker = _as_bool_array(marker, name_marker)
    mask = _as_bool_array(mask, name_mask)
    if marker.shape != mask.shape:
        raise ValueError(
            f"{name_marker} shape {marker.shape} does not match "
            f"{name_mask} shape {mask.shape}")
    return marker, mask


def _dilate(image, connectivity):
    """One binary dilation with a 3x3 structuring element (no mask)."""
    padded = np.pad(image, 1, mode="constant", constant_values=False)
    out = padded[1:-1, 1:-1].copy()
    out |= padded[:-2, 1:-1]   # up
    out |= padded[2:, 1:-1]    # down
    out |= padded[1:-1, :-2]   # left
    out |= padded[1:-1, 2:]    # right
    if connectivity == 8:
        out |= padded[:-2, :-2]  # up-left
        out |= padded[:-2, 2:]   # up-right
        out |= padded[2:, :-2]   # down-left
        out |= padded[2:, 2:]    # down-right
    return out


def _erode(image, connectivity):
    """One binary erosion with a 3x3 structuring element (no mask)."""
    padded = np.pad(image, 1, mode="constant", constant_values=False)
    out = padded[1:-1, 1:-1].copy()
    out &= padded[:-2, 1:-1]   # up
    out &= padded[2:, 1:-1]    # down
    out &= padded[1:-1, :-2]   # left
    out &= padded[1:-1, 2:]    # right
    if connectivity == 8:
        out &= padded[:-2, :-2]  # up-left
        out &= padded[:-2, 2:]   # up-right
        out &= padded[2:, :-2]   # down-left
        out &= padded[2:, 2:]    # down-right
    return out


def geodesic_dilation(marker, mask, connectivity=4):
    """One geodesic dilation step: dilate ``marker`` then pointwise-min
    with ``mask`` (``marker & mask`` after dilation).

    ``marker`` must be a subset of ``mask`` (``marker & ~mask`` empty);
    otherwise a ValueError is raised.
    """
    _check_connectivity(connectivity)
    marker, mask = _check_pair(marker, mask)
    if (marker & ~mask).any():
        raise ValueError("marker must be a subset of mask for reconstruction "
                         "by dilation (marker has pixels outside mask)")
    return _dilate(marker, connectivity) & mask


def geodesic_erosion(marker, mask, connectivity=4):
    """One geodesic erosion step: erode ``marker`` then pointwise-max
    with ``mask`` (``marker | mask`` after erosion).

    ``marker`` must be a superset of ``mask``; otherwise ValueError.
    """
    _check_connectivity(connectivity)
    marker, mask = _check_pair(marker, mask)
    if (mask & ~marker).any():
        raise ValueError("marker must be a superset of mask for "
                         "reconstruction by erosion (mask has pixels "
                         "outside marker)")
    return _erode(marker, connectivity) | mask


def reconstruction_by_dilation(marker, mask, connectivity=4):
    """Iterate geodesic dilation until stability.

    Returns ``(result, n_iterations)`` where ``result`` is the
    reconstructed binary image (the part of ``mask`` connected to
    ``marker``) and ``n_iterations`` is the number of geodesic steps
    that actually changed the image (0 when the marker is already
    stable, e.g. ``marker == mask``). The loop is bounded by the number
    of pixels, so it always terminates.
    """
    _check_connectivity(connectivity)
    marker, mask = _check_pair(marker, mask)
    if (marker & ~mask).any():
        raise ValueError("marker must be a subset of mask for reconstruction "
                         "by dilation (marker has pixels outside mask)")
    current = marker.copy()
    n_iterations = 0
    max_iterations = marker.size  # geodesic distance is bounded by this
    while n_iterations < max_iterations:
        nxt = _dilate(current, connectivity) & mask
        if np.array_equal(nxt, current):
            break
        current = nxt
        n_iterations += 1
    return current, n_iterations


def reconstruction_by_erosion(marker, mask, connectivity=4):
    """Iterate geodesic erosion until stability (the dual of
    reconstruction by dilation).

    Returns ``(result, n_iterations)``. ``marker`` must be a superset of
    ``mask``. Duality: ``reconstruction_by_erosion(marker, mask)`` equals
    ``~reconstruction_by_dilation(~marker, ~mask)``.
    """
    _check_connectivity(connectivity)
    marker, mask = _check_pair(marker, mask)
    if (mask & ~marker).any():
        raise ValueError("marker must be a superset of mask for "
                         "reconstruction by erosion (mask has pixels "
                         "outside marker)")
    current = marker.copy()
    n_iterations = 0
    max_iterations = marker.size
    while n_iterations < max_iterations:
        nxt = _erode(current, connectivity) | mask
        if np.array_equal(nxt, current):
            break
        current = nxt
        n_iterations += 1
    return current, n_iterations


def _border_mask(shape):
    """Boolean array that is True only on the outer border."""
    border = np.zeros(shape, dtype=bool)
    border[0, :] = True
    border[-1, :] = True
    border[:, 0] = True
    border[:, -1] = True
    return border


def fill_holes(binary):
    """Fill enclosed holes in a binary image.

    A hole is a background region not connected to the image border.
    The background connected to the border is found by reconstructing
    (by dilation) a border-seeded marker under the complement of the
    image; everything else in the complement is a hole and gets filled.

    Returns the filled image. An empty image or an all-ones image is
    returned unchanged (there is nothing to fill).
    """
    image = _as_bool_array(binary, "binary")
    complement = ~image
    border = _border_mask(image.shape)
    marker = complement & border  # background pixels on the border only
    background, _ = reconstruction_by_dilation(marker, complement)
    holes = complement & ~background
    return image | holes


def remove_border_objects(binary):
    """Keep only objects that do not touch the image border.

    Objects touching the border are found by reconstructing (by
    dilation) a border-seeded marker under the image itself; the result
    is the image minus those objects. An empty image is returned
    unchanged.
    """
    image = _as_bool_array(binary, "binary")
    border = _border_mask(image.shape)
    marker = image & border  # foreground pixels on the border only
    border_objects, _ = reconstruction_by_dilation(marker, image)
    return image & ~border_objects
