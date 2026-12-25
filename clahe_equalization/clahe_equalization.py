"""CLAHE: contrast-limited adaptive histogram equalisation (numpy).

Plain histogram equalisation stretches contrast globally, so a bright
sky can wash out a dark foreground.  CLAHE (Pizer et al.) splits the
grayscale image into tiles, equalises each tile from its own
histogram, *clips* each histogram bin at ``clip_limit`` times the
average bin height (redistributing the excess) so near-uniform tiles
do not amplify noise, and bilinearly interpolates between neighbouring
tile mappings so tile borders stay invisible.

Images are 2-D float arrays in ``[0, 1]``; the result is the same
shape, also in ``[0, 1]``.  ``histogram_equalization`` is the global
version, handy for comparison.  Invalid input raises ``ValueError``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["clahe", "histogram_equalization", "clipped_histogram"]


def _validate_image(image):
    try:
        img = np.asarray(image, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("image must be a numeric 2-D array") from None
    if img.ndim != 2:
        raise ValueError(
            f"image must be 2-D grayscale, got shape {img.shape}")
    if img.size == 0:
        raise ValueError("image must not be empty")
    if not np.all(np.isfinite(img)):
        raise ValueError("image must contain only finite values (no NaN/inf)")
    if img.min() < 0.0 or img.max() > 1.0:
        raise ValueError(
            f"image values must lie in [0, 1], got range "
            f"[{img.min():.3g}, {img.max():.3g}] (divide 8-bit images by 255)")
    return img


def _validate_nbins(nbins):
    if isinstance(nbins, bool) or not isinstance(
            nbins, (int, np.integer)):
        raise ValueError(f"nbins must be an integer, got {nbins!r}")
    if not 2 <= nbins <= 256:
        raise ValueError(f"nbins must be between 2 and 256, got {nbins}")
    return int(nbins)


def _validate_clip_limit(clip_limit):
    if isinstance(clip_limit, bool) or not isinstance(
            clip_limit, (int, float, np.integer, np.floating)):
        raise ValueError(f"clip_limit must be a number, got {clip_limit!r}")
    clip_limit = float(clip_limit)
    if not np.isfinite(clip_limit) or clip_limit <= 0:
        raise ValueError(
            f"clip_limit must be positive and finite, got {clip_limit}")
    return clip_limit


def _validate_tile_grid(tile_grid, shape):
    if isinstance(tile_grid, (int, np.integer)) and not isinstance(
            tile_grid, bool):
        tile_grid = (int(tile_grid), int(tile_grid))
    try:
        tiles = tuple(tile_grid)
    except TypeError:
        raise ValueError(
            f"tile_grid must be an int or (rows, cols) pair, "
            f"got {tile_grid!r}") from None
    if len(tiles) != 2:
        raise ValueError(
            f"tile_grid must be an int or (rows, cols) pair, got {tile_grid!r}")
    for name, value, dim in zip(("rows", "cols"), tiles, shape):
        if isinstance(value, bool) or not isinstance(
                value, (int, np.integer)):
            raise ValueError(f"tile_grid {name} must be an integer, got {value!r}")
        if value < 1:
            raise ValueError(f"tile_grid {name} must be at least 1, got {value}")
        if value > dim:
            raise ValueError(
                f"tile_grid {name}={value} exceeds the image dimension {dim}; "
                f"each tile needs at least one pixel")
    return int(tiles[0]), int(tiles[1])


def _bin_index(img, nbins):
    return np.minimum((img * nbins).astype(int), nbins - 1)


def clipped_histogram(values, nbins=256, clip_limit=2.0):
    """Histogram of ``values`` in [0, 1] with bins clipped + redistributed.

    No bin exceeds ``clip_limit * (count / nbins)`` by more than the
    uniform redistribution share; the total count is preserved.
    """
    nbins = _validate_nbins(nbins)
    clip_limit = _validate_clip_limit(clip_limit)
    values = np.asarray(values, dtype=float).ravel()
    if values.size == 0:
        raise ValueError("values must not be empty")
    if not np.all(np.isfinite(values)) or values.min() < 0 or values.max() > 1:
        raise ValueError("values must be finite and lie in [0, 1]")
    hist = np.bincount(_bin_index(values, nbins),
                       minlength=nbins).astype(float)
    limit = clip_limit * values.size / nbins
    if limit < 1.0:
        limit = 1.0  # a bin holding a single pixel is never clipped away
    # Iteratively clip and spread the excess evenly over unclipped bins.
    for _ in range(nbins):
        excess = np.sum(np.maximum(hist - limit, 0.0))
        if excess <= 1e-9:
            break
        hist = np.minimum(hist, limit)
        room = hist < limit - 1e-12
        if not np.any(room):
            hist += excess / nbins
            break
        share = excess / room.sum()
        hist[room] += share
    return hist


def _mapping_from_hist(hist):
    """Equalisation LUT from a histogram (normalised CDF).

    A single-valued (constant) tile maps to the identity (bin centres)
    instead of collapsing everything to one extreme.
    """
    cdf = np.cumsum(hist)
    total = cdf[-1]
    nonzero = cdf[cdf > 0]
    if nonzero.size == 0 or total <= nonzero[0]:
        return (np.arange(len(hist)) + 0.5) / len(hist)
    lut = (cdf - nonzero[0]) / (total - nonzero[0])
    return np.clip(lut, 0.0, 1.0)


def histogram_equalization(image, nbins=256):
    """Global histogram equalisation of a grayscale image in [0, 1]."""
    img = _validate_image(image)
    nbins = _validate_nbins(nbins)
    hist = np.bincount(_bin_index(img, nbins).ravel(),
                       minlength=nbins).astype(float)
    return _mapping_from_hist(hist)[_bin_index(img, nbins)]


def _tile_edges(length, tiles):
    return np.linspace(0, length, tiles + 1).round().astype(int)


def _interp_axis(length, edges):
    """For each position: (tile_a, tile_b, weight_of_b) by tile centres."""
    centres = (edges[:-1] + edges[1:] - 1) / 2.0
    pos = np.arange(length, dtype=float)
    if len(centres) == 1:
        zeros = np.zeros(length, dtype=int)
        return zeros, zeros, np.zeros(length)
    idx = np.searchsorted(centres, pos)  # first centre >= pos
    idx = np.clip(idx, 1, len(centres) - 1)
    lo, hi = centres[idx - 1], centres[idx]
    weight = np.clip((pos - lo) / np.maximum(hi - lo, 1e-9), 0.0, 1.0)
    weight = np.where(pos <= centres[0], 0.0, weight)
    weight = np.where(pos >= centres[-1], 1.0, weight)
    return idx - 1, idx, weight


def clahe(image, tile_grid=(8, 8), clip_limit=2.0, nbins=256):
    """Apply CLAHE to a grayscale image in [0, 1]; returns a new array.

    ``tile_grid`` is an int or ``(tile_rows, tile_cols)``;
    ``clip_limit`` caps each tile histogram bin at that multiple of
    the average bin height (lower = gentler; very large values
    approach plain adaptive equalisation).
    """
    img = _validate_image(image)
    nbins = _validate_nbins(nbins)
    clip_limit = _validate_clip_limit(clip_limit)
    tile_rows, tile_cols = _validate_tile_grid(tile_grid, img.shape)
    row_edges = _tile_edges(img.shape[0], tile_rows)
    col_edges = _tile_edges(img.shape[1], tile_cols)

    luts = np.empty((tile_rows, tile_cols, nbins))
    for tr in range(tile_rows):
        for tc in range(tile_cols):
            tile = img[row_edges[tr]:row_edges[tr + 1],
                       col_edges[tc]:col_edges[tc + 1]]
            hist = clipped_histogram(tile, nbins=nbins,
                                     clip_limit=clip_limit)
            luts[tr, tc] = _mapping_from_hist(hist)

    bins = _bin_index(img, nbins)
    r0, r1, wr = _interp_axis(img.shape[0], row_edges)
    c0, c1, wc = _interp_axis(img.shape[1], col_edges)
    # Gather each corner tile's mapped value for every pixel, then blend.
    def corner(tile_r, tile_c):
        return luts[tile_r[:, None], tile_c[None, :], bins]

    top = corner(r0, c0) * (1 - wc)[None, :] + corner(r0, c1) * wc[None, :]
    bottom = corner(r1, c0) * (1 - wc)[None, :] + corner(r1, c1) * wc[None, :]
    out = top * (1 - wr)[:, None] + bottom * wr[:, None]
    return np.clip(out, 0.0, 1.0)
