"""Photomosaic builder (numpy + stdlib only).

A photomosaic replaces each small cell of a target image with the tile
from a library whose mean colour is closest (Euclidean distance in RGB)
to the cell's mean colour. Tiles here are small synthetic patterns, so
no image files are needed.
"""

import numpy as np

__all__ = [
    "generate_tile_library",
    "tile_mean_colours",
    "build_mosaic",
    "mosaic_error",
]


def _validate_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _base_colour(index):
    """Deterministic grid colour for tile ``index``.

    The red/green/blue channels each cycle through {0, 85, 170, 255},
    so the first 64 tiles cover all 64 combinations of that coarse
    RGB grid. Tile ``index`` depends only on ``index`` (never on the
    library size), so a smaller library is a prefix of a larger one.
    """
    r = (index % 4) * 85
    g = ((index // 4) % 4) * 85
    b = ((index // 16) % 4) * 85
    return np.array([r, g, b], dtype=np.uint8)


def _second_colour(base):
    """A nearby colour derived from ``base`` (used by patterns).

    Deliberately close to ``base`` (each channel +32, clipped) so a
    patterned tile's mean colour stays near its base colour and the
    library's mean colours keep covering the colour space. Using the
    complement here would drag every patterned tile's mean towards
    mid-grey.
    """
    return np.clip(base.astype(np.int16) + 32, 0, 255).astype(np.uint8)


def generate_tile_library(n_tiles=64, tile_size=16, seed=0):
    """Return a list of ``n_tiles`` synthetic tile images.

    Each tile is a ``tile_size`` x ``tile_size`` x 3 uint8 array. The
    pattern cycles through solid colour, gradient, stripes,
    checkerboard, circle and noise, and the base colours step through
    a coarse RGB grid so the tile mean colours cover the colour space.
    """
    n_tiles = _validate_positive_int(n_tiles, "n_tiles")
    tile_size = _validate_positive_int(tile_size, "tile_size")
    rng = np.random.default_rng(seed)

    tiles = []
    yy, xx = np.mgrid[0:tile_size, 0:tile_size]
    for i in range(n_tiles):
        base = _base_colour(i)
        other = _second_colour(base)
        kind = i % 6
        if kind == 0:  # solid colour
            tile = np.broadcast_to(base, (tile_size, tile_size, 3)).copy()
        elif kind == 1:  # horizontal gradient, base -> other
            t = np.linspace(0.0, 1.0, tile_size).reshape(1, tile_size, 1)
            tile = (base.astype(np.float64) * (1.0 - t)
                    + other.astype(np.float64) * t)
            tile = np.broadcast_to(tile, (tile_size, tile_size, 3)).copy()
        elif kind == 2:  # vertical stripes, base / other
            stripe = (xx // max(1, tile_size // 4)) % 2 == 0
            tile = np.where(stripe[..., None], base, other)
        elif kind == 3:  # checkerboard, base / other
            block = max(1, tile_size // 4)
            checker = ((xx // block) + (yy // block)) % 2 == 0
            tile = np.where(checker[..., None], base, other)
        elif kind == 4:  # circle of `other` on a `base` background
            centre = (tile_size - 1) / 2.0
            dist = np.sqrt((xx - centre) ** 2 + (yy - centre) ** 2)
            circle = dist <= tile_size / 3.0
            tile = np.where(circle[..., None], other, base)
        else:  # noise around base
            noise = rng.integers(-40, 41, size=(tile_size, tile_size, 3))
            tile = np.clip(base.astype(np.int16) + noise, 0, 255)
        tiles.append(np.ascontiguousarray(tile, dtype=np.uint8))
    return tiles


def tile_mean_colours(tiles):
    """Return the mean RGB colour of each tile as a float64 (n, 3) array."""
    tiles = _validate_tiles(tiles)
    return np.array([t.mean(axis=(0, 1)) for t in tiles], dtype=np.float64)


def _validate_tiles(tiles):
    if isinstance(tiles, np.ndarray):
        if tiles.ndim == 4:
            tiles = [tiles[k] for k in range(tiles.shape[0])]
        else:
            raise ValueError(
                "tiles must be a non-empty list of 3D (H, W, 3) arrays, "
                f"got an array with shape {tiles.shape}"
            )
    if not isinstance(tiles, (list, tuple)) or len(tiles) == 0:
        raise ValueError("tiles must be a non-empty list of tile images")
    tiles = [np.asarray(t) for t in tiles]
    for k, t in enumerate(tiles):
        if t.ndim != 3 or t.shape[2] != 3:
            raise ValueError(
                f"tile {k} must be a 3D array with shape (H, W, 3), "
                f"got shape {t.shape}"
            )
        if t.shape[0] == 0 or t.shape[1] == 0:
            raise ValueError(f"tile {k} must be non-empty, got shape {t.shape}")
    shapes = {t.shape for t in tiles}
    if len(shapes) != 1:
        raise ValueError(
            f"all tiles must have the same shape, got shapes {sorted(shapes)}"
        )
    return tiles


def _validate_target(target):
    target = np.asarray(target)
    if target.ndim != 3 or target.shape[2] != 3:
        raise ValueError(
            "target must be a 3D array with shape (H, W, 3), "
            f"got shape {target.shape}"
        )
    if target.shape[0] == 0 or target.shape[1] == 0:
        raise ValueError(
            f"target must be non-empty, got shape {target.shape}"
        )
    return target


def build_mosaic(target, tiles, tile_size=16):
    """Build a photomosaic of ``target`` from ``tiles``.

    The target is split into ``tile_size`` x ``tile_size`` cells; each
    cell is replaced by the tile whose mean colour is closest
    (Euclidean distance in RGB) to the cell's mean colour.

    If the target height/width are not multiples of ``tile_size`` the
    target is cropped to the largest multiple (the excess rows/columns
    on the bottom/right are dropped) and the mosaic has the cropped
    size.

    Returns ``(mosaic, tile_indices)`` where ``mosaic`` is a uint8
    array the same shape as the (possibly cropped) target and
    ``tile_indices`` is a 2D int array with one chosen tile index per
    cell.
    """
    target = _validate_target(target)
    tiles = _validate_tiles(tiles)
    tile_size = _validate_positive_int(tile_size, "tile_size")
    if tiles[0].shape[0] != tile_size or tiles[0].shape[1] != tile_size:
        raise ValueError(
            f"tiles are {tiles[0].shape[0]}x{tiles[0].shape[1]} but "
            f"tile_size is {tile_size}; tiles must be tile_size x tile_size"
        )

    rows = target.shape[0] // tile_size
    cols = target.shape[1] // tile_size
    if rows == 0 or cols == 0:
        raise ValueError(
            f"target shape {target.shape[:2]} is smaller than tile_size "
            f"{tile_size} in at least one dimension"
        )
    cropped = target[: rows * tile_size, : cols * tile_size]

    means = tile_mean_colours(tiles)  # (n_tiles, 3)
    mosaic = np.empty_like(cropped)
    tile_indices = np.empty((rows, cols), dtype=np.int64)
    for r in range(rows):
        for c in range(cols):
            cell = cropped[
                r * tile_size:(r + 1) * tile_size,
                c * tile_size:(c + 1) * tile_size,
            ]
            cell_mean = cell.mean(axis=(0, 1))
            dists = np.sqrt(((means - cell_mean) ** 2).sum(axis=1))
            best = int(np.argmin(dists))
            tile_indices[r, c] = best
            mosaic[
                r * tile_size:(r + 1) * tile_size,
                c * tile_size:(c + 1) * tile_size,
            ] = tiles[best]
    return mosaic, tile_indices


def mosaic_error(target, mosaic):
    """Mean absolute error per channel between ``target`` and ``mosaic``.

    Both images must have the same shape; returns a float in [0, 255].
    """
    target = _validate_target(target)
    mosaic = _validate_target(mosaic)
    if target.shape != mosaic.shape:
        raise ValueError(
            f"target shape {target.shape} and mosaic shape {mosaic.shape} "
            "must match"
        )
    return float(np.mean(np.abs(target.astype(np.float64)
                                 - mosaic.astype(np.float64))))
