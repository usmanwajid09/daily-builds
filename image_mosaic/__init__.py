"""Photomosaic builder: replace each cell of a target image with the
synthetic tile whose mean colour is closest to the cell's mean colour.
"""

from .image_mosaic import (
    build_mosaic,
    generate_tile_library,
    mosaic_error,
    tile_mean_colours,
)

__all__ = [
    "generate_tile_library",
    "tile_mean_colours",
    "build_mosaic",
    "mosaic_error",
]
