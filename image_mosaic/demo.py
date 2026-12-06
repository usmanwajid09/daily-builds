"""Demo: build a photomosaic of a synthetic 128x128 target image.

Runnable from any directory:
    python image_mosaic/demo.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from image_mosaic import build_mosaic, generate_tile_library, mosaic_error


def make_target(size=128):
    """Synthetic RGB target: a red/green gradient plus coloured shapes."""
    yy, xx = np.mgrid[0:size, 0:size]
    target = np.zeros((size, size, 3), dtype=np.uint8)
    # Horizontal red gradient, vertical green gradient.
    target[:, :, 0] = (xx * 255 // (size - 1)).astype(np.uint8)
    target[:, :, 1] = (yy * 255 // (size - 1)).astype(np.uint8)
    # Blue disc in the centre.
    centre = size // 2
    disc = (xx - centre) ** 2 + (yy - centre) ** 2 <= (size // 4) ** 2
    target[disc] = (40, 40, 230)
    # Yellow rectangle, top-left.
    target[8:40, 8:48] = (235, 220, 30)
    # White diagonal stripe.
    stripe = np.abs(xx - yy) <= 2
    target[stripe] = (245, 245, 245)
    return target


def main():
    target = make_target(128)
    tiles = generate_tile_library(n_tiles=64, tile_size=16, seed=0)
    mosaic, tile_indices = build_mosaic(target, tiles, tile_size=16)
    error = mosaic_error(target, mosaic)

    print(f"Target shape: {target.shape}")
    print(f"Mosaic shape: {mosaic.shape}")
    print(f"Tile size: 16x16, cells: {tile_indices.shape[0]}x{tile_indices.shape[1]}"
          f" = {tile_indices.size}")
    print(f"Tiles in library: {len(tiles)}")
    print(f"Distinct tiles used: {len(np.unique(tile_indices))}")
    print(f"Mean absolute error: {error:.2f} (per channel, 0-255)")


if __name__ == "__main__":
    main()
