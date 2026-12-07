"""Demo: dither a grayscale gradient and a colour gradient to 2 levels.

Runnable from any directory:
    python ordered_dithering/demo.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ordered_dithering import ordered_dither


def main():
    size = 128
    gradient = np.tile(np.linspace(0, 255, size), (size, 1)).round().astype(np.uint8)
    for matrix_size in (2, 4, 8):
        dithered = ordered_dither(gradient, matrix_size=matrix_size, levels=2)
        print(
            f"Bayer {matrix_size}x{matrix_size}: unique values {np.unique(dithered).tolist()}, "
            f"mean {gradient.mean():.2f} -> {dithered.mean():.2f}"
        )
    yy, xx = np.mgrid[0:size, 0:size]
    colour = np.stack([xx * 255 // (size - 1), yy * 255 // (size - 1),
                       np.full_like(xx, 128)], axis=2).astype(np.uint8)
    dithered_colour = ordered_dither(colour, matrix_size=4, levels=2)
    print(f"Colour 4x4 levels=2: unique values per channel "
          f"{[np.unique(dithered_colour[:, :, c]).tolist() for c in range(3)]}, "
          f"mean {colour.mean():.2f} -> {dithered_colour.mean():.2f}")


if __name__ == "__main__":
    main()
