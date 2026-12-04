"""Demo: morphological reconstruction — hole filling and border-object removal.

Builds a synthetic 50x70 binary image — a large disc with a hole in it,
a second smaller disc without a hole, and a small speck touching the
border — then runs :func:`fill_holes` and
:func:`remove_border_objects` on it and prints the real numeric results
(hole size filled, iteration counts, speck removed) plus a small ASCII
rendering of the before/after images.
"""

import os
import sys

import numpy as np

# Allow running as `python morphological_reconstruction/demo.py` from the
# repo root: the script's own directory lands on sys.path, not the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morphological_reconstruction import (
    fill_holes,
    reconstruction_by_dilation,
    remove_border_objects,
)


def make_test_image(height=50, width=70):
    """Return a synthetic binary image: holed disc + plain disc + border speck."""
    rows, cols = np.mgrid[0:height, 0:width]
    image = np.zeros((height, width), dtype=bool)
    # Large disc centred at (25, 22), radius 14, with a hole radius 4.
    large_disc = (rows - 25) ** 2 + (cols - 22) ** 2 <= 14 ** 2
    hole = (rows - 25) ** 2 + (cols - 22) ** 2 <= 4 ** 2
    image |= large_disc & ~hole
    # Smaller disc centred at (25, 55), radius 7, no hole.
    small_disc = (rows - 25) ** 2 + (cols - 55) ** 2 <= 7 ** 2
    image |= small_disc
    # Small speck touching the top-left border (rows 0-2, cols 0-2).
    image[0:3, 0:3] = True
    return image, large_disc, hole, small_disc


def render_ascii(image, row_step=2):
    """Render a boolean image as ASCII art ('#' = foreground).

    Each character covers a ``row_step`` x 1 block and shows '#' if any
    pixel in the block is foreground, so a one-pixel-wide feature never
    falls between sampled rows and disappears.
    """
    lines = []
    for r0 in range(0, image.shape[0], row_step):
        line = []
        for c0 in range(image.shape[1]):
            block = image[r0:r0 + row_step, c0:c0 + 1]
            line.append("#" if block.any() else " ")
        lines.append("".join(line))
    return "\n".join(lines)


def main():
    image, large_disc, hole, small_disc = make_test_image()
    hole_size = int(hole.sum())
    disc_area_before = int((image & large_disc).sum())

    # Hole filling, with the iteration count of the underlying
    # border-seeded reconstruction reported too.
    border = np.zeros(image.shape, dtype=bool)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    _, fill_iterations = reconstruction_by_dilation(
        ~image & border, ~image)
    filled = fill_holes(image)
    hole_after = int(((~filled) & large_disc).sum())
    disc_area_after = int((filled & large_disc).sum())

    # A seed inside the large disc reconstructs the whole (filled) disc.
    seed = np.zeros(image.shape, dtype=bool)
    seed[25, 22] = True
    _, seed_iterations = reconstruction_by_dilation(seed, filled)

    # Border-object removal: the speck goes, both discs stay.
    cleaned = remove_border_objects(filled)
    speck_before = int(image[0:3, 0:3].sum())
    speck_after = int(cleaned[0:3, 0:3].sum())
    small_disc_kept = int((cleaned & small_disc).sum())
    small_disc_total = int(small_disc.sum())

    print(f"image: {image.shape[0]}x{image.shape[1]} binary")
    print(f"hole size: {hole_size} pixels")
    print(f"large-disc area before fill: {disc_area_before} pixels")
    print(f"large-disc area after fill:  {disc_area_after} pixels "
          f"(grew by {disc_area_after - disc_area_before}, == hole size: "
          f"{disc_area_after - disc_area_before == hole_size})")
    print(f"hole pixels remaining after fill: {hole_after}")
    print(f"fill-holes reconstruction iterations: {fill_iterations}")
    print(f"seed-in-disc reconstruction iterations: {seed_iterations}")
    print(f"border speck pixels before: {speck_before}, "
          f"after remove_border_objects: {speck_after}")
    print(f"small disc kept: {small_disc_kept} of {small_disc_total} pixels")
    print("before (fill_holes):")
    print(render_ascii(image))
    print("after (fill_holes):")
    print(render_ascii(filled))
    return filled


if __name__ == "__main__":
    main()
