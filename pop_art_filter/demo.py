"""Demo: pop_art_filter posterised bands and the 2x2 Warhol grid."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from pop_art_filter.pop_art_filter import (
    PALETTES,
    apply_pop_art,
    luminance_bands,
    make_test_image,
    pop_art_grid,
    resolve_palette,
    unique_colours,
)


def main():
    image = make_test_image(64, 64)
    print(f"image: 64x64x3 gradients+dark disc, mean={image.mean():.4f}")
    bands = luminance_bands(image, levels=4)
    print(f"levels=4 band shares: "
          f"{[round(float(np.mean(bands == b)), 3) for b in range(4)]}")
    for name in PALETTES:
        out = apply_pop_art(image, levels=4, palette=name)
        print(f"palette={name:9s} colours={unique_colours(out)} "
              f"darkest={np.round(resolve_palette(name, 4)[0], 2)} "
              f"lightest={np.round(resolve_palette(name, 4)[-1], 2)}")
    grid = pop_art_grid(image, levels=4)
    print(f"2x2 grid: shape={grid.shape} colours={unique_colours(grid)} "
          f"(4 palettes x 4 bands)")
    ramp = np.tile(np.linspace(0.0, 1.0, 64), (16, 1))
    print(f"gray ramp -> {unique_colours(apply_pop_art(ramp, levels=6))} "
          f"flat colours at levels=6")


if __name__ == "__main__":
    main()
