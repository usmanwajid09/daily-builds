"""Demo: halftone_filter tone preservation and cell-size sweep."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from halftone_filter.halftone_filter import (
    apply_halftone,
    dot_radius,
    ink_coverage,
    make_test_image,
    to_grayscale,
)


def main():
    image = make_test_image(64, 64)
    gray = to_grayscale(image)
    print(f"image: 64x64x3 gradients+dark disc, grayscale mean={gray.mean():.4f} "
          f"std={gray.std():.4f}")
    print("flat tones: output mean should track the input tone")
    for tone in (1.0, 0.75, 0.5, 0.25, 0.0):
        out = apply_halftone(np.full((64, 64), tone), cell_size=16)
        print(f"  tone={tone:.2f}  dot radius={dot_radius(1 - tone, 16):.2f}px  "
              f"out mean={out.mean():.4f}  ink coverage={ink_coverage(out):.4f}")
    for cell_size in (4, 6, 10):
        out = apply_halftone(image, cell_size=cell_size)
        print(f"cell_size={cell_size:2d}  out mean={out.mean():.4f} "
              f"(input {gray.mean():.4f})  unique values={np.unique(out)}")


if __name__ == "__main__":
    main()
