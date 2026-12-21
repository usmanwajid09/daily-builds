"""Demo: crosshatch_filter tone ladder and spacing sweep."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from crosshatch_filter.crosshatch_filter import (
    apply_crosshatch,
    ink_coverage,
    make_test_image,
    to_grayscale,
)


def main():
    image = make_test_image(64, 64)
    gray = to_grayscale(image)
    print(f"image: 64x64x3 gradients+dark disc, grayscale mean={gray.mean():.4f} "
          f"std={gray.std():.4f}")
    print("flat-tone ladder (darker tone -> more hatch directions -> more ink):")
    for tone in (1.0, 0.9, 0.7, 0.5, 0.3, 0.1, 0.0):
        out = apply_crosshatch(np.full((48, 48), tone))
        print(f"  tone={tone:.1f}  mean={out.mean():.4f}  "
              f"ink coverage={ink_coverage(out):.4f}")
    for spacing in (4, 6, 10):
        out = apply_crosshatch(image, spacing=spacing)
        print(f"spacing={spacing:2d}  mean={out.mean():.4f}  "
              f"ink coverage={ink_coverage(out):.4f}  "
              f"unique values={len(np.unique(out))}")


if __name__ == "__main__":
    main()
