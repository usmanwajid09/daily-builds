"""Demo: sketch_filter dodge blend and radius/strength sweep."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from sketch_filter.sketch_filter import (
    apply_sketch,
    dark_pixel_fraction,
    make_test_image,
    to_grayscale,
)


def main():
    image = make_test_image(64, 64)
    gray = to_grayscale(image)
    print(f"image: 64x64x3 gradients+dark disc, grayscale mean={gray.mean():.4f} "
          f"range=[{gray.min():.3f}, {gray.max():.3f}]")
    flat = apply_sketch(np.full((32, 32), 0.4), radius=5)
    print(f"flat grey 0.4 -> sketch mean={flat.mean():.4f} (blank paper)")
    for radius in (2, 5, 10):
        out = apply_sketch(image, radius=radius)
        print(f"radius={radius:2d}  sketch mean={out.mean():.4f}  "
              f"min={out.min():.4f}  dark-pixel fraction="
              f"{dark_pixel_fraction(out):.4f}")
    for strength in (0.0, 0.5, 1.0):
        out = apply_sketch(image, radius=5, strength=strength)
        print(f"strength={strength:.1f}  sketch mean={out.mean():.4f}")


if __name__ == "__main__":
    main()
