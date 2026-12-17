"""Demo: RGB -> CMYK (K extraction) -> RGB for known colours and a random image."""

import numpy as np

from cmyk_color_converter.cmyk_color_converter import (
    cmyk_to_rgb,
    rgb_to_cmyk,
    total_ink_coverage,
)


def main():
    names = ["white", "red", "green", "blue", "cyan", "mid-grey", "black"]
    pixels = np.array(
        [[[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
          [0, 1, 1], [0.5, 0.5, 0.5], [0, 0, 0]]], dtype=np.float64
    )
    cmyk = rgb_to_cmyk(pixels)
    for name, rgb, v in zip(names, pixels[0], cmyk[0]):
        print(f"{name:9s} RGB {rgb} -> CMYK (C={v[0]:.3f}, M={v[1]:.3f}, Y={v[2]:.3f}, K={v[3]:.3f})")

    rng = np.random.default_rng(42)
    image = rng.random((64, 64, 3))
    separated = rgb_to_cmyk(image)
    round_trip = cmyk_to_rgb(separated)
    print(f"round-trip max error on 64x64 random image: {np.abs(round_trip - image).max():.3e}")
    print(f"mean total ink coverage: {total_ink_coverage(separated):.3f} (max possible 4.0)")


if __name__ == "__main__":
    main()
