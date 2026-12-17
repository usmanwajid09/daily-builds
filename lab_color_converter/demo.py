"""Demo: sRGB -> CIE L*a*b* (D65) -> sRGB, plus a delta-E comparison."""

import numpy as np

from lab_color_converter.lab_color_converter import (
    delta_e_cie76,
    lab_to_srgb,
    srgb_to_lab,
)


def main():
    names = ["white", "red", "green", "blue", "mid-grey", "black"]
    pixels = np.array(
        [[[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
          [0.5, 0.5, 0.5], [0, 0, 0]]], dtype=np.float64
    )
    lab = srgb_to_lab(pixels)
    for name, rgb, v in zip(names, pixels[0], lab[0]):
        print(f"{name:9s} sRGB {rgb} -> L*a*b* ({v[0]:7.3f}, {v[1]:8.3f}, {v[2]:8.3f})")

    red = srgb_to_lab(np.array([[[1.0, 0.0, 0.0]]]))
    near_red = srgb_to_lab(np.array([[[0.95, 0.05, 0.05]]]))
    green = srgb_to_lab(np.array([[[0.0, 1.0, 0.0]]]))
    print(f"delta-E red vs near-red: {delta_e_cie76(red, near_red)[0, 0]:.3f} (small)")
    print(f"delta-E red vs green:    {delta_e_cie76(red, green)[0, 0]:.3f} (large)")

    rng = np.random.default_rng(42)
    image = rng.random((64, 64, 3))
    round_trip = lab_to_srgb(srgb_to_lab(image))
    print(f"round-trip max error on 64x64 random image: {np.abs(round_trip - image).max():.3e}")


if __name__ == "__main__":
    main()
