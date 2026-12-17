"""Demo: sRGB -> CIE XYZ (D65) -> sRGB for known colours and a random image."""

import numpy as np

from xyz_color_converter.xyz_color_converter import srgb_to_xyz, xyz_to_srgb


def main():
    names = ["white", "red", "green", "blue", "mid-grey", "black"]
    pixels = np.array(
        [[[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
          [0.5, 0.5, 0.5], [0, 0, 0]]], dtype=np.float64
    )
    xyz = srgb_to_xyz(pixels)
    for name, rgb, v in zip(names, pixels[0], xyz[0]):
        print(f"{name:9s} sRGB {rgb} -> XYZ ({v[0]:.5f}, {v[1]:.5f}, {v[2]:.5f})")

    rng = np.random.default_rng(42)
    image = rng.random((64, 64, 3))
    round_trip = xyz_to_srgb(srgb_to_xyz(image))
    print(f"round-trip max error on 64x64 random image: {np.abs(round_trip - image).max():.3e}")


if __name__ == "__main__":
    main()
