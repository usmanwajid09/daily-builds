"""Demo: RGB -> YCbCr (BT.601 full range) -> RGB for known colours + random."""

import numpy as np

from ycbcr_converter.ycbcr_converter import luma, rgb_to_ycbcr, ycbcr_to_rgb


def main():
    names = ["white", "red", "green", "blue", "mid-grey", "black"]
    pixels = np.array(
        [[[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
          [0.5, 0.5, 0.5], [0, 0, 0]]], dtype=np.float64
    )
    ycbcr = rgb_to_ycbcr(pixels)
    for name, rgb, v in zip(names, pixels[0], ycbcr[0]):
        print(f"{name:9s} RGB {rgb} -> YCbCr (Y={v[0]:.4f}, Cb={v[1]:.4f}, Cr={v[2]:.4f})")
    print(f"luma of pure green: {luma(pixels[:, 2:3])[0, 0]:.4f} (brightest primary)")

    rng = np.random.default_rng(42)
    image = rng.random((64, 64, 3))
    round_trip = ycbcr_to_rgb(rgb_to_ycbcr(image))
    print(f"round-trip max error on 64x64 random image: {np.abs(round_trip - image).max():.3e}")


if __name__ == "__main__":
    main()
