"""Demo: convert known colours and a random image RGB -> HSV -> RGB."""

import numpy as np

from hsv_color_converter.hsv_color_converter import hsv_to_rgb, rgb_to_hsv, shift_hue


def main():
    names = ["red", "green", "blue", "yellow", "white", "grey", "black"]
    pixels = np.array(
        [[[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0],
          [1, 1, 1], [0.5, 0.5, 0.5], [0, 0, 0]]], dtype=np.float64
    )
    hsv = rgb_to_hsv(pixels)
    for name, rgb, h in zip(names, pixels[0], hsv[0]):
        print(f"{name:7s} RGB {rgb} -> HSV (H={h[0]:6.1f} deg, S={h[1]:.3f}, V={h[2]:.3f})")

    rng = np.random.default_rng(42)
    image = rng.random((64, 64, 3))
    round_trip = hsv_to_rgb(rgb_to_hsv(image))
    print(f"round-trip max error on 64x64 random image: {np.abs(round_trip - image).max():.3e}")
    print(f"red shifted by +120 deg: {shift_hue(pixels[:, :1], 120.0)[0, 0]} (green)")


if __name__ == "__main__":
    main()
