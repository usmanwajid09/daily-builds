"""Demo: fisheye-warp a synthetic checkerboard and measure the effect."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from fisheye_filter.fisheye_filter import fisheye_filter, pincushion_distort


def checkerboard(size=65, square=8):
    yy, xx = np.mgrid[0:size, 0:size]
    grey = ((xx // square + yy // square) % 2).astype(float)
    return np.stack([grey, 1.0 - grey, np.full_like(grey, 0.5)], axis=-1)


def main():
    img = checkerboard()
    print(f"input {img.shape}, centre pixel {img[32, 32]}")
    for strength in (0.0, 0.5, 1.5, 3.0):
        out = fisheye_filter(img, strength=strength)
        moved = np.abs(out - img).mean()
        print(f"strength {strength:>4}: mean |change| {moved:.4f}, "
              f"range [{out.min():.2f}, {out.max():.2f}], "
              f"centre pixel {np.round(out[32, 32], 2)}")
    pin = pincushion_distort(img, strength=0.5, fill=0.0)
    print(f"pincushion 0.5: mean |change| {np.abs(pin - img).mean():.4f}, "
          f"black border fraction {(pin[..., 0] == 0).mean():.2%}")

    # A single bright dot gets pushed outward as the centre magnifies.
    dot = np.zeros((65, 65))
    dot[32, 44] = 1.0
    warped = fisheye_filter(dot, strength=1.5)
    peak = np.unravel_index(np.argmax(warped), warped.shape)
    print(f"dot at column 44 -> peak at column {peak[1]} "
          f"(centre column 32, value {warped[peak]:.2f})")


if __name__ == "__main__":
    main()
