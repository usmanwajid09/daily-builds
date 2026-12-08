"""Demo: single-scale Retinex removes a left-to-right lighting gradient."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retinex_ssr.retinex import retinex_ssr


def make_test_image(height=64, width=96):
    """Checkerboard reflectance under a strong horizontal illumination ramp."""
    rows, cols = np.mgrid[0:height, 0:width]
    reflectance = np.where((rows // 8 + cols // 8) % 2 == 0, 0.9, 0.35)
    illumination = np.linspace(40.0, 255.0, width)[None, :]
    return reflectance * illumination


def main():
    image = make_test_image()
    corrected = retinex_ssr(image, sigma=15.0, gain=80.0, offset=128.0)
    left = image[:, :16].mean()
    right = image[:, -16:].mean()
    c_left = corrected[:, :16].mean()
    c_right = corrected[:, -16:].mean()
    print(f"image: {image.shape[0]}x{image.shape[1]} checkerboard under lighting ramp")
    print(f"mean brightness left vs right: before {left:.1f} vs {right:.1f} "
          f"(ratio {right / left:.2f}x), after Retinex {c_left:.1f} vs {c_right:.1f} "
          f"(ratio {c_right / c_left:.2f}x)")
    return corrected


if __name__ == "__main__":
    main()
