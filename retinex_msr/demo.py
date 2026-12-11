"""Demo: MSRCR evens out a strong illumination gradient."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retinex_msr.retinex_msr import msrcr


def make_shaded_image(shape=(96, 96)):
    """Coloured blocks under a left-dark to right-bright light gradient."""
    image = np.zeros(shape + (3,))
    colours = [(180, 60, 60), (60, 180, 60), (60, 60, 180), (180, 180, 60)]
    half_h, half_w = shape[0] // 2, shape[1] // 2
    image[:half_h, :half_w] = colours[0]
    image[:half_h, half_w:] = colours[1]
    image[half_h:, :half_w] = colours[2]
    image[half_h:, half_w:] = colours[3]
    gradient = np.linspace(0.15, 1.0, shape[1])[None, :, None]
    return image * gradient


def main():
    image = make_shaded_image()
    enhanced = msrcr(image, sigmas=(3.0, 10.0, 30.0))
    # Same red block: far left (deep shade) vs near centre (brighter).
    print(f"red block brightness before: left {image[24, 4].mean():.1f}, "
          f"centre {image[24, 44].mean():.1f} "
          f"(ratio {image[24, 44].mean() / image[24, 4].mean():.2f})")
    print(f"red block brightness after:  left {enhanced[24, 4].mean():.1f}, "
          f"centre {enhanced[24, 44].mean():.1f} "
          f"(ratio {enhanced[24, 44].mean() / enhanced[24, 4].mean():.2f})")
    print(f"output range: [{enhanced.min():.1f}, {enhanced.max():.1f}]")
    return enhanced


if __name__ == "__main__":
    main()
