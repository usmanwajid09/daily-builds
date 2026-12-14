"""Demo: Kuwahara painterly filtering of a noisy step image.

Builds a 40x60 image in [0, 1] -- dark on the left, bright on the
right, plus Gaussian noise -- and prints how much flat-region noise
the filter removes while keeping the step edge sharp.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from kuwahara_filter.kuwahara_filter import flat_region_std, kuwahara_filter


def make_test_image(height=40, width=60, seed=0):
    """Return a noisy step image: 0.2 on the left, 0.8 on the right."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width), 0.2)
    image[:, width // 2:] = 0.8
    return np.clip(image + rng.normal(0.0, 0.05, size=image.shape), 0.0, 1.0)


def main():
    image = make_test_image()
    filtered = kuwahara_filter(image, radius=2)
    left = np.zeros(image.shape, dtype=bool)
    left[:, :25] = True
    print(f"image: {image.shape[0]}x{image.shape[1]} grayscale in [0, 1]")
    print(f"flat-region std before: {flat_region_std(image, left):.4f}")
    print(f"flat-region std after:  {flat_region_std(filtered, left):.4f}")
    print(f"edge columns after: left={filtered[:, 28].mean():.3f} "
          f"right={filtered[:, 31].mean():.3f} (true 0.200 / 0.800)")
    return filtered


if __name__ == "__main__":
    main()
