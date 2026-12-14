"""Demo: surface blur smoothing noise while keeping a step edge.

Builds a 40x60 image in [0, 1] -- dark on the left, bright on the
right, plus Gaussian noise -- and prints the flat-region noise before
and after, plus the edge contrast that survives.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from surface_blur_filter.surface_blur_filter import edge_contrast, surface_blur


def make_test_image(height=40, width=60, seed=0):
    """Return a noisy step image: 0.2 on the left, 0.8 on the right."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width), 0.2)
    image[:, width // 2:] = 0.8
    return np.clip(image + rng.normal(0.0, 0.05, size=image.shape), 0.0, 1.0)


def main():
    image = make_test_image()
    filtered = surface_blur(image, radius=4, threshold=0.15)
    print(f"image: {image.shape[0]}x{image.shape[1]} grayscale in [0, 1]")
    print(f"flat-region std before: {image[:, :25].std():.4f}")
    print(f"flat-region std after:  {filtered[:, :25].std():.4f}")
    print(f"edge contrast before: {edge_contrast(image, 29):.3f}")
    print(f"edge contrast after:  {edge_contrast(filtered, 29):.3f} "
          f"(true step 0.600)")
    return filtered


if __name__ == "__main__":
    main()
