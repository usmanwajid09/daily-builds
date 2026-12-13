"""Domain Transform Filter demo: noisy synthetic step-edge image.

Builds a grayscale image (0.2 left, 0.8 right, Gaussian noise), filters
it, and prints flat-region noise before/after versus the surviving
step height -- an edge-preserving filter should slash the former while
keeping the latter.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from domain_transform_filter.domain_transform_filter import domain_transform_filter


def make_test_image(height=48, width=64, seed=0):
    """Return a noisy step image in [0, 1]: 0.2 left, 0.8 right."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width), 0.2)
    image[:, width // 2:] = 0.8
    return image + rng.normal(0.0, 0.03, size=image.shape)


def main():
    image = make_test_image()
    filtered = domain_transform_filter(image, sigma_s=30.0, sigma_r=0.4, iterations=3)
    left = (slice(None), slice(2, 24))
    right = (slice(None), slice(40, 62))
    print(f"image: {image.shape[0]}x{image.shape[1]} grayscale in [0, 1]")
    print(f"flat-region std before: left={image[left].std():.4f} right={image[right].std():.4f}")
    print(f"flat-region std after:  left={filtered[left].std():.4f} right={filtered[right].std():.4f}")
    step_before = image[:, 40].mean() - image[:, 23].mean()
    step_after = filtered[:, 40].mean() - filtered[:, 23].mean()
    print(f"step height before: {step_before:.3f}")
    print(f"step height after:  {step_after:.3f}")
    print(f"edge jump at boundary after: {filtered[:, 32].mean() - filtered[:, 31].mean():.3f}")
    return filtered


if __name__ == "__main__":
    main()
