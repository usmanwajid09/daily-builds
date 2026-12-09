"""Demo: DoG blob detection on synthetic bright and dark discs."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from difference_of_gaussians.dog import detect_blobs, dog_response, zero_crossings

# (row, col, radius, value) on a 0.5-grey background.
DISCS = [(30, 30, 6, 1.0), (30, 80, 10, 1.0), (75, 55, 8, 0.0)]


def make_test_image(height=100, width=110):
    """Grey image with two bright discs and one dark disc."""
    image = np.full((height, width), 0.5)
    rows, cols = np.mgrid[0:height, 0:width]
    for row, col, radius, value in DISCS:
        image[(rows - row) ** 2 + (cols - col) ** 2 <= radius ** 2] = value
    return image


def main():
    image = make_test_image()
    blobs = detect_blobs(image, polarity="both", threshold=0.05)
    crossings = zero_crossings(dog_response(image, 1.0, 1.6))
    print(f"image: {image.shape[0]}x{image.shape[1]} grayscale")
    print(f"true discs: {len(DISCS)}")
    print(f"blobs found: {len(blobs)}")
    for row, col, sigma, response in blobs:
        kind = "bright" if response > 0 else "dark"
        print(f"  {kind} blob at (row={row}, col={col}), "
              f"sigma={sigma:.2f}, response={response:.3f}")
    print(f"zero-crossing (edge) pixels: {int(crossings.sum())}")
    return blobs


if __name__ == "__main__":
    main()
