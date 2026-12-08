"""Demo: Shi-Tomasi corners of a bright rectangle on a dark background."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shi_tomasi_corner.shi_tomasi import detect_corners


def make_test_image(height=60, width=80):
    image = np.zeros((height, width), dtype=np.float64)
    image[15:45, 20:60] = 255.0  # rectangle: true corners near its 4 vertices
    return image


def main():
    image = make_test_image()
    corners = detect_corners(image, max_corners=20, quality_level=0.01, min_distance=8)
    print(f"image: {image.shape[0]}x{image.shape[1]} grayscale, bright rectangle rows 15-44, cols 20-59")
    print(f"corners found: {len(corners)}")
    for row, col, score in corners:
        print(f"  corner at (row={row:.0f}, col={col:.0f}) score={score:.1f}")
    return corners


if __name__ == "__main__":
    main()
