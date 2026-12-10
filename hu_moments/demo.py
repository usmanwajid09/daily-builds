"""Demo: Hu moments recognise the same shape moved and scaled."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hu_moments.hu_moments import centroid, hu_distance, log_hu_moments


def make_l_shape(scale=1, offset=(5, 5), canvas=(60, 60)):
    """An L tromino-ish block shape, optionally scaled and moved."""
    image = np.zeros(canvas)
    blocks = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (0, 1)]
    for row, col in blocks:
        r = offset[0] + row * 4 * scale
        c = offset[1] + col * 4 * scale
        image[r:r + 4 * scale, c:c + 4 * scale] = 1.0
    return image


def main():
    original = make_l_shape()
    moved_scaled = make_l_shape(scale=2, offset=(15, 20))
    rectangle = np.zeros((60, 60))
    rectangle[10:40, 10:25] = 1.0
    x, y = centroid(original)
    print(f"L shape centroid: x={x:.2f}, y={y:.2f}")
    print("log-Hu original:    ", np.round(log_hu_moments(original), 3))
    print("log-Hu moved+scaled:", np.round(log_hu_moments(moved_scaled), 3))
    print(f"Hu distance to moved+scaled copy: {hu_distance(original, moved_scaled):.4f}")
    print(f"Hu distance to a rectangle:       {hu_distance(original, rectangle):.4f}")
    return hu_distance(original, moved_scaled)


if __name__ == "__main__":
    main()
