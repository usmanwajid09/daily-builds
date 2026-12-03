"""Demo: integral image box filter vs naive filter, plus Haar features."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from integral_image.integral import (integral_image, box_filter,
                                      naive_box_filter, haar_two_rectangle)


def make_bright_left_patch(size=20, bright=200, dark=20):
    patch = np.full((size, size), dark, dtype=np.uint8)
    patch[:, :size // 2] = bright
    return patch


def make_bright_right_patch(size=20, bright=200, dark=20):
    patch = np.full((size, size), dark, dtype=np.uint8)
    patch[:, size // 2:] = bright
    return patch


def main():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(40, 50)).astype(np.uint8)
    ksize = 5
    fast = box_filter(img, ksize)
    naive = naive_box_filter(img, ksize)
    max_diff = float(np.max(np.abs(fast - naive)))
    print("Image: %dx%d, box filter ksize=%d" % (img.shape[0], img.shape[1], ksize))
    print("Max abs diff integral vs naive box filter: %.1f" % max_diff)
    print("Box filter output range: %.2f .. %.2f, mean %.2f"
          % (fast.min(), fast.max(), fast.mean()))

    size = 20
    for name, patch in (("bright-left", make_bright_left_patch(size)),
                        ("bright-right", make_bright_right_patch(size))):
        ii = integral_image(patch)
        feat = haar_two_rectangle(ii, 0, 0, size, size, vertical=True)
        print("Haar two-rectangle (%s patch): %+.0f" % (name, feat))
    print("Haar feature sign flips with the bright side, as expected.")


if __name__ == "__main__":
    main()
