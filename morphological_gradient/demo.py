"""Demo: morphological gradient on a synthetic image.

Builds a 64x64 image (bright disc + bright rectangle), computes the
standard, internal and external morphological gradients, the multi-scale
gradient, and prints each gradient's maximum response and edge-pixel
count, with a small ASCII rendering of the standard gradient.
"""

import os
import sys

import numpy as np

# Allow running as `python morphological_gradient/demo.py` from any cwd.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morphological_gradient.morphological_gradient import (
    edge_pixel_count,
    morphological_gradient,
    multiscale_morphological_gradient,
)


def make_test_image(height=64, width=64):
    """Bright disc + bright rectangle on a dark background."""
    yy, xx = np.mgrid[0:height, 0:width]
    image = np.zeros((height, width), dtype=np.float64)
    image[(yy - 20) ** 2 + (xx - 20) ** 2 <= 10 ** 2] = 200.0
    image[40:55, 40:58] = 180.0
    return image


def ascii_render(gradient, rows=16, cols=32):
    """Downsample a gradient to ASCII: '#' where the gradient is strong."""
    step_r = gradient.shape[0] // rows
    step_c = gradient.shape[1] // cols
    small = gradient.reshape(rows, step_r, cols, step_c).max(axis=(1, 3))
    threshold = small.max() * 0.5
    return "\n".join(
        "".join("#" if v >= threshold else "." for v in row) for row in small
    )


def main():
    image = make_test_image()
    for mode in ("standard", "internal", "external"):
        grad = morphological_gradient(image, size=3, shape="square", mode=mode)
        print(
            f"{mode:>9} gradient: max={grad.max():6.1f}  "
            f"edge pixels={edge_pixel_count(grad)}"
        )
    multi = multiscale_morphological_gradient(image, sizes=(3, 5, 7))
    print(
        f"multiscale gradient: max={multi.max():6.1f}  "
        f"edge pixels={edge_pixel_count(multi)}"
    )
    grad = morphological_gradient(image, size=3, shape="square", mode="standard")
    print("Standard gradient (ASCII, # = edge):")
    print(ascii_render(grad))


if __name__ == "__main__":
    main()
