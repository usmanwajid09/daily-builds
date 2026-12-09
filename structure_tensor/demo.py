"""Demo: structure tensor on an image with an edge, a corner and flat area."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from structure_tensor.structure_tensor import (
    coherence_map,
    eigenvalues,
    harris_response,
    shi_tomasi_response,
    structure_tensor,
)


def make_test_image(height=80, width=100):
    """White rectangle on black: straight edges plus four corners."""
    image = np.zeros((height, width))
    image[20:60, 30:75] = 1.0
    return image


def main():
    image = make_test_image()
    lambda1, lambda2 = eigenvalues(*structure_tensor(image, sigma=1.5))
    harris = harris_response(image, sigma=1.5)
    shi_tomasi = shi_tomasi_response(image, sigma=1.5)
    coherence = coherence_map(image, sigma=1.5)
    corner = np.unravel_index(np.argmax(harris), harris.shape)
    print(f"image: {image.shape[0]}x{image.shape[1]} grayscale (white rectangle)")
    print(f"strongest Harris corner at (row={corner[0]}, col={corner[1]}), "
          f"response={harris[corner]:.5f}")
    print(f"max Shi-Tomasi (min eigenvalue): {shi_tomasi.max():.5f}")
    print(f"max lambda1 (edge strength): {lambda1.max():.5f}")
    print(f"lambda2 at corner: {lambda2[corner]:.5f}")
    print(f"mean coherence on rectangle top edge: "
          f"{coherence[20, 40:65].mean():.3f}")
    print(f"flat-region lambda1 at (5, 5): {lambda1[5, 5]:.6f}")
    return corner


if __name__ == "__main__":
    main()
