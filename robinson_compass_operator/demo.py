"""Demo: Robinson compass magnitude/direction on a rectangle."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robinson_compass_operator.robinson import edge_maps


def make_test_image():
    image = np.zeros((60, 80))
    image[15:45, 25:60] = 1.0
    return image


def main():
    image = make_test_image()
    magnitude, direction = edge_maps(image)
    peak = np.unravel_index(np.argmax(magnitude), magnitude.shape)
    print(f"image: {image.shape[0]}x{image.shape[1]} white rectangle")
    print(f"peak magnitude {magnitude[peak]:.3f} at (row={peak[0]}, col={peak[1]}), "
          f"direction {direction[peak]} degrees")
    print(f"left edge (30, 25):  magnitude={magnitude[30, 25]:.3f}, "
          f"direction={direction[30, 25]} degrees (0 = rightward)")
    print(f"top edge (15, 40):   magnitude={magnitude[15, 40]:.3f}, "
          f"direction={direction[15, 40]} degrees (90 = downward)")
    print(f"flat area (5, 5):    magnitude={magnitude[5, 5]:.3f}")
    return peak


if __name__ == "__main__":
    main()
