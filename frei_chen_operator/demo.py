"""Demo: Frei-Chen edge ratio on a rectangle, faint vs strong."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from frei_chen_operator.frei_chen import edge_angle, edge_magnitude, edge_ratio


def make_test_image(contrast=1.0):
    image = np.zeros((60, 80))
    image[15:45, 25:60] = contrast
    return image


def main():
    strong = make_test_image(1.0)
    faint = make_test_image(0.1)
    ratio = edge_ratio(strong)
    magnitude = edge_magnitude(strong)
    peak = np.unravel_index(np.argmax(magnitude), magnitude.shape)
    print(f"image: {strong.shape[0]}x{strong.shape[1]} white rectangle")
    print(f"peak edge magnitude {magnitude[peak]:.4f} at (row={peak[0]}, col={peak[1]})")
    print(f"edge ratio on top edge (15, 40): {ratio[15, 40]:.4f}")
    print(f"edge ratio in flat area (5, 5):  {ratio[5, 5]:.4f}")
    print(f"faint copy edge ratio on top edge: {edge_ratio(faint)[15, 40]:.4f} "
          "(contrast invariant)")
    print(f"gradient angle on left edge (30, 25): "
          f"{np.degrees(edge_angle(strong)[30, 25]):.1f} degrees (0 = rightward)")
    return peak


if __name__ == "__main__":
    main()
