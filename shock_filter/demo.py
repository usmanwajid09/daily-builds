"""Demo: shock-filter sharpening of a blurred step edge.

Builds a 30x60 step image in [0, 1] (0.2 left, 0.8 right), blurs it
with a Gaussian so the edge becomes a soft ramp, then runs the
Osher-Rudin shock filter and prints how much steeper the edge gets.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from shock_filter.shock_filter import gaussian_blur, max_edge_gradient, shock_filter


def make_blurred_step(height=30, width=60, sigma=2.0):
    """Return a Gaussian-blurred vertical step, 0.2 -> 0.8."""
    image = np.full((height, width), 0.2)
    image[:, width // 2:] = 0.8
    return gaussian_blur(image, sigma=sigma)


def main():
    blurred = make_blurred_step()
    sharpened = shock_filter(blurred, iterations=10, dt=0.1, sigma=1.0)
    print(f"image: {blurred.shape[0]}x{blurred.shape[1]} grayscale in [0, 1]")
    print(f"max edge gradient before: {max_edge_gradient(blurred):.4f}")
    print(f"max edge gradient after:  {max_edge_gradient(sharpened):.4f}")
    row = sharpened[sharpened.shape[0] // 2, 26:34]
    print("centre-row profile across edge:",
          " ".join(f"{value:.3f}" for value in row))
    return sharpened


if __name__ == "__main__":
    main()
