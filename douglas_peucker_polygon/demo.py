"""Demo: Douglas-Peucker on a noisy circle contour and a sine polyline."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from douglas_peucker_polygon.douglas_peucker import simplify_polygon, simplify_polyline


def noisy_circle(n=200, radius=50.0, seed=0):
    rng = np.random.default_rng(seed)
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = radius + rng.normal(0, 0.4, n)
    return np.column_stack([r * np.cos(theta), r * np.sin(theta)])


def main():
    circle = noisy_circle()
    for epsilon in (0.5, 2.0, 5.0):
        simplified = simplify_polygon(circle, epsilon)
        print(f"circle: {len(circle)} points -> {len(simplified)} "
              f"at epsilon={epsilon}")
    x = np.linspace(0, 10, 101)
    sine = np.column_stack([x, np.sin(x)])
    simplified = simplify_polyline(sine, epsilon=0.05)
    print(f"sine polyline: {len(sine)} points -> {len(simplified)} at epsilon=0.05")
    print(f"endpoints kept: {simplified[0].tolist()} ... {simplified[-1].tolist()}")
    return simplified


if __name__ == "__main__":
    main()
