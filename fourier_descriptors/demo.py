"""Demo: Fourier descriptors on synthetic shapes.

Builds four 128-point contours (circle, ellipse, square, triangle),
reconstructs the circle from only 5 descriptors, prints pairwise
descriptor distances (a scaled circle should be ~0 away from the
original after normalisation), and matches a slightly noisy circle
against the four candidates.
"""

import os
import sys

import numpy as np

# Allow running as `python fourier_descriptors/demo.py` from the repo
# root: the script's own directory lands on sys.path, not the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fourier_descriptors.descriptors import (
    descriptor_distance,
    fourier_descriptors,
    match_shape,
    reconstruct_shape,
    resample_contour,
    truncate_descriptors,
)


def make_circle(n=128, radius=10.0, centre=(0.0, 0.0)):
    """Return ``n`` points on a circle of the given radius."""
    t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([
        centre[0] + radius * np.cos(t),
        centre[1] + radius * np.sin(t),
    ])


def make_ellipse(n=128, a=10.0, b=8.0, centre=(0.0, 0.0)):
    """Return ``n`` points on an ellipse with semi-axes ``a`` and ``b``."""
    t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([
        centre[0] + a * np.cos(t),
        centre[1] + b * np.sin(t),
    ])


def make_square(n=128, half=10.0):
    """Return ``n`` points evenly spaced around a square of half-side."""
    corners = np.array([
        [half, half], [-half, half], [-half, -half], [half, -half],
    ], dtype=float)
    return resample_contour(corners, n)


def make_triangle(n=128):
    """Return ``n`` points evenly spaced around a triangle."""
    corners = np.array([
        [0.0, 12.0], [-10.0, -8.0], [10.0, -8.0], [0.0, 12.0],
    ], dtype=float)
    return resample_contour(corners, n)


def mean_error(original, reconstructed):
    """Mean Euclidean distance between matching contour points."""
    return float(np.mean(np.linalg.norm(original - reconstructed, axis=1)))


def main():
    n = 128
    circle = make_circle(n)
    ellipse = make_ellipse(n)
    square = make_square(n)
    triangle = make_triangle(n)

    # --- Reconstruction: full vs truncated -------------------------
    full_desc = fourier_descriptors(circle)
    full_recon = reconstruct_shape(full_desc)
    print(f"circle, full reconstruction mean error: "
          f"{mean_error(circle, full_recon):.2e}")

    trunc5 = truncate_descriptors(full_desc, 5)
    recon5 = reconstruct_shape(trunc5)
    print(f"circle, 5-descriptor reconstruction mean error: "
          f"{mean_error(circle, recon5):.2e}")
    print(f"  (a circle needs only F1, so 5 descriptors are plenty)")

    square_desc = fourier_descriptors(square)
    square_recon5 = reconstruct_shape(
        truncate_descriptors(square_desc, 5)
    )
    print(f"square, 5-descriptor reconstruction mean error: "
          f"{mean_error(square, square_recon5):.4f}")
    print(f"  (a square's corners live in the high frequencies, "
          f"so truncation rounds them off)")

    # --- Distances between shapes (10 lowest descriptors) ---------
    def dist(a, b, n_keep=10):
        return descriptor_distance(
            truncate_descriptors(fourier_descriptors(a), n_keep),
            truncate_descriptors(fourier_descriptors(b), n_keep),
        )

    print(f"distance circle vs ellipse:      {dist(circle, ellipse):.4f}")
    print(f"distance circle vs square:       {dist(circle, square):.4f}")
    print(f"distance circle vs triangle:     {dist(circle, triangle):.4f}")
    scaled = make_circle(n, radius=25.0, centre=(100.0, -50.0))
    print(f"distance circle vs scaled circle "
          f"(r=25, moved): {dist(circle, scaled):.2e}")

    # --- Matching: noisy circle against the four candidates --------
    rng = np.random.default_rng(0)
    noisy_circle = circle + rng.normal(0.0, 0.3, circle.shape)
    names = ["circle", "ellipse", "square", "triangle"]
    best, distances = match_shape(
        noisy_circle, [circle, ellipse, square, triangle]
    )
    print(f"noisy circle query matches: {names[best]} "
          f"(index {best})")
    print("  distances: " + ", ".join(
        f"{name}={d:.4f}" for name, d in zip(names, distances)
    ))


if __name__ == "__main__":
    main()
