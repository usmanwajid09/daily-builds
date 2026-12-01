"""Demo: convexity defects of a synthetic five-pointed star.

Builds a star polygon (outer radius 30, inner radius 12) centred at
(40, 40), samples its boundary densely in order, computes the convex
hull with a from-scratch Graham scan, and prints the hull vertices
and the convexity defects (one per inner star vertex) with depths.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from convexity_defects.model import convex_hull, convexity_defects


def make_star_contour(center=(40.0, 40.0), outer=30.0, inner=12.0,
                      points_per_edge=12):
    """Ordered contour points of a five-pointed star polygon."""
    vertices = []
    for i in range(10):
        radius = outer if i % 2 == 0 else inner
        angle = -np.pi / 2 + i * np.pi / 5
        vertices.append((center[0] + radius * np.cos(angle),
                         center[1] + radius * np.sin(angle)))
    contour = []
    for i in range(10):
        a = np.array(vertices[i])
        b = np.array(vertices[(i + 1) % 10])
        for t in np.linspace(0.0, 1.0, points_per_edge, endpoint=False):
            contour.append(a + t * (b - a))
    return np.array(contour, dtype=float)


def main():
    contour = make_star_contour()
    hull = convex_hull(contour)
    defects = convexity_defects(contour, hull=hull, min_depth=1.0)
    print(f"star contour: {contour.shape[0]} points, "
          f"hull vertices: {hull.shape[0]}")
    print("hull vertices (x, y): "
          + ", ".join(f"({v[0]:.1f}, {v[1]:.1f})" for v in hull))
    print(f"convexity defects: {len(defects)}")
    for d in defects:
        print(f"  farthest ({d['farthest'][0]:.1f}, {d['farthest'][1]:.1f}) "
              f"depth {d['depth']:.2f} px, between "
              f"({d['start'][0]:.1f}, {d['start'][1]:.1f}) and "
              f"({d['end'][0]:.1f}, {d['end'][1]:.1f})")
    print("A five-pointed star has exactly five concave vertices, and "
          "each one is reported as a defect.")
    return {"contour": contour, "hull": hull, "defects": defects}


if __name__ == "__main__":
    main()
