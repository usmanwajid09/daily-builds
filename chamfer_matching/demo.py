"""Demo: chamfer template matching on a synthetic edge map.

Builds a 90x120 edge map containing a rectangle outline and a small
circle outline, then searches for the rectangle template.  The best
match should land exactly on the rectangle with a near-zero score,
while a deliberately wrong placement scores far worse.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from chamfer_matching.matching import (
    chamfer_distance,
    distance_transform,
    find_best_match,
)


def rectangle_outline(rows, cols):
    """Boolean edge map: just the outline of a rows x cols rectangle."""
    outline = np.zeros((rows, cols), dtype=bool)
    outline[0, :] = True
    outline[-1, :] = True
    outline[:, 0] = True
    outline[:, -1] = True
    return outline


def make_edge_map():
    """90x120 edge map: rectangle outline at (25, 30), circle at (65, 85)."""
    edges = np.zeros((90, 120), dtype=bool)
    edges[25:45, 30:70] = rectangle_outline(20, 40)
    rr, cc = np.ogrid[:90, :120]
    ring = np.abs((rr - 65) ** 2 + (cc - 85) ** 2 - 10 ** 2) <= 12
    edges |= ring
    return edges


def main():
    edges = make_edge_map()
    template = rectangle_outline(20, 40)
    dist = distance_transform(edges)
    print(f"distance at rectangle edge pixel (25, 30): {dist[25, 30]:.2f}")
    print(f"distance at image corner (0, 0): {dist[0, 0]:.2f}")
    print(f"distance at rectangle centre (35, 50): {dist[35, 50]:.2f}")
    top, left, score, _ = find_best_match(edges, template)
    print(f"best match at (row={top}, col={left}) score={score:.4f}")
    print(f"true rectangle position: (25, 30)")
    wrong = chamfer_distance(dist, template, 0, 0)
    print(f"chamfer score at wrong placement (0, 0): {wrong:.4f}")
    print(f"wrong placement scores {wrong:.1f}x worse than the best match")


if __name__ == "__main__":
    main()
