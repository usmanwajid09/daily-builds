"""Demo: label 3 blobs + noise dots, keep only the real components."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from connected_components.labeling import label_components, component_stats

CENTRES = [(20, 20), (20, 60), (55, 40)]  # (y, x)
RADII = [8, 6, 10]
MIN_SIZE = 5


def make_image(size=80, seed=7):
    """Three filled discs plus isolated single-pixel noise dots."""
    img = np.zeros((size, size), dtype=bool)
    yy, xx = np.mgrid[0:size, 0:size]
    for (cy, cx), r in zip(CENTRES, RADII):
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2] = True
    rng = np.random.default_rng(seed)
    # Noise dots placed away from the discs.
    placed = 0
    while placed < 12:
        y, x = rng.integers(0, size, size=2)
        if all((y - cy) ** 2 + (x - cx) ** 2 > (r + 3) ** 2
               for (cy, cx), r in zip(CENTRES, RADII)):
            img[y, x] = True
            placed += 1
    return img


def main():
    img = make_image()
    labels, n = label_components(img, connectivity=8)
    stats = component_stats(labels, n)
    big = [s for s in stats if s["area"] >= MIN_SIZE]
    print("Raw components (incl. noise dots): %d" % n)
    print("Components with area >= %d: %d" % (MIN_SIZE, len(big)))
    for s in sorted(big, key=lambda s: s["label"]):
        print("label %d: area=%d centroid=(%.1f, %.1f) bbox=%s"
              % (s["label"], s["area"], s["centroid"][0], s["centroid"][1], s["bbox"]))
    print("Planted centres (y, x): %s" % (CENTRES,))
    for s in big:
        dists = [abs(s["centroid"][0] - cy) + abs(s["centroid"][1] - cx)
                 for cy, cx in CENTRES]
        print("label %d nearest planted centre distance: %.2f px"
              % (s["label"], min(dists)))


if __name__ == "__main__":
    main()
