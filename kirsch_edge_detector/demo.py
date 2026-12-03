"""Demo: Kirsch edges on a synthetic disc + rectangle scene."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kirsch_edge_detector.edges import kirsch_edges, DIRECTION_NAMES


def make_scene(size=60):
    """Black image with a white disc (centre 20,20 r=10) and rectangle."""
    img = np.zeros((size, size), dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    img[(yy - 20) ** 2 + (xx - 20) ** 2 <= 10 ** 2] = 255
    img[35:51, 35:56] = 255
    return img


def main():
    img = make_scene()
    mag, direction = kirsch_edges(img)
    threshold = 0.25 * mag.max()
    edge_mask = mag > threshold
    n_edges = int(edge_mask.sum())
    print("Scene: %dx%d disc (r=10) + rectangle" % img.shape)
    print("Max Kirsch magnitude: %.0f" % mag.max())
    print("Edge pixels above 25%% of max: %d (%.2f%% of image)"
          % (n_edges, 100.0 * n_edges / img.size))
    # Edges should hug the disc perimeter: check the ring r=9..11.
    yy, xx = np.mgrid[0:60, 0:60]
    r = np.sqrt((yy - 20) ** 2 + (xx - 20) ** 2)
    ring = (r >= 9) & (r <= 11)
    print("Disc ring pixels detected as edges: %d/%d"
          % (int((edge_mask & ring).sum()), int(ring.sum())))
    # Direction histogram over edge pixels.
    dirs, counts = np.unique(direction[edge_mask], return_counts=True)
    print("Edge directions present: %s"
          % ", ".join("%s:%d" % (DIRECTION_NAMES[d], c) for d, c in zip(dirs, counts)))
    # Uniform image must give (near) zero response.
    uniform = np.full((20, 20), 128, dtype=np.uint8)
    mag_u, _ = kirsch_edges(uniform)
    print("Uniform image max magnitude: %.1f" % mag_u.max())


if __name__ == "__main__":
    main()
