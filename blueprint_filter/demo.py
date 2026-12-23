"""Demo: blueprint_filter inverted tones and Sobel edge overlay."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from blueprint_filter.blueprint_filter import (
    DEFAULT_BLUE,
    apply_blueprint,
    line_coverage,
    make_test_image,
    sobel_edge_magnitude,
)


def main():
    image = make_test_image(64, 64)
    print(f"image: 64x64x3 gradients+dark disc, mean={image.mean():.4f}")
    edges = sobel_edge_magnitude(image)
    print(f"Sobel edges: mean={edges.mean():.4f} max={edges.max():.4f}")
    print(f"white paper -> {np.round(apply_blueprint(np.ones((4, 4)))[0, 0], 3)}"
          f" (blueprint blue {DEFAULT_BLUE})")
    print(f"black ink   -> {np.round(apply_blueprint(np.zeros((4, 4)))[0, 0], 3)}"
          f" (near-white line)")
    for edge_strength in (0.0, 1.0, 2.0):
        out = apply_blueprint(image, edge_strength=edge_strength)
        print(f"edge_strength={edge_strength:.1f}  out mean={out.mean():.4f}  "
              f"line coverage={line_coverage(out):.4f}")
    step = np.zeros((32, 32))
    step[:, 16:] = 1.0
    out = apply_blueprint(step, edge_strength=1.0)
    print(f"step edge: boundary pixel={np.round(out[16, 15], 3)} "
          f"flat blue={np.round(out[16, 28], 3)}")


if __name__ == "__main__":
    main()
