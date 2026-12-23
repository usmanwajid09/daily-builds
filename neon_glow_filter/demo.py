"""Demo: neon_glow_filter colours, sigma and dimming sweep."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from neon_glow_filter.neon_glow_filter import (
    apply_neon_glow,
    edge_magnitude,
    make_test_image,
)


def main():
    image = make_test_image(64, 64)
    edges = edge_magnitude(image)
    print(f"image: 64x64x3 gradients+dark disc, edge mean={edges.mean():.4f} "
          f"max={edges.max():.4f}")
    for colour in ("cyan", "magenta", "lime"):
        out = apply_neon_glow(image, colour=colour, sigma=2.0)
        print(f"colour={colour:8s} out mean RGB={out.mean(axis=(0, 1)).round(4)} "
              f"max={out.max():.4f}")
    for sigma in (0.8, 2.0, 4.0):
        out = apply_neon_glow(image, colour="pink", sigma=sigma)
        print(f"sigma={sigma:.1f}  glow spread: out std={out.std():.4f} "
              f"mean={out.mean():.4f}")
    flat = apply_neon_glow(np.full((32, 32), 0.8), background_dim=0.35)
    print(f"flat gray 0.8, no edges: out={flat[0, 0]} (dimmed only, no glow)")


if __name__ == "__main__":
    main()
