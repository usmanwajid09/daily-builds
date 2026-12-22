"""Demo: pointillism_filter dot sampling and paper coverage."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from pointillism_filter.pointillism_filter import (
    apply_pointillism,
    make_test_image,
    paper_coverage,
    sample_dots,
)


def main():
    image = make_test_image(64, 64)
    print(f"image: 64x64x3 gradients+dark disc, mean={image.mean():.4f}")
    centers, colours, radii = sample_dots(image, dot_spacing=6)
    print(f"dot_spacing=6: {len(centers)} dots, radius "
          f"{radii.min():.2f}-{radii.max():.2f}px, "
          f"mean dot colour={np.round(colours.mean(axis=0), 3)}")
    for dot_spacing in (4, 6, 10):
        out = apply_pointillism(image, dot_spacing=dot_spacing)
        print(f"dot_spacing={dot_spacing:2d}  out mean={out.mean():.4f}  "
              f"paper showing={paper_coverage(out):.4f}")
    solid = np.tile(np.array([0.8, 0.2, 0.2]), (48, 48, 1))
    out = apply_pointillism(solid, dot_spacing=8, jitter=0.0)
    print(f"solid red, no jitter: centre pixel={np.round(out[4, 4], 2)} "
          f"corner (paper)={np.round(out[0, 0], 2)} "
          f"paper showing={paper_coverage(out):.4f}")


if __name__ == "__main__":
    main()
