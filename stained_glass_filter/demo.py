"""Demo: stained_glass_filter cell-count sweep and lead lines."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from stained_glass_filter.stained_glass_filter import (
    apply_stained_glass,
    lead_mask,
    make_test_image,
    unique_colour_count,
    voronoi_labels,
)


def main():
    image = make_test_image(128, 128)
    print(f"image: 128x128x3 gradients+disc, mean={image.mean():.4f} "
          f"std={image.std():.4f} unique colours={unique_colour_count(image)}")
    for n_cells in (20, 60, 150):
        out = apply_stained_glass(image, n_cells=n_cells, seed=0)
        labels = voronoi_labels((128, 128), n_cells=n_cells, seed=0)
        lead_share = lead_mask(labels).mean()
        psnr = 10 * np.log10(1.0 / np.mean((out - image) ** 2))
        print(f"n_cells={n_cells:3d}  mean={out.mean():.4f}  "
              f"unique colours={unique_colour_count(out)}  "
              f"lead share={lead_share:.4f}  PSNR={psnr:.2f} dB")
    one = apply_stained_glass(image, n_cells=1)
    print(f"n_cells=  1  mean={one.mean():.4f} "
          f"unique colours={unique_colour_count(one)} (whole-image mean)")
    same = np.array_equal(apply_stained_glass(image, seed=7),
                          apply_stained_glass(image, seed=7))
    print(f"deterministic for fixed seed: {same}")


if __name__ == "__main__":
    main()
