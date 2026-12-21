"""Demo: watercolor_filter palette reduction and parameter sweep."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from watercolor_filter.watercolor_filter import (
    apply_watercolor,
    make_test_image,
    unique_colour_count,
)


def main():
    image = make_test_image(64, 64)
    print(f"image: 64x64x3 gradients+disc, mean={image.mean():.4f} "
          f"std={image.std():.4f} unique colours={unique_colour_count(image)}")
    for levels in (4, 7, 12):
        out = apply_watercolor(image, levels=levels)
        psnr = 10 * np.log10(1.0 / np.mean((out - image) ** 2))
        print(f"levels={levels:2d}  mean={out.mean():.4f}  std={out.std():.4f}  "
              f"unique colours={unique_colour_count(out)}  PSNR={psnr:.2f} dB")
    flat = apply_watercolor(np.full((32, 32, 3), 0.5))
    print(f"flat grey 0.5 -> mean={flat.mean():.4f} std={flat.std():.4f} "
          f"unique colours={unique_colour_count(flat)}")
    plain = apply_watercolor(image, edge_strength=0.0, texture=0.0)
    print(f"no edge darkening/texture: unique colours="
          f"{unique_colour_count(plain)} mean={plain.mean():.4f}")


if __name__ == "__main__":
    main()
