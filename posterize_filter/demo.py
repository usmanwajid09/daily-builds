"""Demo: posterize_filter levels sweep on a synthetic image."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from posterize_filter.posterize_filter import (
    apply_posterize,
    make_test_image,
    posterize_curve,
    unique_colour_count,
)


def main():
    ramp = np.linspace(0.0, 1.0, 9)
    print("curve at levels=4:")
    print("  in : " + " ".join(f"{v:.3f}" for v in ramp))
    print("  out: " + " ".join(f"{v:.3f}" for v in posterize_curve(ramp, 4)))

    image = make_test_image(64, 64)
    print(f"image: 64x64x3 gradients+disc, mean={image.mean():.4f}, "
          f"unique colours={unique_colour_count(image)}")
    for levels in (2, 3, 4, 8, 16):
        out = apply_posterize(image, levels=levels)
        mse = float(np.mean((out - image) ** 2))
        psnr = 10.0 * np.log10(1.0 / mse) if mse > 0 else float("inf")
        print(f"levels={levels:2d}  unique colours="
              f"{unique_colour_count(out):4d} (max {levels ** 3})  "
              f"mean {image.mean():.4f} -> {out.mean():.4f}  "
              f"PSNR={psnr:.2f} dB")


if __name__ == "__main__":
    main()
