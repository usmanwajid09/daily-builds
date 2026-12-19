"""Demo: pixelate_filter unique colours / PSNR vs block size."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pixelate_filter.pixelate_filter import (
    apply_pixelate,
    count_unique_colors,
    make_test_image,
)


def _psnr(original, degraded):
    mse = float(((original - degraded) ** 2).mean())
    return float("inf") if mse == 0.0 else -10.0 * math.log10(mse)


def main():
    image = make_test_image(64, 64)
    print(f"image: 64x64x3 gradients+disc, mean={image.mean():.4f}, "
          f"unique colours={count_unique_colors(image)}")
    for block_size in (1, 4, 8, 16, 64):
        out = apply_pixelate(image, block_size=block_size)
        print(f"block_size={block_size:2d}  unique colours="
              f"{count_unique_colors(out):5d}  mean={out.mean():.4f}  "
              f"PSNR vs original={_psnr(image, out):.2f} dB")


if __name__ == "__main__":
    main()
