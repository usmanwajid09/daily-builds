"""Demo: jarvis_judice_ninke_dither vs plain thresholding on a synthetic image."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jarvis_judice_ninke_dither.jarvis_judice_ninke_dither import (
    block_mean_mse,
    compare_jarvis_judice_ninke,
    make_test_image,
    mse,
    plain_threshold,
)


def _report(label, stats):
    print(f"{label:<36} mean={stats['output_mean']:.4f} "
          f"mse={stats['output_mse']:.4f} "
          f"block_mse={stats['output_block_mse']:.6f}")


def main():
    image = make_test_image(64, 64)
    print(f"image: 64x64 gradient+circle, mean={image.mean():.4f}")
    _report("jarvis_judice_ninke_dither", compare_jarvis_judice_ninke(image))
    _report("jarvis_judice_ninke_dither (serpentine)", compare_jarvis_judice_ninke(image, serpentine=True))
    base = plain_threshold(image)
    print(f"{'plain threshold (0.5)':<36} mean={base.mean():.4f} "
          f"mse={mse(image, base):.4f} "
          f"block_mse={block_mean_mse(image, base):.6f}")
    print("note: per-pixel MSE favours thresholding; block-mean MSE "
          "shows dithering preserves local tone far better.")


if __name__ == "__main__":
    main()
