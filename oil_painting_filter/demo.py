"""Demo: oil_painting_filter smoothing a noisy synthetic image."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from oil_painting_filter.oil_painting_filter import (
    apply_oil_painting,
    make_test_image,
    mean_gradient_magnitude,
)


def _unique_colours(image):
    pixels = np.rint(image * 255.0).astype(np.int64).reshape(-1, 3)
    return int(np.unique(pixels[:, 0] * 65536 + pixels[:, 1] * 256
                         + pixels[:, 2]).size)


def main():
    clean = make_test_image(64, 64)
    rng = np.random.default_rng(7)
    noisy = np.clip(clean + rng.normal(0.0, 0.08, clean.shape), 0.0, 1.0)
    print(f"image: 64x64x3 gradients+disc + Gaussian noise (sigma=0.08)")
    print(f"clean: unique colours={_unique_colours(clean)}, "
          f"mean gradient={mean_gradient_magnitude(clean):.4f}")
    print(f"noisy: unique colours={_unique_colours(noisy)}, "
          f"mean gradient={mean_gradient_magnitude(noisy):.4f}, "
          f"PSNR vs clean={10 * np.log10(1 / np.mean((noisy - clean) ** 2)):.2f} dB")
    for radius, levels in ((1, 10), (2, 10), (3, 8)):
        out = apply_oil_painting(noisy, radius=radius, levels=levels)
        mse = float(np.mean((out - clean) ** 2))
        print(f"radius={radius} levels={levels:2d}  unique colours="
              f"{_unique_colours(out):4d}  mean gradient="
              f"{mean_gradient_magnitude(out):.4f}  "
              f"mean {noisy.mean():.4f} -> {out.mean():.4f}  "
              f"PSNR vs clean={10 * np.log10(1 / mse):.2f} dB")


if __name__ == "__main__":
    main()
