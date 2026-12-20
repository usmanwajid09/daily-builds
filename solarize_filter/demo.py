"""Demo: solarize_filter tone curve and threshold sweep."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from solarize_filter.solarize_filter import (
    apply_solarize,
    inverted_fraction,
    make_test_image,
    solarize_curve,
)


def main():
    ramp = np.linspace(0.0, 1.0, 9)
    curve = solarize_curve(ramp, threshold=0.5)
    print("tone curve at threshold=0.5:")
    print("  in : " + " ".join(f"{v:.3f}" for v in ramp))
    print("  out: " + " ".join(f"{v:.3f}" for v in curve))

    image = make_test_image(64, 64)
    print(f"image: 64x64x3 gradients+disc, mean={image.mean():.4f}")
    for threshold in (0.0, 0.25, 0.5, 0.75, 1.0):
        out = apply_solarize(image, threshold=threshold)
        print(f"threshold={threshold:.2f}  inverted fraction="
              f"{inverted_fraction(image, threshold):.4f}  "
              f"mean {image.mean():.4f} -> {out.mean():.4f}  "
              f"range=[{out.min():.3f}, {out.max():.3f}]")


if __name__ == "__main__":
    main()
