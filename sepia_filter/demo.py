"""Demo: sepia_filter channel means at several strengths."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sepia_filter.sepia_filter import (
    apply_sepia,
    channel_means,
    make_test_image,
)


def _fmt(means):
    return " ".join(f"{m:.4f}" for m in means)


def main():
    image = make_test_image(64, 64)
    print(f"image: 64x64x3 gradients+disc, channel means R G B = "
          f"{_fmt(channel_means(image))}")
    for strength in (0.0, 0.5, 1.0):
        out = apply_sepia(image, strength=strength)
        means = channel_means(out)
        print(f"strength={strength:.1f}  channel means R G B = {_fmt(means)}"
              f"  warmth R-B = {means[0] - means[2]:+.4f}")
    gray = apply_sepia(image.mean(axis=2, keepdims=True).repeat(3, axis=2))
    means = channel_means(gray)
    print(f"gray input -> sepia means R G B = {_fmt(means)} "
          f"(R > G > B: the warm tint)")


if __name__ == "__main__":
    main()
