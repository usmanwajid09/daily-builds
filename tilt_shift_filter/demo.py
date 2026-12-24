"""Demo: tilt-shift a synthetic "city" of sharp blocks and measure blur."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from tilt_shift_filter.tilt_shift_filter import blur_mask, tilt_shift


def main():
    rng = np.random.default_rng(7)
    # Checkerboard-ish city blocks: maximum sharpness everywhere.
    yy, xx = np.mgrid[0:120, 0:160]
    city = (((yy // 6) + (xx // 6)) % 2).astype(float)
    image = np.stack([city, 1.0 - city, rng.random(city.shape)], axis=-1)

    out = tilt_shift(image, focus_center=0.5, focus_width=0.2,
                     feather=0.3, max_sigma=5.0, saturation=1.3)
    mask = blur_mask(image.shape[0], 0.5, 0.2, 0.3)

    def sharpness(img, row):
        return float(np.abs(np.diff(img[row], axis=0)).mean())

    for label, row in (("top (far)", 2), ("focus band", 60),
                       ("bottom (far)", 117)):
        print(f"{label:14s} row {row:3d}: blur mask {mask[row]:.2f}, "
              f"edge strength {sharpness(image, row):.3f} -> "
              f"{sharpness(out, row):.3f}")
    sharp_only = tilt_shift(image, focus_center=0.5, focus_width=0.2,
                            feather=0.3, max_sigma=5.0)
    print(f"focus band pixel-identical (before saturation boost): "
          f"{np.array_equal(sharp_only[55:66], image[55:66])}")
    print(f"output shape {out.shape}, range [{out.min():.3f}, {out.max():.3f}]")


if __name__ == "__main__":
    main()
