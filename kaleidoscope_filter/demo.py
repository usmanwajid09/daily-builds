"""Demo: kaleidoscope symmetry checks on a synthetic pattern."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from kaleidoscope_filter.kaleidoscope_filter import (apply_kaleidoscope,
                                                     make_test_image)


def main():
    img = make_test_image(65)
    for segments in (4, 8, 12):
        out = apply_kaleidoscope(img, segments=segments)
        mirror_err = np.abs(out - np.flipud(out)).max()
        print(f"segments={segments:2}  shape={out.shape}  "
              f"range=[{out.min():.2f}, {out.max():.2f}]  "
              f"top/bottom mirror max diff={mirror_err:.4f}")
    gray = (np.arange(65 * 65, dtype=np.uint8).reshape(65, 65))
    out = apply_kaleidoscope(gray, segments=6)
    print(f"grayscale uint8 in -> shape={out.shape} dtype={out.dtype} "
          f"centre pixel {gray[32, 32]} -> {out[32, 32]}")


if __name__ == "__main__":
    main()
