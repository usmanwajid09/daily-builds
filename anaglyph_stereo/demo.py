"""Anaglyph from a synthetic stereo pair: a disc shifted between views."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anaglyph_stereo.anaglyph_stereo import METHODS, make_anaglyph


def scene(cx):
    img = np.tile(np.array([40, 60, 90], dtype=np.uint8), (60, 90, 1))
    yy, xx = np.mgrid[0:60, 0:90]
    img[(yy - 30) ** 2 + (xx - cx) ** 2 <= 144] = [230, 180, 60]
    img[45:55, 10:80] = [120, 200, 120]
    return img


def main():
    left, right = scene(42), scene(48)  # 6 px parallax on the disc
    for method in METHODS:
        out = make_anaglyph(left, right, method=method)
        print(f"{method:10s} shape={out.shape} mean RGB="
              f"{out.reshape(-1, 3).mean(axis=0).round(1).tolist()}")
    shifted = make_anaglyph(left, right, disparity=6)
    print("half-color with disparity=6: disc fringes aligned, "
          f"mean RGB={shifted.reshape(-1, 3).mean(axis=0).round(1).tolist()}")


if __name__ == "__main__":
    main()
