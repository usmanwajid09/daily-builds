"""Demo: SUSAN corner detection on a synthetic image.

Builds a black image with two white squares (8 true corners), adds a
little noise, then runs the detector and compares against a uniform,
corner-free image.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from susan_corner_detector.susan import detect_corners, usan_area

SQUARE_CORNERS = [
    (20, 20), (20, 49), (49, 20), (49, 49),
    (60, 60), (60, 84), (84, 60), (84, 84),
]


def make_test_image():
    """100x100 image: two white squares on black, noise std 3."""
    rng = np.random.default_rng(42)
    img = np.zeros((100, 100), dtype=np.float64)
    img[20:50, 20:50] = 255.0  # white square
    img[60:85, 60:85] = 255.0  # second white square
    img += rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255)


def near(corner, truth, tol=3):
    return any(abs(corner[0] - r) <= tol and abs(corner[1] - c) <= tol
               for r, c in truth)


def main():
    img = make_test_image()
    usan, response = usan_area(img)
    print(f"USAN at square corner (20, 20): {usan[20, 20]} / 37")
    print(f"USAN at square edge centre (20, 35): {usan[20, 35]} / 37")
    print(f"USAN in flat white region (35, 35): {usan[35, 35]} / 37")
    print(f"USAN in flat black region (5, 5): {usan[5, 5]} / 37")
    print(f"max corner response: {response.max():.1f}")
    corners = detect_corners(img)
    found = [c for c in corners if near(c, SQUARE_CORNERS)]
    print(f"detected corners: {len(corners)}")
    for r, c, score in corners:
        print(f"  corner at (row={r}, col={c}) response={score:.1f}")
    print(f"square corners found (within 3 px): {len(found)} / 8")
    uniform = np.full((50, 60), 128.0)
    print(f"corners on uniform image: {len(detect_corners(uniform))}")


if __name__ == "__main__":
    main()
