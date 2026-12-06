"""Demo: detect landmarks on a synthetic face and report the error
against the known ground-truth positions.

Runnable standalone from any working directory:

    python face_landmarks_simple/demo.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from face_landmarks_simple import detect_landmarks, make_synthetic_face


def _err(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def main():
    image, truth = make_synthetic_face(height=120, width=100, seed=0)
    result = detect_landmarks(image)

    print(f"Image size: {image.shape[1]}x{image.shape[0]} (WxH)")
    print(f"Face bbox (r0, c0, r1, c1): {result['face_bbox']}")
    print("Landmarks (row, col) and error vs ground truth (pixels):")
    total = 0.0
    for name in ("left_eye", "right_eye", "nose_tip",
                 "mouth_left", "mouth_right", "mouth_center"):
        detected = result[name]
        error = _err(detected, truth[name])
        total += error
        print(f"  {name:12s} detected=({detected[0]:6.2f}, {detected[1]:6.2f})"
              f"  truth=({truth[name][0]:6.2f}, {truth[name][1]:6.2f})"
              f"  error={error:5.2f} px")
    print(f"Mean landmark error: {total / 6:.2f} px")


if __name__ == "__main__":
    main()
