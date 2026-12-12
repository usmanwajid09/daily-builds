"""Simplified KAZE on a synthetic image with blobs and a square."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kaze_features.kaze_features import SimplifiedKAZE


def main():
    img = np.full((80, 80), 30.0)
    yy, xx = np.mgrid[0:80, 0:80]
    for cy, cx, r, v in [(20, 20, 6, 220), (55, 60, 8, 200), (60, 18, 4, 255)]:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2] = v
    img[10:30, 55:75] = 180.0
    result = SimplifiedKAZE(max_keypoints=50).detect_and_compute(img)
    print(f"keypoints found: {len(result['coords'])}")
    print("strongest 5 (y, x, scale, response):")
    for (y, x), s, r in zip(result["coords"][:5], result["scales"][:5],
                            result["responses"][:5]):
        print(f"  ({y}, {x}) scale={s} response={r:.0f}")
    print("descriptor shape:", result["descriptors"].shape,
          "norm of first:", round(float(np.linalg.norm(
              result["descriptors"][0])), 3) if len(result["coords"]) else "-")


if __name__ == "__main__":
    main()
