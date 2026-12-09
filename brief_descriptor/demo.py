"""Demo: BRIEF descriptors match keypoints between an image and a shifted copy."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brief_descriptor.brief import compute_brief, match_descriptors

SHIFT = (3, 5)  # (drow, dcol) applied to make the second image
KEYPOINTS = [(30, 30), (30, 70), (70, 35), (70, 75), (50, 55)]


def make_test_images(height=110, width=120, seed=7):
    """Random smooth-ish texture and a copy shifted by SHIFT."""
    rng = np.random.default_rng(seed)
    base = rng.random((height + 20, width + 20))
    # Cheap smoothing so patches have stable structure.
    base = (base + np.roll(base, 1, 0) + np.roll(base, 1, 1)) / 3.0
    image1 = base[10:10 + height, 10:10 + width]
    image2 = base[10 - SHIFT[0]:10 - SHIFT[0] + height,
                  10 - SHIFT[1]:10 - SHIFT[1] + width]
    return image1, image2


def main():
    image1, image2 = make_test_images()
    keypoints1 = np.array(KEYPOINTS)
    keypoints2 = keypoints1 + np.array(SHIFT)
    desc1 = compute_brief(image1, keypoints1)
    desc2 = compute_brief(image2, keypoints2)
    matches = match_descriptors(desc1, desc2)
    print(f"images: {image1.shape[0]}x{image1.shape[1]}, shift={SHIFT}")
    print(f"descriptors: {desc1.shape[0]} x {desc1.shape[1]} bits")
    print(f"matches found: {len(matches)}")
    for i, j, distance in matches:
        print(f"  keypoint {i} {tuple(map(int, keypoints1[i]))} -> "
              f"keypoint {j} {tuple(map(int, keypoints2[j]))}, hamming={distance}")
    return matches


if __name__ == "__main__":
    main()
