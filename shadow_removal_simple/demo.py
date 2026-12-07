"""Demo: detect and remove a synthetic shadow, scored against ground truth.

Runnable from any directory:
    python shadow_removal_simple/demo.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shadow_removal_simple import (
    detect_shadow,
    evaluate_shadow,
    make_synthetic_scene,
    remove_shadow,
)


def main():
    shadowed, true_mask, original = make_synthetic_scene(size=128)
    mask = detect_shadow(shadowed)
    corrected = remove_shadow(shadowed, mask)
    scores = evaluate_shadow(mask, true_mask, corrected, original, shadowed)
    print(f"Scene shape: {shadowed.shape}, shadow covers {true_mask.mean():.1%} of pixels")
    print(f"Detection IoU: {scores['iou']:.3f}")
    print(f"MAE vs original: {scores['mae_before']:.2f} -> {scores['mae_after']:.2f} (per channel, 0-255)")


if __name__ == "__main__":
    main()
