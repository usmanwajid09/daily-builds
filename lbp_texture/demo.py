"""Demo: classify noisy synthetic textures by LBP histogram.

Runnable from any directory:
    python lbp_texture/demo.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lbp_texture import classify_texture, make_texture

KINDS = ["stripes_h", "stripes_v", "checker", "dots", "noise"]


def main():
    references = [make_texture(kind, size=64, seed=1) for kind in KINDS]
    correct = total = 0
    for kind in KINDS:
        for seed in (2, 3, 4):
            query = make_texture(kind, size=64, seed=seed)
            predicted = classify_texture(query, references, KINDS)
            correct += predicted == kind
            total += 1
    print(f"Texture classes: {KINDS}")
    print(f"Classification accuracy: {correct}/{total} = {correct / total:.1%}")


if __name__ == "__main__":
    main()
