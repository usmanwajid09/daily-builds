"""Demo: Sauvola thresholding on a synthetic document.

Builds a fake document page: white paper with dark "text" bars, under a
left-to-right illumination gradient (bright on the left, dim on the
right).  Sauvola binarization is scored against the known ground-truth
ink mask and compared with a single global threshold.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from sauvola_threshold.sauvola import binarize, sauvola_threshold


def make_document():
    """120x160 page: gradient illumination + dark text bars.

    Returns (image, ground_truth_ink_mask).
    """
    rows, cols = 120, 160
    gradient = np.linspace(255, 90, cols)[None, :].repeat(rows, axis=0)
    img = gradient.copy()
    truth = np.zeros((rows, cols), dtype=bool)
    rng = np.random.default_rng(7)
    for line in range(6):
        r = 12 + line * 18
        c = 15
        while c < 135:
            width = int(rng.integers(8, 26))
            img[r : r + 6, c : c + width] = 30.0
            truth[r : r + 6, c : c + width] = True
            c += width + int(rng.integers(4, 10))
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255), truth


def accuracy(binary, truth):
    return float(np.mean(binary == truth))


def main():
    img, truth = make_document()
    binary, threshold = sauvola_threshold(img, window_size=21, k=0.5)
    print(f"Sauvola accuracy vs ground truth: {accuracy(binary, truth):.4f}")
    print(f"ink pixels found: {int(binary.sum())} (true: {int(truth.sum())})")
    print(f"threshold range: {threshold.min():.1f} .. {threshold.max():.1f}")
    print(f"threshold at dark end (row 60, col 150): {threshold[60, 150]:.1f}")
    print(f"threshold at bright end (row 60, col 5): {threshold[60, 5]:.1f}")
    global_binary = img < 128.0
    print(f"global threshold (128) accuracy: {accuracy(global_binary, truth):.4f}")
    uniform = np.full((40, 40), 200.0)
    print(f"ink pixels on blank page: {int(binarize(uniform).sum())}")


if __name__ == "__main__":
    main()
