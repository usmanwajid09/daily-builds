"""Demo: mixup on tabular data and cutmix on tiny images."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from mixup_augmentation.mixup_augmentation import cutmix, mixup


def main():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 4)).round(2)
    y = np.array([0, 1, 2, 1, 0, 2, 1, 0])
    X_mixed, y_soft, lam, perm = mixup(X, y, alpha=0.4, seed=42)
    print(f"mixup: lam={lam:.3f}, perm={perm.tolist()}")
    print(f"  row 0: {X[0]} (class {y[0]}) mixed with row {perm[0]} "
          f"(class {y[perm[0]]})")
    print(f"  -> X {X_mixed[0].round(3)}, soft label {y_soft[0].round(3)} "
          f"(sums to {y_soft[0].sum():.3f})")

    images = np.zeros((4, 8, 8))
    images[0, :4, :] = 1.0   # top half white
    images[1, :, :4] = 0.5   # left half grey
    images[2] = 0.25
    images[3, 4:, :] = 0.75
    labels = np.array([0, 1, 2, 3])
    mixed, soft, kept, perm, bbox = cutmix(images, labels, alpha=1.0, seed=1)
    print(f"\ncutmix: patch rows {bbox[0]}:{bbox[1]}, cols {bbox[2]}:{bbox[3]}, "
          f"kept fraction lam={kept:.3f}, perm={perm.tolist()}")
    print(f"  image 0 mean {images[0].mean():.3f} -> {mixed[0].mean():.3f}, "
          f"soft label {soft[0].round(3)}")


if __name__ == "__main__":
    main()
