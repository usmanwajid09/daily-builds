# mixup_augmentation

Mixup and CutMix data augmentation in numpy. Mixup trains on convex
combinations of example pairs (`lam ~ Beta(alpha, alpha)`, folded to
`[0.5, 1]`) with soft mixed labels; CutMix pastes a rectangular patch
from a partner image and mixes labels by the kept-pixel fraction.
Works on tabular `(N, D)` and image `(N, H, W[, C])` batches, takes a
`seed` for reproducibility, and never mutates its inputs.

## Usage

```python
import numpy as np
from mixup_augmentation.mixup_augmentation import mixup, cutmix, one_hot

X = np.random.default_rng(0).normal(size=(8, 4))
y = np.array([0, 1, 2, 1, 0, 2, 1, 0])
X_mixed, y_soft, lam, perm = mixup(X, y, alpha=0.4, seed=42)
# y_soft rows sum to 1 -> train with soft-label cross-entropy

images = np.zeros((4, 8, 8))
mixed, soft, kept, perm, bbox = cutmix(images, [0, 1, 2, 3], seed=7)
# bbox = (r0, r1, c0, c1); kept is the label weight of the original
```

`y` may also be an `(N, C)` soft-label matrix. Bad alpha, shapes,
non-finite values, negative labels, or soft rows not summing to 1
raise `ValueError`.

## Demo

```bash
python mixup_augmentation/demo.py
```

## Tests

```bash
python -m pytest tests/test_mixup_augmentation.py -q
```
