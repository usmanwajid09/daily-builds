# Mixup Augmentation, from scratch

Mixup (Zhang et al., 2018) with numpy only: draw
`lam ~ Beta(alpha, alpha)`, train on `lam * x1 + (1 - lam) * x2` with
the label mixed identically. Includes pair mixing (scalar or one-hot
labels), whole-batch mixing against a shuffled copy (one lambda per
batch, as in the paper), and the mixup cross-entropy loss.

## Why

Mixup regularises by teaching the model to behave linearly between
training examples: smoother decision boundaries, better calibration,
and more robustness to label noise and adversarial examples, for almost
no implementation cost. Small alpha (0.1-0.4) keeps mixes close to one
example; alpha near 1 mixes more evenly. Everything is seedable, so
augmentation is reproducible run to run.

## Usage

```bash
python mixup_augment/demo.py
```

```python
import numpy as np
from mixup_augment.mixup_augment import mixup_batch, mixup_cross_entropy

images = np.random.default_rng(0).uniform(0, 1, (8, 32, 32, 3))
labels = np.arange(8) % 3
mixed, labels_a, labels_b, lam = mixup_batch(images, labels, alpha=0.2, seed=0)
# loss = mixup_cross_entropy(model(mixed), labels_a, labels_b, lam)
```

## Run tests

```bash
python -m pytest tests/test_mixup_augment.py -v
```
