"""Builds a synthetic categorical dataset, fits CategoricalNB, reports accuracy."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from categorical_nb.model import CategoricalNB

# Features: colour (0=red, 1=green, 2=blue), size (0=small, 1=large),
# shape (0=round, 1=square). Class 1 items are usually large and either
# red or blue; class 0 items are usually small and green.


def make_data(seed: int = 42):
    rng = np.random.default_rng(seed)
    n = 200
    y = rng.integers(0, 2, size=n)
    colour = np.where(
        y == 1,
        rng.choice([0, 2], size=n, p=[0.6, 0.4]),
        rng.choice([1, 0, 2], size=n, p=[0.7, 0.15, 0.15]),
    )
    size = np.where(
        y == 1,
        rng.choice([1, 0], size=n, p=[0.85, 0.15]),
        rng.choice([0, 1], size=n, p=[0.85, 0.15]),
    )
    shape = np.where(
        y == 1,
        rng.choice([1, 0], size=n, p=[0.6, 0.4]),
        rng.choice([0, 1], size=n, p=[0.6, 0.4]),
    )
    x = np.column_stack([colour, size, shape]).astype(int)
    perm = rng.permutation(n)
    return x[perm], y[perm]


def main():
    x, y = make_data()
    split = int(0.8 * len(y))
    x_train, y_train = x[:split], y[:split]
    x_test, y_test = x[split:], y[split:]

    model = CategoricalNB(alpha=1.0).fit(x_train, y_train)
    preds = model.predict(x_test)
    proba = model.predict_proba(x_test)
    accuracy = model.score(x_test, y_test)

    print("Categorical Naive Bayes (Laplace smoothing, alpha=1.0)")
    print(f"Train samples: {len(y_train)}, test samples: {len(y_test)}")
    print(f"Classes: {[int(c) for c in model.classes_]}")
    print(f"Test accuracy: {accuracy:.3f}")
    print(f"Mean predicted probability of the true class: "
          f"{float(np.mean(proba[np.arange(len(y_test)), y_test])):.3f}")
    print("First 5 test predictions:", preds[:5].tolist())
    print("First 5 true labels:     ", y_test[:5].tolist())
    print("First prediction probabilities:", np.round(proba[0], 3).tolist())


if __name__ == "__main__":
    main()
