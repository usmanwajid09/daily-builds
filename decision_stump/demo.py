"""Demo: decision stump on a 1D-threshold problem.

Generates points where the label is 1 when ``x0 > 0.5`` (with a
little label noise) and ``x1`` is pure noise. A good stump should
ignore the noise feature, split ``x0`` near 0.5, and score well on
held-out data. Fits once with Gini impurity and once with entropy
and prints the chosen split and train/test accuracy for each.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from decision_stump import DecisionStump


def make_data(seed=42, n_train=400, n_test=200, noise=0.05):
    """Return (X_train, y_train, X_test, y_test).

    ``x0`` carries the signal (label 1 above 0.5), ``x1`` is noise.
    A fraction ``noise`` of the labels are flipped at random.
    """
    rng = np.random.default_rng(seed)
    x_train = rng.uniform(0, 1, size=(n_train, 2))
    y_train = (x_train[:, 0] > 0.5).astype(int)
    flip = rng.random(n_train) < noise
    y_train[flip] = 1 - y_train[flip]

    x_test = rng.uniform(0, 1, size=(n_test, 2))
    y_test = (x_test[:, 0] > 0.5).astype(int)
    return x_train, y_train, x_test, y_test


def main():
    x_train, y_train, x_test, y_test = make_data()
    for criterion in ("gini", "entropy"):
        stump = DecisionStump(criterion=criterion).fit(x_train, y_train)
        print(f"criterion: {criterion}")
        print(f"  chosen feature: {stump.feature_index_}")
        print(f"  threshold: {stump.threshold_:.4f}")
        print(f"  left class: {stump.left_class_}, "
              f"right class: {stump.right_class_}")
        print(f"  weighted impurity: {stump.impurity_:.4f}")
        print(f"  train accuracy: {stump.score(x_train, y_train):.4f}")
        print(f"  test accuracy: {stump.score(x_test, y_test):.4f}")


if __name__ == "__main__":
    main()
