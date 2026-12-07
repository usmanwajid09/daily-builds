"""Demo: averaged perceptron on three linearly separable blobs.

Prints train/test accuracy, the number of mistake updates, and the
minimum/mean training margin of the averaged weights.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from averaged_perceptron import AveragedPerceptron


def make_data(seed=42, n_per_class=200):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [4.0, 1.0], [1.0, 4.0]])
    X = np.vstack([rng.normal(c, 0.6, size=(n_per_class, 2))
                   for c in centers])
    y = np.repeat(np.arange(3), n_per_class)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def main():
    X, y = make_data()
    X_train, y_train, X_test, y_test = X[:450], y[:450], X[450:], y[450:]
    clf = AveragedPerceptron(max_iter=30, random_state=0).fit(X_train, y_train)
    margins = clf.margins(X_train, y_train)
    print(f"mistake updates: {clf.n_updates_} over {clf.n_iter_} epochs")
    print(f"train accuracy: {clf.score(X_train, y_train):.4f}")
    print(f"test accuracy: {clf.score(X_test, y_test):.4f}")
    print(f"train margin: min {margins.min():.4f}, mean {margins.mean():.4f}")


if __name__ == "__main__":
    main()
