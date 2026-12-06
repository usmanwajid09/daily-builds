"""Demo: SMO-trained SVM on blobs (linear kernel) and circles (RBF kernel)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from svm_smo.svm import SMOSVM


def make_blobs(seed: int = 42):
    rng = np.random.default_rng(seed)
    n = 100
    class0 = rng.normal(loc=[0.0, 0.0], scale=1.0, size=(n, 2))
    class1 = rng.normal(loc=[4.0, 3.0], scale=1.0, size=(n, 2))
    x = np.vstack([class0, class1])
    y = np.array([0] * n + [1] * n)
    perm = rng.permutation(len(y))
    return x[perm], y[perm]


def make_circles(seed: int = 7, n_per_class: int = 100):
    rng = np.random.default_rng(seed)
    angles_in = rng.uniform(0, 2 * np.pi, n_per_class)
    r_in = rng.normal(loc=1.0, scale=0.15, size=n_per_class)
    inner = np.column_stack([r_in * np.cos(angles_in),
                             r_in * np.sin(angles_in)])
    angles_out = rng.uniform(0, 2 * np.pi, n_per_class)
    r_out = rng.normal(loc=3.0, scale=0.3, size=n_per_class)
    outer = np.column_stack([r_out * np.cos(angles_out),
                             r_out * np.sin(angles_out)])
    x = np.vstack([inner, outer])
    y = np.array([0] * n_per_class + [1] * n_per_class)
    perm = rng.permutation(len(y))
    return x[perm], y[perm]


def main():
    # (a) Two Gaussian blobs, linear kernel.
    x, y = make_blobs()
    split = int(0.8 * len(y))
    x_train, y_train = x[:split], y[:split]
    x_test, y_test = x[split:], y[split:]
    linear = SMOSVM(kernel="linear", C=1.0).fit(x_train, y_train)
    print("Blobs (linear kernel):")
    print(f"  Train accuracy: {linear.score(x_train, y_train):.3f}")
    print(f"  Test accuracy:  {linear.score(x_test, y_test):.3f}")
    print(f"  Support vectors: {linear.n_support_}")

    # (b) Concentric circles, RBF kernel.
    x, y = make_circles()
    split = int(0.8 * len(y))
    x_train, y_train = x[:split], y[:split]
    x_test, y_test = x[split:], y[split:]
    rbf = SMOSVM(kernel="rbf", C=1.0).fit(x_train, y_train)
    print("Circles (RBF kernel):")
    print(f"  Train accuracy: {rbf.score(x_train, y_train):.3f}")
    print(f"  Test accuracy:  {rbf.score(x_test, y_test):.3f}")
    print(f"  Support vectors: {rbf.n_support_}")


if __name__ == "__main__":
    main()
