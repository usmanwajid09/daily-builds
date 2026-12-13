"""Demo: RBF kernel ridge separates concentric rings; linear cannot."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from kernel_ridge_classifier.kernel_ridge_classifier import KernelRidgeClassifier


def make_rings(n, seed):
    rng = np.random.default_rng(seed)
    half = n // 2
    ang = rng.uniform(0, 2 * np.pi, n)
    rad = np.concatenate([rng.normal(1.0, 0.15, half), rng.normal(2.5, 0.15, n - half)])
    X = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
    y = np.concatenate([np.zeros(half, dtype=int), np.ones(n - half, dtype=int)])
    return X, y


def main():
    X_train, y_train = make_rings(300, seed=42)
    X_test, y_test = make_rings(300, seed=7)
    for kernel in ("rbf", "linear"):
        clf = KernelRidgeClassifier(alpha=0.1, kernel=kernel).fit(X_train, y_train)
        print(f"{kernel:6s} kernel: train acc={clf.score(X_train, y_train):.3f} "
              f"test acc={clf.score(X_test, y_test):.3f}")
    clf = KernelRidgeClassifier(alpha=0.1).fit(X_train, y_train)
    print("scores for first 3 test points:\n", np.round(clf.predict_scores(X_test[:3]), 3))
    print("predicted:", clf.predict(X_test[:3]), "true:", y_test[:3])


if __name__ == "__main__":
    main()
