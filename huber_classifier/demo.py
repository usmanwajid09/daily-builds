"""Huber classifier on two blobs with label-flip outliers."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from huber_classifier.huber_classifier import HuberClassifier


def main():
    rng = np.random.default_rng(42)
    X = np.vstack([rng.normal([0, 0], 1.0, (100, 2)), rng.normal([3.5, 3.0], 1.0, (100, 2))])
    y = np.array([0] * 100 + [1] * 100)
    y[:8] = 1  # outliers: modified Huber should not chase these hard
    perm = rng.permutation(len(y)); X, y = X[perm], y[perm]
    model = HuberClassifier(learning_rate=0.05, n_epochs=300).fit(X[:160], y[:160])
    print(f"Huber classifier test accuracy: {model.score(X[160:], y[160:]):.3f}")
    print(f"Loss first epoch: {model.loss_history_[0]:.4f}  last: {model.loss_history_[-1]:.4f}")
    print("First 5 predictions:", model.predict(X[160:165]).tolist(),
          "true:", y[160:165].tolist())


if __name__ == "__main__":
    main()
