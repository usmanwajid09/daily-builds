"""SGD modified-Huber classifier on synthetic blobs (with outliers)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sgd_classifier_huber.sgd_classifier_huber import SGDClassifierHuber

def main():
    rng = np.random.default_rng(42)
    centers = np.array([[0.0, 0.0], [3.0, 3.0], [0.0, 3.0]])
    y = rng.integers(0, 3, 900)
    X = centers[y] + rng.normal(0, 1.0, (900, 2))
    X[:15] += rng.normal(0, 8.0, (15, 2))  # outliers: linear tail copes
    model = SGDClassifierHuber(alpha=1e-4, max_iter=60).fit(X[:600], y[:600])
    print(f"SGDHuber test accuracy: {model.score(X[600:], y[600:]):.3f}  "
          f"train accuracy: {model.score(X[:600], y[:600]):.3f}")
    print(f"loss first epoch {model.loss_history_[0]:.4f} -> "
          f"last epoch {model.loss_history_[-1]:.4f}")

if __name__ == "__main__":
    main()
