"""Focal-loss classifier on an imbalanced problem (90% / 10%)."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focal_loss_classifier.focal_loss import FocalLossClassifier


def main():
    rng = np.random.default_rng(42)
    X = np.vstack([rng.normal([0, 0], 1.0, (270, 2)), rng.normal([2.5, 2.5], 1.0, (30, 2))])
    y = np.array([0] * 270 + [1] * 30)
    perm = rng.permutation(len(y)); X, y = X[perm], y[perm]
    model = FocalLossClassifier(gamma=2.0, alpha=0.75, n_epochs=500).fit(X[:240], y[:240])
    pred = model.predict(X[240:])
    minority_recall = float(np.mean(pred[y[240:] == 1] == 1)) if (y[240:] == 1).any() else 0.0
    print(f"Focal loss test accuracy: {model.score(X[240:], y[240:]):.3f}")
    print(f"Minority-class recall: {minority_recall:.3f}")
    print(f"Loss first epoch: {model.loss_history_[0]:.4f}  last: {model.loss_history_[-1]:.4f}")


if __name__ == "__main__":
    main()
