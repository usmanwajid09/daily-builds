"""Self-training with only 10 labelled points out of 200."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from self_training_classifier.self_training import SelfTrainingClassifier


def main():
    rng = np.random.default_rng(42)
    X = np.vstack([rng.normal([0, 0], 1.0, (100, 2)), rng.normal([3.5, 3.0], 1.0, (100, 2))])
    y_true = np.array([0] * 100 + [1] * 100)
    perm = rng.permutation(len(y_true)); X, y_true = X[perm], y_true[perm]
    y = np.full(len(y_true), -1)
    labelled = np.concatenate([np.flatnonzero(y_true == 0)[:5],
                               np.flatnonzero(y_true == 1)[:5]])
    y[labelled] = y_true[labelled]
    model = SelfTrainingClassifier(base="centroid", threshold=0.85).fit(X, y)
    print(f"Self-training accuracy (10 labelled / 200): {model.score(X, y_true):.3f}")
    print(f"Pseudo-labelled: {model.n_pseudo_labelled_} in {model.n_iter_} rounds "
          f"{model.pseudo_label_counts_}")


if __name__ == "__main__":
    main()
