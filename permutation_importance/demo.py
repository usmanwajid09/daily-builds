"""Demo: permutation importance finds the one real feature among noise.

Only feature 0 drives the label (y = 1 if x0 + noise > 0); features 1-4
are pure noise. A tiny nearest-centroid classifier (defined here, ~15
lines) is fitted, then permutation importance is run with 10 repeats.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from permutation_importance import permutation_importance, rank_features


class NearestCentroidClassifier:
    """Classify by the nearest class centroid (Euclidean distance)."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.centroids_ = np.stack(
            [X[y == c].mean(axis=0) for c in self.classes_]
        )
        return self

    def predict(self, X):
        dists = np.linalg.norm(
            np.asarray(X)[:, None, :] - self.centroids_[None, :, :], axis=2
        )
        return self.classes_[np.argmin(dists, axis=1)]


def make_data(seed: int = 42, n: int = 400):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, size=(n, 5))
    y = (X[:, 0] + 0.5 * rng.normal(0, 1, size=n) > 0).astype(int)
    return X, y


def main():
    X, y = make_data()
    model = NearestCentroidClassifier().fit(X, y)
    result = permutation_importance(
        model, X, y, n_repeats=10, random_state=0,
        feature_names=[f"x{i}" for i in range(X.shape[1])],
    )
    print(f"Samples: {X.shape[0]}, features: {X.shape[1]}")
    print(f"Baseline accuracy: {result.baseline_score:.4f}")
    for name, mean, std in zip(
        result.feature_names, result.importances_mean, result.importances_std
    ):
        print(f"Feature {name}: importance {mean:.4f} +/- {std:.4f}")
    ranked = rank_features(result)
    print(f"Features ranked by importance: {ranked}")
    print(f"Most important feature: {result.feature_names[ranked[0]]}")


if __name__ == "__main__":
    main()
