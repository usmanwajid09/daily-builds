"""Soft voting: equal weights vs validation-searched weights."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from soft_voting_weights.soft_voting_weights import SoftVotingWeights

def main():
    rng = np.random.default_rng(42)
    centers = np.array([[0.0, 0.0], [3.0, 3.0], [0.0, 3.0]])
    y = rng.integers(0, 3, 1200)
    X = centers[y] + rng.normal(0, 1.0, (1200, 2))
    equal = SoftVotingWeights().fit(X[:600], y[:600])
    searched = SoftVotingWeights().fit(
        X[:600], y[:600], X_val=X[600:900], y_val=y[600:900],
        search_weights=True)
    print(f"equal weights    test accuracy: {equal.score(X[900:], y[900:]):.3f}")
    print(f"searched weights {np.round(searched.weights_, 2).tolist()} "
          f"(centroid, gaussian_nb, knn) "
          f"test accuracy: {searched.score(X[900:], y[900:]):.3f}")

if __name__ == "__main__":
    main()
