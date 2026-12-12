"""Nearest centroid (euclidean/manhattan, shrinkage) on synthetic blobs."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nearest_centroid_classifier.nearest_centroid_classifier import (
    NearestCentroidClassifier)

def main():
    rng = np.random.default_rng(42)
    centers = np.array([[0.0, 0.0, 0.0], [3.0, 3.0, 0.0], [0.0, 3.0, 3.0]])
    y = rng.integers(0, 3, 900)
    X = centers[y] + rng.normal(0, 1.0, (900, 3))
    for name, model in [
            ("euclidean", NearestCentroidClassifier()),
            ("manhattan", NearestCentroidClassifier(metric="manhattan")),
            ("euclidean+shrink0.5",
             NearestCentroidClassifier(shrink_threshold=0.5))]:
        model.fit(X[:600], y[:600])
        print(f"{name}: test accuracy {model.score(X[600:], y[600:]):.3f}")
    print("centroids:\n", np.round(model.centroids_, 2))

if __name__ == "__main__":
    main()
