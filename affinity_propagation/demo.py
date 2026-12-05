"""Demo: affinity propagation on three synthetic 2D blobs.

The number of clusters is discovered, not specified: points exchange
responsibility/availability messages until exemplars emerge.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from affinity_propagation.model import AffinityPropagation


def make_blobs(seed=42):
    rng = np.random.default_rng(seed)
    n = 40
    blobs = [rng.normal(loc=c, scale=0.6, size=(n, 2))
             for c in ([0.0, 0.0], [5.0, 1.0], [2.0, 5.0])]
    X = np.vstack(blobs)
    y = np.array([0] * n + [1] * n + [2] * n)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def main():
    X, y = make_blobs()
    model = AffinityPropagation(damping=0.5, random_state=0).fit(X)
    n_clusters = len(model.cluster_centers_indices_)
    labels = model.labels_
    from itertools import permutations
    best = 0.0
    if n_clusters == 3:
        best = max(np.mean([p[l] for l in labels] == y)
                   for p in permutations(range(3)))
    print(f"Samples: {len(y)}, iterations: {model.n_iter_}")
    print(f"Clusters discovered: {n_clusters} (exemplars at indices "
          f"{model.cluster_centers_indices_.tolist()})")
    print(f"Cluster sizes: {np.bincount(labels).tolist()}")
    print(f"Best-permutation label accuracy: {best:.3f}")


if __name__ == "__main__":
    main()
