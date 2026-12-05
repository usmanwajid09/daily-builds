"""Demo: fuzzy c-means on three synthetic 2D blobs.

Shows soft memberships (a borderline point belongs partly to two
clusters), the defuzzified labels, accuracy, and the partition
coefficient (crispness of the clustering).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fuzzy_cmeans.model import FuzzyCMeans


def make_blobs(seed=42):
    rng = np.random.default_rng(seed)
    n = 50
    blobs = [rng.normal(loc=c, scale=0.8, size=(n, 2))
             for c in ([0.0, 0.0], [5.0, 1.0], [2.0, 5.0])]
    X = np.vstack(blobs)
    y = np.array([0] * n + [1] * n + [2] * n)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def main():
    X, y = make_blobs()
    model = FuzzyCMeans(n_clusters=3, m=2.0, random_state=0).fit(X)
    labels = model.labels_
    # Accuracy up to a permutation of cluster ids.
    from itertools import permutations
    best = max(
        np.mean([p[l] for l in labels] == y)
        for p in permutations(range(3))
    )
    print(f"Samples: {len(y)}, clusters: 3, fuzzifier m=2.0, "
          f"iterations: {model.n_iter_}")
    print(f"Objective (fuzzy within-cluster SS): {model.objective_:.2f}")
    print(f"Partition coefficient: {model.partition_coefficient():.3f} "
          f"(1/k=0.333 worst, 1.0 crisp)")
    print(f"Partition entropy: {model.partition_entropy():.3f}")
    print(f"Best-permutation label accuracy: {best:.3f}")
    print("Cluster centres:")
    for i, c in enumerate(model.cluster_centers_):
        print(f"  cluster {i}: ({c[0]:.2f}, {c[1]:.2f})")
    # A borderline point between clusters 0 and 1.
    border = np.array([[2.5, 0.5]])
    print("Membership of borderline point [2.5, 0.5]:",
          np.round(model.predict_membership(border)[0], 3).tolist())


if __name__ == "__main__":
    main()
