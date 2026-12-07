"""Demo: kernel k-means on concentric rings.

A small inner disc and a large outer ring share the same centre, so
plain (linear) k-means cannot separate them; RBF kernel k-means can.
Prints cluster purity against the true ring labels for both kernels.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from kernel_kmeans import KernelKMeans


def make_rings(seed=42, n_inner=150, n_outer=250):
    rng = np.random.default_rng(seed)
    inner = rng.normal(0, 0.35, size=(n_inner, 2))
    angles = rng.uniform(0, 2 * np.pi, n_outer)
    radii = 3.0 + rng.normal(0, 0.15, n_outer)
    outer = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
    X = np.vstack([inner, outer])
    y = np.array([0] * n_inner + [1] * n_outer)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def purity(labels, y, k=2):
    return sum(np.bincount(y[labels == c], minlength=k).max()
               for c in range(k)) / len(y)


def main():
    X, y = make_rings()
    for kernel, kwargs in (("linear", {}), ("rbf", dict(gamma=0.5))):
        km = KernelKMeans(n_clusters=2, kernel=kernel, n_init=4,
                          random_state=0, **kwargs).fit(X)
        print(f"kernel={kernel:6s} purity: {purity(km.labels_, y):.4f}  "
              f"inertia: {km.inertia_:.2f}  "
              f"cluster sizes: {km.cluster_sizes_.tolist()}")


if __name__ == "__main__":
    main()
