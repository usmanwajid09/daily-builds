"""Demo: label spreading on two moons with only 10 labelled points.

The moons are not linearly separable and almost everything is
unlabelled (-1), but labels travel along each moon's manifold through
the similarity graph.  Reports accuracy on the unlabelled points for
both the RBF and kNN graphs.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from label_spreading import LabelSpreading


def make_moons(seed=42, n_per_moon=150, noise=0.08):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, np.pi, n_per_moon)
    moon0 = np.column_stack([np.cos(t), np.sin(t)])
    moon1 = np.column_stack([1 - np.cos(t), 0.5 - np.sin(t)])
    X = np.vstack([moon0, moon1]) + rng.normal(0, noise, (2 * n_per_moon, 2))
    y = np.array([0] * n_per_moon + [1] * n_per_moon)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def main():
    X, y_true = make_moons()
    rng = np.random.default_rng(0)
    y = np.full(len(y_true), -1)
    labelled = rng.choice(len(y), size=10, replace=False)
    y[labelled] = y_true[labelled]
    unlabelled = y == -1
    for kernel, kwargs in (("rbf", dict(gamma=20.0)),
                           ("knn", dict(n_neighbors=7))):
        model = LabelSpreading(alpha=0.8, kernel=kernel, **kwargs)
        pred = model.fit_predict(X, y)
        acc = np.mean(pred[unlabelled] == y_true[unlabelled])
        print(f"kernel={kernel:3s} unlabelled accuracy: {acc:.4f} "
              f"({model.n_iter_} iterations, "
              f"{len(labelled)} labelled of {len(y)} points)")


if __name__ == "__main__":
    main()
