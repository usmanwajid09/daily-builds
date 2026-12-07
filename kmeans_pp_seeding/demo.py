"""Demo: does k-means++ seeding beat random seeding?

Five blobs of unequal size; for each seeding strategy run k-means once
per seed (no restarts, so seeding is the only difference) and compare
the distribution of final inertia over 50 seeds.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from kmeans_pp_seeding import KMeansPP


def make_data(seed=42):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [6, 0], [0, 6], [6, 6], [3, 10]], dtype=float)
    sizes = [300, 60, 60, 60, 60]
    return np.vstack([rng.normal(c, 0.8, size=(n, 2))
                      for c, n in zip(centers, sizes)])


def main():
    X = make_data()
    for init in ("random", "k-means++"):
        inertias = [KMeansPP(n_clusters=5, init=init, random_state=s)
                    .fit(X).inertia_ for s in range(50)]
        inertias = np.array(inertias)
        print(f"init={init:9s} mean inertia: {inertias.mean():8.1f}  "
              f"median: {np.median(inertias):8.1f}  "
              f"worst: {inertias.max():8.1f}  best: {inertias.min():8.1f}")
    km = KMeansPP(n_clusters=5, init="k-means++", random_state=0).fit(X)
    print(f"single k-means++ run: inertia {km.inertia_:.1f} "
          f"after {km.n_iter_} iterations, "
          f"cluster sizes {np.bincount(km.labels_).tolist()}")


if __name__ == "__main__":
    main()
