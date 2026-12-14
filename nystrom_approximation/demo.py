"""Approximates an RBF kernel matrix from landmarks and reports the error."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nystrom_approximation.nystrom_approximation import NystromApproximation


def main():
    rng = np.random.default_rng(42)
    # Three blobs in 4-D: clustered data has a low-rank-ish kernel.
    centers = np.array([[0.0, 0.0, 0.0, 0.0],
                        [3.0, 3.0, 0.0, 0.0],
                        [0.0, 3.0, 3.0, 3.0]])
    X = np.vstack([c + rng.normal(scale=0.6, size=(100, 4)) for c in centers])

    print("Nystrom approximation of the RBF kernel (300 points, 4 features)")
    for m in (10, 30, 60, 120):
        model = NystromApproximation(n_components=m, random_state=0).fit(X)
        Z = model.transform(X)
        print(f"  landmarks={m:3d}  features={Z.shape[1]:3d}  "
              f"relative kernel error={model.reconstruction_error(X):.4f}")


if __name__ == "__main__":
    main()
