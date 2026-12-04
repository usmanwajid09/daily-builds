"""Demo: LLE unrolls an S-curve manifold to 2-D.

A random 2-D embedding would preserve about k/(n-1) ~= 2% of each
point's 10 nearest neighbours; LLE should keep most of them.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from lle_embedding.model import (
    lle,
    make_s_curve,
    neighbour_preservation,
    reconstruction_weights,
    k_nearest_neighbours,
)


def main():
    X = make_s_curve(n=500, seed=0)
    print(f"S-curve data: {X.shape} (500 points on a curved 2-D sheet in 3-D)")

    neighbours = k_nearest_neighbours(X, k=12)
    W = reconstruction_weights(X, neighbours)
    # reconstruction quality in the original space
    X_recon = W @ X
    rel_err = np.linalg.norm(X - X_recon) / np.linalg.norm(X)
    print(f"Relative reconstruction error with k=12 weights: {rel_err:.4f}")

    Y, eigvals = lle(X, n_components=2, k=12)
    print(f"Embedding: {Y.shape}; smallest eigenvalues: "
          f"{np.array2string(eigvals, precision=6, separator=', ')}")
    print(f"Embedding column norms: {np.linalg.norm(Y, axis=0)}")

    preserved = neighbour_preservation(X, Y, k=10)
    chance = 10 / (len(X) - 1)
    print(f"Neighbour preservation (k=10): {preserved:.3f} "
          f"(chance level: {chance:.3f})")
    print("First 5 embedded points:")
    for i in range(5):
        print(f"  [{Y[i, 0]:+.3f}, {Y[i, 1]:+.3f}]")


if __name__ == "__main__":
    main()
