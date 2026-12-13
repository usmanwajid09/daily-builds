"""Demo: Laplacian Eigenmaps unrolls an S-curve and separates clusters."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from laplacian_eigenmaps.laplacian_eigenmaps import LaplacianEigenmaps


def main():
    rng = np.random.default_rng(42)
    # Three well-separated blobs in 5-D.
    centers = np.array([[0, 0, 0, 0, 0], [6, 0, 0, 0, 0], [0, 6, 0, 0, 0]], dtype=float)
    X = np.vstack([rng.normal(c, 0.4, (60, 5)) for c in centers])
    y = np.repeat([0, 1, 2], 60)
    model = LaplacianEigenmaps(n_components=2, n_neighbors=8)
    emb = model.fit_transform(X)
    print("embedding shape:", emb.shape)
    print("eigenvalues used:", np.round(model.eigenvalues_, 4))
    for c in range(3):
        print(f"cluster {c} embedding mean: {np.round(emb[y == c].mean(axis=0), 3)} "
              f"spread: {emb[y == c].std(axis=0).mean():.3f}")
    # Within-cluster distances should be far smaller than between-cluster.
    def mean_dist(A, B):
        return float(np.linalg.norm(A[:, None] - B[None], axis=2).mean())
    print(f"mean within-cluster distance:  {mean_dist(emb[y == 0], emb[y == 0]):.3f}")
    print(f"mean between-cluster distance: {mean_dist(emb[y == 0], emb[y == 1]):.3f}")


if __name__ == "__main__":
    main()
