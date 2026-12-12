"""Minkowski k-NN (p=1, 2, 3, inf) + radius search on synthetic blobs."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minkowski_search.minkowski_search import MinkowskiSearch

def main():
    rng = np.random.default_rng(42)
    centers = np.array([[0.0, 0.0], [3.0, 3.0], [0.0, 3.0]])
    y = rng.integers(0, 3, 900)
    X = centers[y] + rng.normal(0, 1.0, (900, 2))
    for p in (1, 2, 3, np.inf):
        model = MinkowskiSearch(p=p, k=5).fit(X[:600], y[:600])
        print(f"p={p}: kNN test accuracy {model.score(X[600:], y[600:]):.3f}")
    model = MinkowskiSearch(p=2, k=5).fit(X[:600], y[:600])
    hits = model.radius_neighbors(np.array([[0.0, 0.0], [10.0, 10.0]]),
                                  radius=1.0)
    print(f"radius=1.0 around origin: {len(hits[0][0])} neighbours; "
          f"around (10,10): {len(hits[1][0])} neighbours")

if __name__ == "__main__":
    main()
