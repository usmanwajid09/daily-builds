"""OMP recovering a sparse signal."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from orthogonal_matching_pursuit.omp import OrthogonalMatchingPursuit

def main():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 20))
    true = np.zeros(20); true[[2, 9, 15]] = [4.0, -3.0, 2.0]
    y = X @ true + 1.0 + rng.normal(scale=0.2, size=100)
    model = OrthogonalMatchingPursuit(n_nonzero_coefs=3).fit(X, y)
    print(f"OMP R2: {model.score(X, y):.3f}  active set: {sorted(model.active_set_.tolist())}")
    print("Recovered coefs:", np.round(model.coef_[model.active_set_], 3).tolist())
    print("First 5 predictions:", np.round(model.predict(X[:5]), 3).tolist(),
          "true:", np.round(y[:5], 3).tolist())

if __name__ == "__main__":
    main()
