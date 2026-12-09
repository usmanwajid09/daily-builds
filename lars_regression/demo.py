"""LARS path on sparse synthetic data."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lars_regression.lars import LARSRegressor

def main():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 10))
    true = np.zeros(10); true[[1, 4, 7]] = [3.0, -2.0, 1.5]
    y = X @ true + 5.0 + rng.normal(scale=0.3, size=120)
    model = LARSRegressor().fit(X, y)
    print(f"LARS R2: {model.score(X, y):.3f}  active order: {model.active_set_.tolist()}")
    print(f"coef_path shape: {model.coef_path_.shape}  intercept: {model.intercept_:.3f}")
    print("First 5 predictions:", np.round(model.predict(X[:5]), 3).tolist(),
          "true:", np.round(y[:5], 3).tolist())

if __name__ == "__main__":
    main()
