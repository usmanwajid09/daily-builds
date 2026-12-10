"""Gamma GLM on synthetic claim-size-like data."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gamma_regressor.gamma_regressor import GammaRegressor

def main():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(400, 3))
    true = np.array([0.5, -0.3, 0.2])
    mu = np.exp(X @ true + 1.0)
    y = rng.gamma(shape=4.0, scale=mu / 4.0)  # mean mu, dispersion 0.25
    model = GammaRegressor().fit(X, y)
    print(f"Gamma R2: {model.score(X, y):.3f}  deviance: {model.deviance(X, y):.4f}"
          f"  dispersion: {model.dispersion_:.3f}  iters: {model.n_iter_}")
    print("coef:", np.round(model.coef_, 3).tolist(), "true:", true.tolist(),
          "intercept:", round(model.intercept_, 3))
    print("First 5 predictions:", np.round(model.predict(X[:5]), 3).tolist(),
          "true:", np.round(y[:5], 3).tolist())

if __name__ == "__main__":
    main()
