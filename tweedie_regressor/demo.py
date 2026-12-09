"""Tweedie (Gamma, power=2) regressor on positive skewed data."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tweedie_regressor.tweedie import TweedieRegressor

def main():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(300, 3))
    mu = np.exp(0.5 + X @ np.array([0.8, -0.4, 0.3]))
    y = rng.gamma(shape=4.0, scale=mu / 4.0)
    model = TweedieRegressor(power=2.0).fit(X, y)
    print(f"Tweedie (power=2) R2: {model.score(X, y):.3f}  coef: {np.round(model.coef_, 3).tolist()}")
    print(f"Deviance: {model.deviance_:.4f}  min prediction: {model.predict(X).min():.4f}")
    print("First 5 predictions:", np.round(model.predict(X[:5]), 3).tolist(),
          "true:", np.round(y[:5], 3).tolist())

if __name__ == "__main__":
    main()
