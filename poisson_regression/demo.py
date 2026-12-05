"""Demo: Poisson regression on synthetic count data.

True model: log(mu) = 0.5 + 0.8*x0 - 0.4*x1 + log(exposure), counts drawn
from Poisson(mu). The fitted coefficients should recover the truth,
and the deviance should be far below the null deviance.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from poisson_regression.model import PoissonRegressor


def make_data(seed=42):
    rng = np.random.default_rng(seed)
    n = 500
    X = rng.normal(0, 1, size=(n, 2))
    exposure = rng.uniform(0.5, 2.0, size=n)
    eta = 0.5 + 0.8 * X[:, 0] - 0.4 * X[:, 1] + np.log(exposure)
    mu = np.exp(eta)
    y = rng.poisson(mu)
    return X, y, exposure


def main():
    X, y, exposure = make_data()
    model = PoissonRegressor().fit(X, y, exposure=exposure)
    preds = model.predict(X, exposure=exposure)
    print(f"Samples: {len(y)}, IRLS iterations: {model.n_iter_}")
    print(f"True coefs: intercept=0.50, x0=0.80, x1=-0.40")
    print(f"Fitted: intercept={model.intercept_:.3f}, "
          f"coefs={np.round(model.coef_, 3).tolist()}")
    print(f"Mean observed count: {y.mean():.2f}, "
          f"mean predicted: {preds.mean():.2f}")
    print(f"Deviance: {model.deviance_:.1f}")
    print(f"Pseudo R^2: {model.score(X, y, exposure=exposure):.3f}")
    print(f"First 5 observed: {y[:5].tolist()}, "
          f"predicted: {np.round(preds[:5], 2).tolist()}")


if __name__ == "__main__":
    main()
