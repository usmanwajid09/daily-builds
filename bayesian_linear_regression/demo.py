"""Fits Bayesian linear regression on y = 3x - 2 + noise and reports the posterior and predictive uncertainty."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from bayesian_linear_regression.model import BayesianLinearRegression


def main():
    rng = np.random.default_rng(42)
    n = 100
    x = rng.uniform(-3, 3, size=(n, 1))
    y = 3.0 * x[:, 0] - 2.0 + rng.normal(0, 0.5, size=n)
    split = int(0.8 * n)
    x_train, y_train = x[:split], y[:split]
    x_test, y_test = x[split:], y[split:]

    model = BayesianLinearRegression(alpha=1.0, beta=4.0)
    model.fit(x_train, y_train)
    mean, std = model.predict(x_test, return_std=True)
    r2 = model.score(x_test, y_test)
    # 95% predictive interval coverage on the test set.
    lo, hi = mean - 1.96 * std, mean + 1.96 * std
    coverage = float(np.mean((y_test >= lo) & (y_test <= hi)))
    rmse = float(np.sqrt(np.mean((mean - y_test) ** 2)))

    print(f"Train size: {len(y_train)}, test size: {len(y_test)}")
    print(f"Posterior mean weights: {np.round(model.posterior_mean_, 3).tolist()}")
    print(f"True weights: slope 3.0, intercept -2.0")
    print(f"Posterior std of slope: {np.sqrt(model.posterior_cov_[0, 0]):.4f}")
    print(f"Log marginal likelihood: {model.log_marginal_likelihood_:.2f}")
    print(f"Test R^2: {r2:.4f}")
    print(f"Test RMSE: {rmse:.4f}")
    print(f"Mean predictive std: {np.mean(std):.3f}")
    print(f"95% interval coverage: {coverage:.2f}")
    # Uncertainty grows away from the data: compare std at x=0 vs x=10.
    _, std_near = model.predict(np.array([[0.0]]), return_std=True)
    _, std_far = model.predict(np.array([[10.0]]), return_std=True)
    print(f"Predictive std at x=0 (inside data): {std_near[0]:.3f}")
    print(f"Predictive std at x=10 (far outside): {std_far[0]:.3f}")
    print(f"First 5 predictions: {np.round(mean[:5], 3).tolist()}")
    print(f"First 5 true values: {np.round(y_test[:5], 3).tolist()}")


if __name__ == "__main__":
    main()
