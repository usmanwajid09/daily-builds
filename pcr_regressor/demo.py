"""Fits PCR on highly correlated features and compares it with plain OLS on all features."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from pcr_regressor.model import PCRRegressor


def make_data(seed: int = 42, n: int = 200):
    rng = np.random.default_rng(seed)
    # Three strongly correlated features: x2 ~ x1, x3 ~ 2*x1.
    x1 = rng.normal(0, 1, size=n)
    x2 = x1 + rng.normal(0, 0.1, size=n)
    x3 = 2.0 * x1 + rng.normal(0, 0.1, size=n)
    X = np.column_stack([x1, x2, x3])
    y = 3.0 * x1 + rng.normal(0, 0.3, size=n)
    return X, y


def main():
    X, y = make_data()
    split = int(0.8 * len(y))
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    for k in (1, 2, 3):
        model = PCRRegressor(n_components=k)
        model.fit(X_train, y_train)
        r2 = model.score(X_test, y_test)
        print(f"Components: {k}")
        print(f"  Explained variance ratio: "
              f"{np.round(model.explained_variance_ratio_, 4).tolist()}")
        print(f"  Cumulative explained variance: "
              f"{np.sum(model.explained_variance_ratio_):.4f}")
        print(f"  Test R^2: {r2:.4f}")
        print(f"  Coefficients: {np.round(model.coef_, 3).tolist()}, "
              f"intercept: {model.intercept_:.3f}")

    # Plain OLS on all 3 raw features, for comparison.
    Xc = X_train - np.mean(X_train, axis=0)
    yc = y_train - np.mean(y_train)
    coef, _, _, _ = np.linalg.lstsq(Xc, yc, rcond=None)
    ols_pred = (X_test - np.mean(X_train, axis=0)) @ coef + np.mean(y_train)
    ss_res = float(np.sum((y_test - ols_pred) ** 2))
    ss_tot = float(np.sum((y_test - np.mean(y_test)) ** 2))
    print(f"Plain OLS (all features) test R^2: {1 - ss_res / ss_tot:.4f}")
    print(f"Plain OLS coefficients: {np.round(coef, 3).tolist()} "
          f"(unstable under collinearity)")

    model = PCRRegressor(n_components=1)
    model.fit(X_train, y_train)
    print(f"First 5 PCR(1) predictions: "
          f"{np.round(model.predict(X_test[:5]), 3).tolist()}")
    print(f"First 5 true values: {np.round(y_test[:5], 3).tolist()}")


if __name__ == "__main__":
    main()
