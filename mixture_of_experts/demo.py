"""Fits a 2-expert mixture to piecewise-linear data, reports R^2 vs one line."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mixture_of_experts.model import MixtureOfExpertsRegressor

# Piecewise target: slope +2 on the left, slope -1 on the right.
# A single straight line cannot fit this; two experts can.


def make_data(seed: int = 42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, size=(300, 1))
    y = np.where(x[:, 0] < 0, 2 * x[:, 0] + 1, -x[:, 0] + 3)
    y = y + rng.normal(scale=0.2, size=len(y))
    perm = rng.permutation(len(y))
    return x[perm], y[perm]


def main():
    x, y = make_data()
    split = int(0.8 * len(y))
    x_train, y_train = x[:split], y[:split]
    x_test, y_test = x[split:], y[split:]

    model = MixtureOfExpertsRegressor(
        n_experts=2, n_iter=100, random_state=42
    ).fit(x_train, y_train)
    r2 = model.score(x_test, y_test)

    # Baseline: one global straight line.
    xb = np.hstack([np.ones((len(y_train), 1)), x_train])
    w, *_ = np.linalg.lstsq(xb, y_train, rcond=None)
    xb_test = np.hstack([np.ones((len(y_test), 1)), x_test])
    base_pred = xb_test @ w
    base_r2 = 1 - np.sum((y_test - base_pred) ** 2) / np.sum(
        (y_test - y_test.mean()) ** 2
    )

    print("Mixture of Experts regressor (2 linear experts + softmax gate)")
    print(f"Train samples: {len(y_train)}, test samples: {len(y_test)}")
    print(f"EM iterations run: {model.n_iter_}")
    print(f"Test R^2 (mixture of experts): {r2:.3f}")
    print(f"Test R^2 (single straight line): {base_r2:.3f}")
    print(f"Estimated noise sigma: {model.sigma_:.3f}")
    print("Expert slopes:", np.round(model.expert_coef_[:, 1], 2).tolist())
    print("Expert intercepts:", np.round(model.expert_coef_[:, 0], 2).tolist())


if __name__ == "__main__":
    main()
