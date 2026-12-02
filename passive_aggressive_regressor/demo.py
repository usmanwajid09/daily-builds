"""Fits PA-I and PA-II regressors to noisy linear data, reports R^2."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from passive_aggressive_regressor.model import PassiveAggressiveRegressor

# True model: y = 3*x0 - 2*x1 + 1 + noise.


def make_data(seed: int = 42):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(300, 2))
    y = 3 * x[:, 0] - 2 * x[:, 1] + 1 + rng.normal(scale=0.3, size=len(x))
    perm = rng.permutation(len(y))
    return x[perm], y[perm]


def main():
    x, y = make_data()
    split = int(0.8 * len(y))
    x_train, y_train = x[:split], y[:split]
    x_test, y_test = x[split:], y[split:]

    pa1 = PassiveAggressiveRegressor(
        C=1.0, epsilon=0.1, loss="epsilon_insensitive", random_state=42
    ).fit(x_train, y_train)
    pa2 = PassiveAggressiveRegressor(
        C=1.0, epsilon=0.1, loss="squared_epsilon_insensitive", random_state=42
    ).fit(x_train, y_train)

    print("Passive-Aggressive regressor (epsilon=0.1, C=1.0)")
    print(f"Train samples: {len(y_train)}, test samples: {len(y_test)}")
    print(f"PA-I  test R^2: {pa1.score(x_test, y_test):.3f} "
          f"(passes: {pa1.n_iter_})")
    print(f"PA-II test R^2: {pa2.score(x_test, y_test):.3f} "
          f"(passes: {pa2.n_iter_})")
    print("PA-I learned coefficients:", np.round(pa1.coef_, 3).tolist(),
          "intercept:", round(pa1.intercept_, 3))
    print("True coefficients: [3.0, -2.0], intercept: 1.0")

    # Online learning: a few more samples nudge the model further.
    pa1.partial_fit(x_test[:10], y_test[:10])
    print(f"PA-I test R^2 after 10 more online samples: "
          f"{pa1.score(x_test, y_test):.3f}")


if __name__ == "__main__":
    main()
