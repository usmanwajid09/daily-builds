"""Demo: ONS recovers the true weights from a single streaming pass."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from online_newton_step.online_newton_step import OnlineNewtonStep

TRUE_W = np.array([1.5, -2.0, 0.0, 1.0])


def make_data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, len(TRUE_W)))
    y = (rng.random(n) < 1 / (1 + np.exp(-(X @ TRUE_W + 0.3)))).astype(int)
    return X, y


def main():
    X_train, y_train = make_data(3000, seed=42)
    X_test, y_test = make_data(1000, seed=7)
    model = OnlineNewtonStep(gamma=0.5, epsilon=1.0)
    # One streaming pass, sample by sample.
    for xi, yi in zip(X_train, y_train):
        model.partial_fit(xi, yi)
    print(f"updates seen: {model.n_updates_}")
    print("true weights:   ", TRUE_W)
    print("learned weights:", np.round(model.coef_, 3),
          "intercept:", round(model.intercept_, 3))
    print(f"train acc={model.score(X_train, y_train):.3f} "
          f"test acc={model.score(X_test, y_test):.3f}")


if __name__ == "__main__":
    main()
