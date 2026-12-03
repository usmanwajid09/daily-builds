"""Demo: gradient-boosted trees vs a single decision stump.

Synthetic regression target with a non-linear signal the stump cannot
capture:  y = 10*sin(x0) + x1^2 + 3*x2*x3 - 2*x4 + noise.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from xgboost_from_scratch.model import (XGBoostRegressor,
                                        DecisionStumpRegressor, r2_score)


def make_data(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, size=(n, 5))
    y = (10 * np.sin(X[:, 0]) + X[:, 1] ** 2 + 3 * X[:, 2] * X[:, 3]
         - 2 * X[:, 4] + rng.normal(0, 0.5, size=n))
    return X, y


def main():
    X, y = make_data()
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(y))
    n_test = 200
    test_idx, train_idx = perm[:n_test], perm[n_test:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    booster = XGBoostRegressor(
        n_estimators=300, learning_rate=0.15, max_depth=3,
        reg_lambda=1.0, early_stopping_rounds=10,
        validation_fraction=0.2, random_state=42)
    booster.fit(X_train, y_train)
    test_r2 = booster.score(X_test, y_test)
    train_r2 = booster.score(X_train, y_train)

    stump = DecisionStumpRegressor().fit(X_train, y_train)
    stump_r2 = r2_score(y_test, stump.predict(X_test))

    print("Gradient-boosted trees (XGBoost-style, from scratch)")
    print("-----------------------------------------------------")
    print("Training rows: %d   Test rows: %d   Features: %d"
          % (len(y_train), len(y_test), X.shape[1]))
    print("Max boosting rounds: %d   Trees actually used: %d "
          "(early stopping, best round %d)"
          % (booster.n_estimators, booster.n_trees_used_,
             booster.best_iteration_))
    print("Best validation MSE: %.4f" % booster.best_val_mse_)
    print()
    print("Train R^2: %.4f" % train_r2)
    print("Test  R^2: %.4f" % test_r2)
    print("Stump baseline test R^2: %.4f" % stump_r2)
    print()
    print("Boosted trees beat the single stump by %.4f R^2 points."
          % (test_r2 - stump_r2))


if __name__ == "__main__":
    main()
