"""SGD regressor on synthetic linear data."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sgd_regressor.sgd_regressor import SGDRegressor

def main():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(300, 4))
    y = X @ np.array([2.0, -1.0, 0.5, 3.0]) + 4.0 + rng.normal(scale=0.3, size=300)
    model = SGDRegressor(eta0=0.05, max_iter=200).fit(X, y)
    print(f"SGD regressor R2: {model.score(X, y):.3f}  coef: {np.round(model.coef_, 3).tolist()}")
    print(f"Loss first epoch: {model.loss_history_[0]:.4f}  last: {model.loss_history_[-1]:.4f}")
    print("First 5 predictions:", np.round(model.predict(X[:5]), 3).tolist(),
          "true:", np.round(y[:5], 3).tolist())

if __name__ == "__main__":
    main()
