"""Multi-output ridge predicting three correlated targets at once."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multioutput_regressor.multioutput_regressor import MultiOutputRidge

def main():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(400, 4))
    true = np.array([[1.0, -0.5, 0.0, 2.0], [0.0, 1.5, -1.0, 0.5], [-2.0, 0.0, 0.5, 0.0]])
    Y = X @ true.T + np.array([3.0, -1.0, 0.5]) + rng.normal(0, 0.4, (400, 3))
    model = MultiOutputRidge(alpha=1.0).fit(X[:300], Y[:300])
    print(f"MultiOutputRidge test mean R2: {model.score(X[300:], Y[300:]):.3f}  "
          f"per-target R2: {np.round(model.score_per_target(X[300:], Y[300:]), 3).tolist()}")
    print("coef_ row 0:", np.round(model.coef_[0], 3).tolist(), "true:", true[0].tolist())

if __name__ == "__main__":
    main()
