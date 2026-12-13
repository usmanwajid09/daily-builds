"""Demo: FTRL learns online and L1 prunes the noise features to zero."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from ftrl_optimizer.ftrl_optimizer import FTRLLogisticRegression


def make_data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 10))
    logits = 2.0 * X[:, 0] - 1.5 * X[:, 3] + 0.5  # only features 0 and 3 matter
    y = (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int)
    return X, y


def main():
    X_train, y_train = make_data(2000, seed=42)
    X_test, y_test = make_data(1000, seed=7)
    model = FTRLLogisticRegression(alpha=0.5, l1=10.0, l2=1.0)
    # Stream the data in mini-batches, as in a real online setting.
    for start in range(0, len(X_train), 100):
        model.partial_fit(X_train[start:start + 100], y_train[start:start + 100])
    print(f"updates seen: {model.n_updates_}")
    print("weights:", np.round(model.coef_, 3))
    print(f"sparsity (exact zeros): {model.sparsity():.0%}")
    print(f"train acc={model.score(X_train, y_train):.3f} "
          f"test acc={model.score(X_test, y_test):.3f}")


if __name__ == "__main__":
    main()
