"""RANSAC vs OLS on a line corrupted by gross outliers."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ransac_regressor.ransac_regressor import RANSACRegressor

def main():
    rng = np.random.default_rng(42)
    X = rng.uniform(-5, 5, size=(200, 1))
    y = 2.0 * X[:, 0] + 1.0 + rng.normal(0, 0.3, 200)
    y[::5] += rng.choice([-1, 1], 40) * rng.uniform(8, 15, 40)  # 20% outliers
    model = RANSACRegressor(threshold=1.0, random_state=0).fit(X, y)
    ols = np.linalg.lstsq(np.column_stack([np.ones(200), X]), y, rcond=None)[0]
    print(f"RANSAC coef: {model.coef_[0]:.3f} intercept: {model.intercept_:.3f} "
          f"(true 2.0 / 1.0)  inliers: {model.n_inliers_}/200")
    print(f"Plain OLS coef: {ols[1]:.3f} intercept: {ols[0]:.3f} (dragged by outliers)")

if __name__ == "__main__":
    main()
