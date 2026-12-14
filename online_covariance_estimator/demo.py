"""Streams correlated data one row at a time and checks against numpy."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from online_covariance_estimator.online_covariance_estimator import (
    OnlineCovarianceEstimator,
)


def main():
    rng = np.random.default_rng(42)
    true_cov = np.array([[1.0, 0.8, 0.0],
                         [0.8, 2.0, 0.3],
                         [0.0, 0.3, 0.5]])
    X = rng.multivariate_normal(mean=[5.0, -2.0, 10.0], cov=true_cov, size=2000)

    est = OnlineCovarianceEstimator()
    for row in X:  # one sample at a time, data never stored
        est.update(row)

    # Same answer from two merged half-stream estimators (Chan update).
    merged = (OnlineCovarianceEstimator.from_batch(X[:1000])
              .merge(OnlineCovarianceEstimator.from_batch(X[1000:])))

    print(f"Online covariance estimator, {est.count_} streamed samples, 3 features")
    print("  mean:        ", np.round(est.mean_, 3).tolist())
    print("  correlation:\n", np.round(est.correlation_, 3))
    print(f"  max |cov - np.cov|        = "
          f"{np.max(np.abs(est.covariance_ - np.cov(X, rowvar=False))):.2e}")
    print(f"  max |merged cov - streamed| = "
          f"{np.max(np.abs(merged.covariance_ - est.covariance_)):.2e}")


if __name__ == "__main__":
    main()
