"""Demo: conformal intervals around a noisy linear model."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from conformal_prediction.conformal_prediction import ConformalRegressor


def main():
    rng = np.random.default_rng(7)
    def sample(n):
        x = rng.uniform(0, 10, n)
        return x, 2.0 * x + 1.0 + rng.normal(0, 1.5, n)
    x_cal, y_cal = sample(400)
    x_test, y_test = sample(1000)
    model = ConformalRegressor(alpha=0.1).calibrate(y_cal, 2.0 * x_cal + 1.0)
    print(f"calibration n={model.n_calibration_} qhat={model.qhat_:.3f}")
    print(f"90% interval width={model.width:.3f}")
    print(f"test coverage={model.coverage(y_test, 2.0 * x_test + 1.0):.3f} (target >= 0.90)")
    lo, hi = model.predict_interval([11.0])
    print(f"prediction 11.0 -> interval [{lo[0]:.2f}, {hi[0]:.2f}]")


if __name__ == "__main__":
    main()
