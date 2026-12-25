"""Demo: median + 80% band on fan-shaped data (spread grows with x)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from quantile_regression.quantile_regression import fit_quantiles


def main():
    rng = np.random.default_rng(42)
    x = rng.uniform(0, 10, 600)
    # True median y = 1 + 2x; noise scale grows with x, so the upper
    # quantile line is steeper and the lower one shallower.
    y = 1.0 + 2.0 * x + (0.3 + 0.35 * x) * rng.standard_normal(600)

    models = fit_quantiles(x, y, [0.1, 0.5, 0.9])
    for tau, model in models.items():
        coverage = float(np.mean(y <= model.predict(x)))
        print(f"tau={tau:.1f}: y = {model.intercept_:+.3f} "
              f"{model.coef_[0]:+.3f} x   pinball loss {model.loss_:.4f}, "
              f"{coverage:.1%} of points at/below the line")
    for probe in (0.0, 5.0, 10.0):
        band = [float(models[tau].predict([probe])[0])
                for tau in (0.1, 0.5, 0.9)]
        print(f"x={probe:4.1f}: 10th {band[0]:6.2f}  median {band[1]:6.2f}  "
              f"90th {band[2]:6.2f}  (80% band width {band[2] - band[0]:.2f})")


if __name__ == "__main__":
    main()
