"""Demo: Holt-Winters on a synthetic seasonal series.

Series: level 50, trend +0.5/period, sinusoidal seasonality with period
12, plus noise. The last 12 points are held out; the model is fitted on
the first 48 and forecast 12 steps ahead.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from holt_winters.model import HoltWinters


def make_series(seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(60)
    seasonal = 10 * np.sin(2 * np.pi * t / 12)
    y = 50 + 0.5 * t + seasonal + rng.normal(0, 1.5, size=len(t))
    return y


def main():
    y = make_series()
    train, test = y[:48], y[48:]
    model = HoltWinters(seasonal_periods=12).fit(train)
    fc = model.forecast(12)
    lower, _, upper = model.forecast_interval(12)
    mae = float(np.mean(np.abs(fc - test)))
    within = int(np.sum((test >= lower) & (test <= upper)))
    print(f"Train: {len(train)} points, seasonal period: 12")
    print(f"Chosen params: alpha={model.alpha_:.1f}, "
          f"beta={model.beta_:.1f}, gamma={model.gamma_:.1f}")
    print(f"Final level: {model.level_:.2f}, trend: {model.trend_:.3f}/period, "
          f"residual std: {model.resid_std_:.2f}")
    print(f"12-step forecast MAE on held-out data: {mae:.2f}")
    print(f"95% intervals cover {within}/12 held-out points")
    print(f"Forecast: {np.round(fc, 1).tolist()}")
    print(f"Actual:   {np.round(test, 1).tolist()}")


if __name__ == "__main__":
    main()
