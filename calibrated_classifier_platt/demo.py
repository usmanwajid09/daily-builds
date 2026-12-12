"""Platt calibration: Brier/log-loss before vs after on held-out data."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calibrated_classifier_platt.calibrated_classifier_platt import (
    CalibratedClassifierPlatt)

def main():
    rng = np.random.default_rng(42)
    n = 2000
    y = rng.integers(0, 2, n)
    X = np.where(y[:, None] == 1, 1.0, -1.0) + rng.normal(0, 1.3, (n, 3))
    model = CalibratedClassifierPlatt().fit(X[:1200], y[:1200])
    report = model.calibration_report(X[1200:], y[1200:])
    print(f"Platt a={model.platt_a_:.3f} b={model.platt_b_:.3f} "
          f"(train {model.n_train_}, calib {model.n_calib_})")
    print(f"test accuracy {report['accuracy']:.3f}  "
          f"Brier {report['brier_before']:.4f} -> {report['brier_after']:.4f}  "
          f"logloss {report['logloss_before']:.4f} -> "
          f"{report['logloss_after']:.4f}")

if __name__ == "__main__":
    main()
