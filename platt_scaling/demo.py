"""Platt scaling of overconfident raw scores."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from platt_scaling.platt import PlattScaler, brier_score, expected_calibration_error

def main():
    rng = np.random.default_rng(42)
    logits = rng.normal(scale=1.5, size=2000)
    y = (rng.random(2000) < 1.0 / (1.0 + np.exp(-logits))).astype(int)
    scores = 3.0 * logits  # raw scores are 3x too confident as logits
    raw_probs = 1.0 / (1.0 + np.exp(-scores))
    scaler = PlattScaler().fit(scores, y)
    cal = scaler.transform(scores)
    print(f"Platt a={scaler.coef_:.3f} (ideal ~0.333)  b={scaler.intercept_:.3f}")
    print(f"Brier raw {brier_score(y, raw_probs):.4f} -> calibrated {brier_score(y, cal):.4f}")
    print(f"ECE   raw {expected_calibration_error(y, raw_probs):.4f} -> calibrated "
          f"{expected_calibration_error(y, cal):.4f}")
    print("metrics:", {k: round(v, 4) for k, v in scaler.metrics(scores, y).items()})

if __name__ == "__main__":
    main()
