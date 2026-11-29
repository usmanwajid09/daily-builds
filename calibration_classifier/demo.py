"""Builds deliberately overconfident scores, calibrates them with Platt scaling and isotonic binning, and compares Brier score / ECE before and after."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from calibration_classifier.model import (
    ProbabilityCalibrator,
    brier_score,
    expected_calibration_error,
)


def make_scores(seed: int = 42, n: int = 2000):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, size=(n, 2))
    true_logit = 2.0 * x[:, 0] - 1.0 * x[:, 1]
    true_p = 1.0 / (1.0 + np.exp(-true_logit))
    y = (rng.random(n) < true_p).astype(int)
    # Overconfident model: same ranking, but logits scaled up 3x.
    raw_scores = 3.0 * true_logit
    raw_p = 1.0 / (1.0 + np.exp(-raw_scores))
    return raw_scores, raw_p, y


def main():
    scores, raw_p, y = make_scores()
    split = int(0.7 * len(y))
    s_tr, s_te = scores[:split], scores[split:]
    y_tr, y_te = y[:split], y[split:]
    p_tr, p_te = raw_p[:split], raw_p[split:]

    print(f"Train size: {len(y_tr)}, test size: {len(y_te)}")
    print(f"Raw scores: Brier {brier_score(y_te, p_te):.4f}, "
          f"ECE {expected_calibration_error(y_te, p_te):.4f}")

    for method in ("platt", "isotonic"):
        cal = ProbabilityCalibrator(method=method, n_bins=10)
        cal.fit(s_tr, y_tr)
        p_cal = cal.predict_proba(s_te)
        print(f"{method.capitalize()} calibrated: "
              f"Brier {brier_score(y_te, p_cal):.4f}, "
              f"ECE {expected_calibration_error(y_te, p_cal):.4f}")
        if method == "platt":
            print(f"  Platt params: a={cal.a_:.3f}, b={cal.b_:.3f} "
                  f"(a > 1 rescales the standardised scores back up to "
                  f"the true logit scale)")
        else:
            print(f"  Isotonic bin values: "
                  f"{np.round(cal.bin_values_, 3).tolist()}")

    print(f"First 5 raw probabilities: {np.round(p_te[:5], 3).tolist()}")
    print(f"First 5 true labels: {y_te[:5].tolist()}")


if __name__ == "__main__":
    main()
