# Probability calibration, from scratch

Probability calibration — no scikit-learn, just numpy. A classifier's
raw scores are often miscalibrated (systematically over- or
under-confident). This fits a calibrator on held-out scores and labels:

* **Platt scaling** — a logistic regression on the scores,
  `p = sigmoid(a * z + b)` with `z` the standardised score, fitted by
  Newton iterations.
* **Isotonic binning** — scores are split into quantile bins, each bin
  gets its empirical positive rate, and the pool-adjacent-violators
  algorithm (PAVA) enforces monotone rates.

Also included are the reliability metrics used to judge calibration:
the **Brier score** and the **expected calibration error (ECE)**.

## Why

A model that says "90% sure" should be right 90% of the time. Many
models rank well but are badly calibrated — SVM margins and boosted
trees are classic examples — so their probabilities mislead any
downstream decision that uses a threshold or an expected value.
Calibration fixes the probabilities without touching the ranking.

## Usage

```bash
pip install -r requirements.txt
python calibration_classifier/demo.py
```

```python
from calibration_classifier.model import (
    ProbabilityCalibrator, brier_score, expected_calibration_error,
)

cal = ProbabilityCalibrator(method="platt")
cal.fit(scores_cal, y_cal)
p_cal = cal.predict_proba(scores_test)
brier_score(y_test, p_cal)
expected_calibration_error(y_test, p_cal)
```

## Demo output (seed 42)

Deliberately overconfident scores (true logits scaled 3x), 2000 samples:

```
Train size: 1400, test size: 600
Raw scores: Brier 0.1678, ECE 0.1354
Platt calibrated: Brier 0.1444, ECE 0.0378
  Platt params: a=2.425, b=-0.016 (a > 1 rescales the standardised scores back up to the true logit scale)
Isotonic calibrated: Brier 0.1465, ECE 0.0411
  Isotonic bin values: [0.021, 0.071, 0.25, 0.257, 0.329, 0.579, 0.707, 0.836, 0.936, 0.993]
First 5 raw probabilities: [0.011, 1.0, 0.004, 1.0, 0.997]
First 5 true labels: [0, 1, 0, 1, 1]
```

Both methods cut the calibration error by roughly 3x.

## Run tests

```bash
python -m pytest tests/test_calibration_classifier.py -v
```
